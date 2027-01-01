# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Generate gfx950 OPUS launchers."""

import os

from opus_gemm_common import (
    A4W4_CO_PIPELINE_HEADER,
    OpusGemmInstance,
    mxfp8_direction,
)

from codegen.common import (
    WARP_SIZE,
    register_arch_map,
    register_emit,
    splitk_workspace_type,
    write_if_changed,
)

# ---------------- gfx950 arch-override maps ----------------

PIPELINE_HEADER_MAP = {
    "a8w8_blockscale_mxfp8": "gfx950/opus_gemm_pipeline_a8w8_blockscale_mxfp8_4wave_gfx950.cuh",
    "a8w8_mxfp8_co": "gfx950/opus_gemm_pipeline_a8w8_mxfp8_gfx950.cuh",
    "a8w8_mxfp8_bpreshuffle_co": "gfx950/opus_gemm_pipeline_a8w8_mxfp8_gfx950.cuh",
    "a4w4_mxfp4_nt_co": A4W4_CO_PIPELINE_HEADER,
    "a4w4_mxfp4_nt_small": "gfx950/opus_gemm_pipeline_a4w4_mxfp4_nt_small_gfx950.cuh",
    "a8w8_blockscale_mxscale_gemm_bpreshuffle": "gfx950/opus_gemm_pipeline_a8w8_blockscale_mxscale_bpreshuffle_4wave_pin_agpr_gfx950.cuh",
    "a4w4_mxfp4_nt_bpreshuffle_co": "gfx950/opus_gemm_pipeline_a4w4_mxfp4_nt_bpreshuffle_gfx950.cuh",
    "a4w4_mxfp4_nt_bpreshuffle_small": "gfx950/opus_gemm_pipeline_a4w4_mxfp4_nt_bpreshuffle_small_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_compact": "gfx950/opus_bmm_pipeline_mxscale_compact_gfx950.cuh",
    "a8w8_mxscale_bmm_compact": "gfx950/opus_bmm_pipeline_mxscale_compact_gfx950.cuh",
    "a8w8_scale": "gfx950/opus_bmm_pipeline_a8w8_mxscale_gfx950.cuh",
    "a8w8_mxscale": "gfx950/opus_bmm_pipeline_a8w8_mxscale_gfx950.cuh",
    "a8w8": "gfx950/opus_gemm_pipeline_a8w8_noscale_gfx950.cuh",
    "a16w16": "gfx950/opus_gemm_pipeline_a16w16_gfx950.cuh",
    "a16w16_flatmm": "gfx950/opus_gemm_pipeline_a16w16_flatmm_gfx950.cuh",
    "a16w16_flatmm_splitk": "gfx950/opus_gemm_pipeline_a16w16_flatmm_splitk_gfx950.cuh",
    "a16w16_persistent": "gfx950/opus_gemm_pipeline_a16w16_persistent_gfx950.cuh",
    "a16w16_mono_tile": "gfx950/opus_gemm_pipeline_a16w16_mono_tile_gfx950.cuh",
    # 4-wave device code is pre-built; the host-only launcher
    # never includes the pipeline header, so point the lookup at the traits.
    "a16w16_4wave": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a16w16_4wave_ws": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a8w8_mxscale_bmm_flatmm_splitk": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_blds": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_allwave": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_wave8n4": "gfx950/opus_gemm_pipeline_a8w8_mxscale_bpreshuffle_wave8_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1": "gfx950/opus_gemm_pipeline_a8w8_mxscale_bpreshuffle_wave8_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds": "gfx950/opus_gemm_pipeline_a8w8_mxscale_bpreshuffle_wave8_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_wave1": "gfx950/opus_gemm_pipeline_a8w8_mxscale_bpreshuffle_wave1_gfx950.cuh",
    "a8w8_mxscale_bmm_minterleave": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_fused": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_pipeline": "gfx950/opus_bmm_pipeline_a8w8_mxscale_gfx950.cuh",
    "a8w8_mxscale_bmm_pipeline_bpreshuffle": "gfx950/opus_bmm_pipeline_a8w8_mxscale_gfx950.cuh",
    "a8w8_mxscale_bmm_mouter": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_mouter_tunable": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_wave8n2": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
    "a8w8_mxscale_bmm_wave4m2_selfload": "gfx950/opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh",
}

# 4g_safe sibling pipelines: only defined for the a16w16-family tags that have
# matching *_4g_safe_gfx950.cuh files. Kids with is_4g_safe=True route to these
# headers/kernel symbols instead of the legacy maps above.
PIPELINE_HEADER_MAP_4G_SAFE = {
    "a16w16": "gfx950/opus_gemm_pipeline_a16w16_4g_safe_gfx950.cuh",
    "a16w16_persistent": "gfx950/opus_gemm_pipeline_a16w16_persistent_4g_safe_gfx950.cuh",
    "a16w16_mono_tile": "gfx950/opus_gemm_pipeline_a16w16_mono_tile_4g_safe_gfx950.cuh",
}

TRAITS_HEADER_MAP = {
    "a8w8_blockscale_mxfp8": "gfx950/opus_gemm_traits_a8w8_blockscale_mxfp8_4wave_gfx950.cuh",
    "a8w8_mxfp8_co": "gfx950/opus_gemm_traits_a8w8_mxfp8_gfx950.cuh",
    "a8w8_mxfp8_bpreshuffle_co": "gfx950/opus_gemm_traits_a8w8_mxfp8_gfx950.cuh",
    "a4w4_mxfp4_nt_co": "gfx950/opus_gemm_traits_a4w4_mxfp4_nt_gfx950.cuh",
    "a4w4_mxfp4_nt_small": "gfx950/opus_gemm_traits_a4w4_mxfp4_nt_small_gfx950.cuh",
    "a8w8_blockscale_mxscale_gemm_bpreshuffle": "gfx950/opus_gemm_traits_a8w8_blockscale_mxscale_bpreshuffle_4wave_pin_agpr_gfx950.cuh",
    "a4w4_mxfp4_nt_bpreshuffle_co": "gfx950/opus_gemm_traits_a4w4_mxfp4_nt_bpreshuffle_gfx950.cuh",
    "a4w4_mxfp4_nt_bpreshuffle_small": "gfx950/opus_gemm_traits_a4w4_mxfp4_nt_bpreshuffle_small_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_compact": "gfx950/opus_bmm_traits_mxscale_compact_gfx950.cuh",
    "a8w8_mxscale_bmm_compact": "gfx950/opus_bmm_traits_mxscale_compact_gfx950.cuh",
    "a8w8_scale": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8": "gfx950/opus_gemm_traits_a8w8_noscale_gfx950.cuh",
    "a16w16": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a16w16_flatmm": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a16w16_flatmm_splitk": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a16w16_persistent": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a16w16_mono_tile": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a16w16_4wave": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a16w16_4wave_ws": "gfx950/opus_gemm_traits_a16w16_gfx950.cuh",
    "a8w8_mxscale_bmm_flatmm_splitk": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_blds": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_allwave": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_wave8n4": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_bpreshuffle_wave1": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_minterleave": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_fused": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_pipeline": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_pipeline_bpreshuffle": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_mouter": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_mouter_tunable": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_wave8n2": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
    "a8w8_mxscale_bmm_wave4m2_selfload": "gfx950/opus_gemm_traits_a8w8_scale_gfx950.cuh",
}

KERNEL_FUNC_MAP = {
    "a8w8_blockscale_mxfp8": "opus_gemm_mxfp8_4wave",
    "a8w8_mxfp8_co": "gemm_a8w8_mxfp8_body",
    "a8w8_mxfp8_bpreshuffle_co": "gemm_a8w8_mxfp8_body",
    # a4w4_mxfp4_nt_co: the __device__ body the gen_co stub wraps (build_co.py).
    "a4w4_mxfp4_nt_co": "opus_mxfp4::gemm_a4w4_mxfp4_nt_body",
    "a4w4_mxfp4_nt_small": "gemm_a4w4_mxfp4_nt_small_kernel",
    "a8w8_blockscale_mxscale_gemm_bpreshuffle": "opus_gemm_blockscale_mxscale_bpreshuffle_4wave_kernel",
    # a4w4_mxfp4_nt_bpreshuffle_co: the __device__ body the gen_co stub wraps (build_co.py).
    "a4w4_mxfp4_nt_bpreshuffle_co": "opus_mxfp4_bpreshuffle::gemm_a4w4_mxfp4_nt_bpreshuffle_body",
    "a4w4_mxfp4_nt_bpreshuffle_small": "gemm_a4w4_mxfp4_nt_bpreshuffle_small_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_compact": "opus_bmm_mxscale_compact_kernel",
    "a8w8_mxscale_bmm_compact": "opus_bmm_mxscale_compact_kernel",
    "a8w8_scale": "gemm_a8w8_scale_kernel",
    "a8w8_mxscale": "gemm_a8w8_scale_kernel",
    "a8w8": "gemm_a8w8_noscale_kernel",
    "a16w16": "gemm_a16w16_kernel",
    "a16w16_flatmm": "gemm_a16w16_flatmm_kernel",
    "a16w16_flatmm_splitk": "gemm_a16w16_flatmm_splitk_kernel",
    "a16w16_persistent": "gemm_a16w16_persistent_kernel",
    "a16w16_mono_tile": "gemm_a16w16_mono_tile_kernel_gfx950",
    # Body wrapped by the extern "C" entry of each pre-built image.
    "a16w16_4wave": "gemm_a16w16_4wave_body",
    "a16w16_4wave_ws": "gemm_a16w16_4wave_body",
    "a8w8_mxscale_bmm_flatmm_splitk": "gemm_a8w8_mxscale_flatmm_splitk_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect": "gemm_a8w8_mxscale_flatmm_splitk_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen": "gemm_a8w8_mxscale_flatmm_splitk_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_blds": "gemm_a8w8_mxscale_flatmm_splitk_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_allwave": "gemm_a8w8_mxscale_flatmm_splitk_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_wave8n4": "gemm_a8w8_mxscale_bpreshuffle_wave8_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1": "gemm_a8w8_mxscale_bpreshuffle_wave8_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds": "gemm_a8w8_mxscale_bpreshuffle_wave8_kernel",
    "a8w8_mxscale_bmm_bpreshuffle_wave1": "gemm_a8w8_mxscale_bpreshuffle_wave1_kernel",
    "a8w8_mxscale_bmm_minterleave": "gemm_a8w8_mxscale_flatmm_minterleave_kernel",
    "a8w8_mxscale_bmm_fused": "gemm_a8w8_mxscale_flatmm_splitk_kernel",
    # pipeline: default; the emit fn selects the real kernel per-kid from flags.
    "a8w8_mxscale_bmm_pipeline": "gemm_a8w8_scale_kernel",
    "a8w8_mxscale_bmm_pipeline_bpreshuffle": "gemm_a8w8_scale_kernel",
    "a8w8_mxscale_bmm_mouter": "gemm_a8w8_mxscale_flatmm_splitk_mouter_kernel",
    "a8w8_mxscale_bmm_mouter_tunable": "gemm_a8w8_mxscale_flatmm_splitk_mouter_kernel",
    "a8w8_mxscale_bmm_wave8n2": "gemm_a8w8_mxscale_flatmm_splitk_wave8n2_kernel",
    "a8w8_mxscale_bmm_wave4m2_selfload": "gemm_a8w8_mxscale_flatmm_splitk_wave4m2_selfload_kernel",
}

KERNEL_FUNC_MAP_4G_SAFE = {
    "a16w16": "gemm_a16w16_4g_safe_kernel",
    "a16w16_persistent": "gemm_a16w16_persistent_4g_safe_kernel",
    "a16w16_mono_tile": "gemm_a16w16_mono_tile_4g_safe_kernel_gfx950",
}

TRAITS_NAME_MAP = {
    "a8w8_blockscale_mxfp8": "opus_gemm_mxfp8_4wave_tile_traits",
    "a8w8_mxfp8_co": "opus_mxfp8_traits",
    "a8w8_mxfp8_bpreshuffle_co": "opus_mxfp8_traits",
    "a4w4_mxfp4_nt_co": "opus_mxfp4_nt_traits",
    "a4w4_mxfp4_nt_small": "opus_gemm_a4w4_mxfp4_nt_small_traits_gfx950",
    "a8w8_blockscale_mxscale_gemm_bpreshuffle": "opus_gemm_blockscale_mxscale_bpreshuffle_4wave_pin_agpr_traits_gfx950",
    "a4w4_mxfp4_nt_bpreshuffle_co": "opus_mxfp4_nt_bpreshuffle_traits",
    "a4w4_mxfp4_nt_bpreshuffle_small": "opus_gemm_a4w4_mxfp4_nt_bpreshuffle_small_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_compact": "opus_bmm_mxscale_compact_traits_gfx950",
    "a8w8_mxscale_bmm_compact": "opus_bmm_mxscale_compact_traits_gfx950",
    "a8w8_scale": "opus_gemm_a8w8_scale_traits_gfx950",
    "a8w8_mxscale": "opus_gemm_a8w8_scale_traits_gfx950",
    "a8w8": "opus_gemm_a8w8_noscale_traits_gfx950",
    "a16w16": "opus_gemm_a16w16_traits_gfx950",
    "a16w16_flatmm": "opus_gemm_a16w16_flatmm_traits_gfx950",
    "a16w16_flatmm_splitk": "opus_flatmm_splitk_traits_gfx950",
    "a16w16_persistent": "opus_gemm_a16w16_persistent_traits_gfx950",
    "a16w16_mono_tile": "opus_gemm_a16w16_mono_tile_traits_gfx950",
    "a16w16_4wave": "opus_gemm_a16w16_4wave_traits_gfx950",
    "a16w16_4wave_ws": "opus_gemm_a16w16_4wave_traits_gfx950",
    "a8w8_mxscale_bmm_flatmm_splitk": "opus_gemm_a8w8_mxscale_flatmm_splitk_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect": "opus_gemm_a8w8_mxscale_flatmm_splitk_bpreshuffle_bdirect_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen": "opus_gemm_a8w8_mxscale_flatmm_splitk_bpreshuffle_bdirect_tilen_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_blds": "opus_gemm_a8w8_mxscale_flatmm_splitk_bpreshuffle_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_allwave": "opus_gemm_a8w8_mxscale_flatmm_splitk_bpreshuffle_allwave_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_wave8n4": "opus_gemm_a8w8_mxscale_bpreshuffle_wave8n4_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1": "opus_gemm_a8w8_mxscale_bpreshuffle_wavetm1_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds": "opus_gemm_a8w8_mxscale_bpreshuffle_wavetm1_blds_traits_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_wave1": "opus_gemm_a8w8_mxscale_bpreshuffle_wave1_traits_gfx950",
    "a8w8_mxscale_bmm_minterleave": "opus_gemm_a8w8_mxscale_flatmm_splitk_traits_gfx950",
    "a8w8_mxscale_bmm_fused": "opus_gemm_a8w8_mxscale_flatmm_splitk_traits_gfx950",
    "a8w8_mxscale_bmm_pipeline": "opus_gemm_a8w8_scale_traits_gfx950",
    "a8w8_mxscale_bmm_pipeline_bpreshuffle": "opus_gemm_a8w8_scale_bpreshuffle_traits_gfx950",
    "a8w8_mxscale_bmm_mouter": "opus_gemm_a8w8_mxscale_flatmm_splitk_traits_gfx950",
    "a8w8_mxscale_bmm_mouter_tunable": "opus_gemm_a8w8_mxscale_flatmm_splitk_traits_gfx950",
    "a8w8_mxscale_bmm_wave8n2": "opus_gemm_a8w8_mxscale_flatmm_splitk_traits_gfx950",
    "a8w8_mxscale_bmm_wave4m2_selfload": "opus_gemm_a8w8_mxscale_flatmm_splitk_traits_gfx950",
}

KARGS_NAME_MAP = {
    "a8w8_blockscale_mxfp8": "opus_gemm_blockscale_mxscale_bpreshuffle_kargs_gfx950",
    "a8w8_mxfp8_co": "opus_gemm_mxfp8_kargs_gfx950",
    "a8w8_mxfp8_bpreshuffle_co": "opus_gemm_mxfp8_kargs_gfx950",
    "a4w4_mxfp4_nt_co": "opus_gemm_mxfp4_kargs_gfx950",
    "a4w4_mxfp4_nt_small": "opus_gemm_mxfp4_small_kargs_gfx950",
    "a8w8_blockscale_mxscale_gemm_bpreshuffle": "opus_gemm_blockscale_mxscale_bpreshuffle_kargs_gfx950",
    "a4w4_mxfp4_nt_bpreshuffle_co": "opus_gemm_mxfp4_bpreshuffle_kargs_gfx950",
    "a4w4_mxfp4_nt_bpreshuffle_small": "opus_gemm_mxfp4_bpreshuffle_small_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_compact": "opus_bmm_compact_kargs_gfx950",
    "a8w8_mxscale_bmm_compact": "opus_bmm_compact_kargs_gfx950",
    "a8w8_scale": "opus_gemm_scale_kargs_gfx950",
    "a8w8_mxscale": "opus_gemm_scale_kargs_gfx950",
    "a8w8": "opus_gemm_noscale_kargs_gfx950",
    "a16w16": "opus_gemm_noscale_kargs_gfx950",
    "a16w16_flatmm": "opus_gemm_flatmm_kargs_gfx950",
    "a16w16_flatmm_splitk": "opus_gemm_flatmm_splitk_kargs_gfx950",
    "a16w16_persistent": "opus_gemm_persistent_kargs_gfx950",
    "a16w16_mono_tile": "opus_gemm_mono_tile_kargs_gfx950",
    "a16w16_4wave": "opus_gemm_a16w16_4wave_kargs_gfx950",
    "a16w16_4wave_ws": "opus_gemm_a16w16_4wave_kargs_gfx950",
    "a8w8_mxscale_bmm_flatmm_splitk": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_blds": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_allwave": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_wave8n4": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_bpreshuffle_wave1": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_minterleave": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_fused": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_pipeline": "opus_gemm_scale_kargs_gfx950",
    "a8w8_mxscale_bmm_pipeline_bpreshuffle": "opus_gemm_scale_kargs_gfx950",
    "a8w8_mxscale_bmm_mouter": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_mouter_tunable": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_wave8n2": "opus_gemm_scale_splitk_kargs_gfx950",
    "a8w8_mxscale_bmm_wave4m2_selfload": "opus_gemm_scale_splitk_kargs_gfx950",
}


def splitk_reduce_extra_device_instantiations():
    # gfx950 carries a second reduce kernel: the mmajor BMM reduce used by the
    # a8w8_mxscale BMM split-K launchers (VEC=8/BLOCK=128, explicit C strides,
    # no bias fold). Those launchers <<<>>> it from their fused host TU and only
    # see a forward decl, so exactly one TU must own the device kernel plus its
    # host stub. It lives in the same splitk_reduce_gfx950.cuh as the baseline
    # reduce, so it rides along in this TU; that keeps opus_bmm.cu out of the
    # device pass entirely, matching opus_gemm.cu.
    return (
        "// mmajor BMM reduce (a8w8_mxscale split-K launchers)\n"
        "template __global__ void opus_bmm_splitk_reduce_kernel<__bf16, 8, 128>(\n"
        "    const void*, __bf16*,\n"
        "    int, int, int, int, int, int, int, int);\n"
        "template __global__ void opus_bmm_splitk_reduce_kernel<float, 8, 128>(\n"
        "    const void*, float*,\n"
        "    int, int, int, int, int, int, int, int);\n"
        "// fp16 output (a4w4 bpreshuffle split-K launchers)\n"
        "template __global__ void splitk_reduce_kernel<16, 64, fp16_t, false, fp16_t, true>(\n"
        "    const void*, fp16_t*, int, int, int, int, int, int,\n"
        "    const fp16_t*, int);\n"
    )


SPLITK_REDUCE_EXTRA_MAP = {
    "device_instantiations": splitk_reduce_extra_device_instantiations,
}

register_arch_map("gfx950", "pipeline_header", PIPELINE_HEADER_MAP)
register_arch_map("gfx950", "traits_header", TRAITS_HEADER_MAP)
register_arch_map("gfx950", "kernel_func", KERNEL_FUNC_MAP)
register_arch_map("gfx950", "traits_name", TRAITS_NAME_MAP)
register_arch_map("gfx950", "kargs_name", KARGS_NAME_MAP)
register_arch_map("gfx950", "splitk_reduce_extra", SPLITK_REDUCE_EXTRA_MAP)


# ---------------- gfx950 validators ----------------

VALID_BF16_MFMA = {(16, 16, 32), (32, 32, 16)}
# Flatmm pipeline currently only supports W_M < 32 (ra layout relies on
# LOAD_GROUP_M_LANE == 1). W_M == 32 (LGML == 4) path not rewritten.
VALID_FLATMM_MFMA = {(16, 16, 32)}
VALID_FLATMM_SPLITK_MFMA = {(16, 16, 32)}
VALID_PERSISTENT_MFMA = {(16, 16, 32)}
VALID_MONO_TILE_MFMA = {(16, 16, 32)}


def _validate_a16w16(k: OpusGemmInstance):
    """Validate a gfx950 split-barrier a16w16 instance at codegen time."""
    errors = []
    sizeof_da = 2  # bf16

    T_K = 1
    HALF_B_M = k.B_M // 2
    HALF_B_N = k.B_N // 2
    num_waves = k.T_M * k.T_N * T_K
    smem_linear_wave = WARP_SIZE * 16 // sizeof_da  # 512

    if k.BLOCK_SIZE > 512:
        errors.append(f"BLOCK_SIZE={k.BLOCK_SIZE} exceeds 512")

    if k.T_M != 2:
        errors.append(f"T_M={k.T_M} must be 2")

    if k.BLOCK_SIZE != num_waves * WARP_SIZE:
        errors.append(
            f"BLOCK_SIZE={k.BLOCK_SIZE} != "
            f"{k.T_M}*{k.T_N}*{T_K}*{WARP_SIZE}={num_waves * WARP_SIZE}"
        )

    if k.T_N % k.T_M != 0:
        errors.append(f"T_N={k.T_N} not divisible by T_M={k.T_M}")

    if (k.W_M, k.W_N, k.W_K) not in VALID_BF16_MFMA:
        errors.append(f"WAVE=({k.W_M},{k.W_N},{k.W_K}) not in {VALID_BF16_MFMA}")
    if WARP_SIZE % k.W_M != 0:
        errors.append(f"WARP_SIZE not divisible by W_M={k.W_M}")
    if WARP_SIZE % k.W_N != 0:
        errors.append(f"WARP_SIZE not divisible by W_N={k.W_N}")
    if k.W_M % k.T_N != 0:
        errors.append(f"W_M={k.W_M} not divisible by T_N={k.T_N}")
    if k.W_N % k.T_N != 0:
        errors.append(f"W_N={k.W_N} not divisible by T_N={k.T_N}")

    expected_vec = 16 // sizeof_da
    if k.VEC_A != expected_vec:
        errors.append(f"VEC_A={k.VEC_A} must be {expected_vec}")

    if k.B_M % 2 != 0 or k.B_N % 2 != 0:
        errors.append(f"B_M={k.B_M}, B_N={k.B_N} must be even")
    if HALF_B_M % (k.W_M * k.T_M) != 0:
        errors.append(f"HALF_B_M={HALF_B_M} not div by W_M*T_M={k.W_M * k.T_M}")
    if HALF_B_N % (k.W_N * k.T_N) != 0:
        errors.append(f"HALF_B_N={HALF_B_N} not div by W_N*T_N={k.W_N * k.T_N}")
    if k.B_K % k.W_K != 0:
        errors.append(f"B_K={k.B_K} not div by W_K={k.W_K}")

    E_M = HALF_B_M // (k.W_M * k.T_M) if (k.W_M * k.T_M) else 0
    E_N = HALF_B_N // (k.W_N * k.T_N) if (k.W_N * k.T_N) else 0
    E_K = k.B_K // k.W_K if k.W_K else 0

    if smem_linear_wave % k.B_K != 0:
        errors.append(f"smem_linear_wave={smem_linear_wave} not div by B_K={k.B_K}")
    else:
        smem_sub = smem_linear_wave // k.B_K
        if HALF_B_M % smem_sub != 0:
            errors.append(f"HALF_B_M={HALF_B_M} not div by smem_sub={smem_sub}")
        if HALF_B_N % smem_sub != 0:
            errors.append(f"HALF_B_N={HALF_B_N} not div by smem_sub={smem_sub}")

    for name, num, den in [
        ("a_buffer_load_insts", HALF_B_M * k.B_K, k.BLOCK_SIZE * k.VEC_A),
        ("b_buffer_load_insts", HALF_B_N * k.B_K, k.BLOCK_SIZE * k.VEC_B),
        ("a_ds_read_insts", E_M * E_K * k.W_M * k.W_K, WARP_SIZE * k.VEC_A),
        ("b_ds_read_insts", E_N * E_K * k.W_N * k.W_K, WARP_SIZE * k.VEC_B),
    ]:
        if den == 0 or num % den != 0 or num // den < 1:
            errors.append(f"{name}={num}/{den} invalid")

    for tag, ww, vec in [
        ("ra", k.W_M * k.W_K, k.VEC_A),
        ("rb", k.W_N * k.W_K, k.VEC_B),
    ]:
        denom = WARP_SIZE * vec
        if ww < denom or ww % denom != 0:
            errors.append(f"{tag}: W*W_K={ww} must be >= and div by {denom}")

    if k.VEC_B and k.B_K % k.VEC_B == 0:
        threads_k_b = k.B_K // k.VEC_B
        if k.BLOCK_SIZE % threads_k_b == 0:
            thr_n = k.BLOCK_SIZE // threads_k_b
            if HALF_B_N % thr_n != 0:
                errors.append(f"gb: HALF_B_N={HALF_B_N} not div by {thr_n}")

    if smem_linear_wave % k.B_K == 0:
        smem_sub = smem_linear_wave // k.B_K
        if smem_sub and HALF_B_N % smem_sub == 0:
            smem_n_rep = HALF_B_N // smem_sub
            if smem_n_rep % num_waves != 0:
                errors.append(f"sb: smem_n_rep={smem_n_rep} not div by {num_waves}")

    for tag, vec in [("ga", k.VEC_A), ("gb", k.VEC_B)]:
        if vec and k.B_K // vec > WARP_SIZE:
            errors.append(f"{tag}: B_K/VEC={k.B_K // vec} > WARP_SIZE")

    agpr_per_mfma = (k.W_M * k.W_N) // WARP_SIZE
    total_agprs = 4 * E_M * E_N * agpr_per_mfma
    if total_agprs >= 256:
        errors.append(f"AGPR={total_agprs} must be < 256")

    if smem_linear_wave % k.B_K == 0:
        smem_sub = smem_linear_wave // k.B_K
        smem_m_rep = (
            HALF_B_M // smem_sub if smem_sub and HALF_B_M % smem_sub == 0 else 0
        )
        smem_n_rep = (
            HALF_B_N // smem_sub if smem_sub and HALF_B_N % smem_sub == 0 else 0
        )
        smem_padding = 2 * 16 // sizeof_da
        smem_a = smem_m_rep * (smem_linear_wave + smem_padding) * sizeof_da
        smem_b = smem_n_rep * (smem_linear_wave + smem_padding) * sizeof_da
        total_lds = (smem_a + smem_b) * 4
        if total_lds > 160 * 1024:
            errors.append(f"LDS={total_lds // 1024}KiB exceeds 160KiB")

    vgpr_ops = 4 * E_K * (E_M + 2 * E_N)
    vgpr_est = vgpr_ops + 80
    if vgpr_est > 256:
        errors.append(f"VGPR_est={vgpr_est} exceeds 256")
    if vgpr_est + total_agprs > 512:
        errors.append(f"VGPR+AGPR={vgpr_est + total_agprs} exceeds 512")

    required_bk = k.T_N * k.W_K // 2
    if k.B_K != required_bk:
        errors.append(
            f"B_K={k.B_K} must equal T_N*W_K/2={required_bk} "
            f"(ra/rb layout E_K/T_N coupling)"
        )

    if errors:
        msg = f"Invalid a16w16 instance '{k.name}':\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ValueError(msg)

    return {
        "E_M": E_M,
        "E_N": E_N,
        "E_K": E_K,
        "agprs": total_agprs,
        "vgpr_est": vgpr_est,
        "lds_bytes": total_lds if smem_linear_wave % k.B_K == 0 else -1,
        "min_k": 2 * k.B_K,
    }


def _validate_a16w16_flatmm(k: OpusGemmInstance):
    """gfx950 a16w16_flatmm validator. See historical opus_gemm_codegen._validate_a16w16_flatmm."""
    errors = []
    sizeof_da = 2

    if k.BLOCK_SIZE != 256:
        errors.append(f"BLOCK_SIZE={k.BLOCK_SIZE} must be 256 (4-wave warp-spec)")
    if k.T_M != 2:
        errors.append(f"T_M={k.T_M} must be 2")
    if k.T_N != 1:
        errors.append(f"T_N={k.T_N} must be 1")

    if (k.W_M, k.W_N, k.W_K) not in VALID_FLATMM_MFMA:
        errors.append(
            f"WAVE=({k.W_M},{k.W_N},{k.W_K}) not in {VALID_FLATMM_MFMA} "
            f"(flatmm ra layout requires W_M<32)"
        )
    if k.W_M >= 32:
        errors.append(f"W_M={k.W_M}: flatmm LGML=4 path not implemented")

    expected_vec = 16 // sizeof_da
    if k.VEC_A != expected_vec or k.VEC_B != expected_vec:
        errors.append(f"VEC_A={k.VEC_A}, VEC_B={k.VEC_B} must be {expected_vec}")
    if k.VEC_C != 4:
        errors.append(f"VEC_C={k.VEC_C} must be 4")

    LOAD_GROUP_M = 64 if k.W_M >= 32 else 32
    LOAD_GROUP_N = 64 if k.W_N >= 32 else 32
    LOAD_GROUP_K = k.W_K * 2
    if k.B_M % LOAD_GROUP_M != 0:
        errors.append(f"B_M={k.B_M} not div by LOAD_GROUP_M={LOAD_GROUP_M}")
    if k.B_N % LOAD_GROUP_N != 0:
        errors.append(f"B_N={k.B_N} not div by LOAD_GROUP_N={LOAD_GROUP_N}")
    if k.B_K % LOAD_GROUP_K != 0:
        errors.append(f"B_K={k.B_K} not div by LOAD_GROUP_K={LOAD_GROUP_K}")

    num_load_groups_per_bm = k.B_M // LOAD_GROUP_M
    num_load_groups_per_bn = k.B_N // LOAD_GROUP_N
    num_load_groups_per_bk = k.B_K // LOAD_GROUP_K

    smem_linear_wave = WARP_SIZE * 16 // sizeof_da
    smem_sub = smem_linear_wave // LOAD_GROUP_K
    slots = LOAD_GROUP_M // smem_sub
    smem_padding = 16 // sizeof_da if k.W_M >= 32 else 2 * 16 // sizeof_da
    smem_per_group_load_size = slots * (smem_linear_wave + smem_padding) * sizeof_da

    if k.WG_PER_CU not in (1, 2):
        errors.append(f"WG_PER_CU={k.WG_PER_CU} must be 1 or 2")

    lds_total = 163840
    max_lds_per_wg = lds_total // max(k.WG_PER_CU, 1)
    per_block_iter = (
        (num_load_groups_per_bm + num_load_groups_per_bn)
        * num_load_groups_per_bk
        * smem_per_group_load_size
    )
    pfk = max_lds_per_wg // per_block_iter if per_block_iter > 0 else 0
    if pfk < 3:
        errors.append(
            f"prefetch_k_iter={pfk} < 3 "
            f"(LDS budget {max_lds_per_wg} / per-iter {per_block_iter})"
        )

    min_k = pfk * k.B_K
    lds_footprint = pfk * per_block_iter

    if errors:
        msg = f"Invalid a16w16_flatmm instance '{k.name}':\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ValueError(msg)

    return {
        "pfk": pfk,
        "min_k": min_k,
        "lds_bytes": lds_footprint,
        "slots": slots,
        "groups_bm": num_load_groups_per_bm,
        "groups_bn": num_load_groups_per_bn,
        "groups_bk": num_load_groups_per_bk,
    }


def _validate_a16w16_flatmm_splitk(k: OpusGemmInstance):
    """gfx950 a16w16_flatmm_splitk validator."""
    errors = []
    sizeof_da = 2

    if k.BLOCK_SIZE != 256:
        errors.append(f"BLOCK_SIZE={k.BLOCK_SIZE} must be 256 (4-wave warp-spec)")
    if k.T_M != 2:
        errors.append(f"T_M={k.T_M} must be 2")
    if k.T_N != 1:
        errors.append(f"T_N={k.T_N} must be 1")

    if (k.W_M, k.W_N, k.W_K) not in VALID_FLATMM_SPLITK_MFMA:
        errors.append(
            f"WAVE=({k.W_M},{k.W_N},{k.W_K}) not in {VALID_FLATMM_SPLITK_MFMA} "
            f"(flatmm_splitk ra layout requires W_M<32)"
        )
    if k.W_M >= 32:
        errors.append(f"W_M={k.W_M}: flatmm_splitk LGML=4 path not implemented")

    expected_vec = 16 // sizeof_da
    if k.VEC_A != expected_vec or k.VEC_B != expected_vec:
        errors.append(f"VEC_A={k.VEC_A}, VEC_B={k.VEC_B} must be {expected_vec}")
    if k.VEC_C != 4:
        errors.append(f"VEC_C={k.VEC_C} must be 4")

    LOAD_GROUP_M = 64 if k.W_M >= 32 else 32
    LOAD_GROUP_N = 64 if k.W_N >= 32 else 32
    LOAD_GROUP_K = k.W_K * 2
    if k.B_M % LOAD_GROUP_M != 0:
        errors.append(f"B_M={k.B_M} not div by LOAD_GROUP_M={LOAD_GROUP_M}")
    if k.B_N % LOAD_GROUP_N != 0:
        errors.append(f"B_N={k.B_N} not div by LOAD_GROUP_N={LOAD_GROUP_N}")
    if k.B_K % LOAD_GROUP_K != 0:
        errors.append(f"B_K={k.B_K} not div by LOAD_GROUP_K={LOAD_GROUP_K}")

    num_load_groups_per_bm = k.B_M // LOAD_GROUP_M
    num_load_groups_per_bn = k.B_N // LOAD_GROUP_N
    num_load_groups_per_bk = k.B_K // LOAD_GROUP_K

    smem_linear_wave = WARP_SIZE * 16 // sizeof_da
    smem_sub = smem_linear_wave // LOAD_GROUP_K
    slots = LOAD_GROUP_M // smem_sub
    smem_padding = 16 // sizeof_da if k.W_M >= 32 else 2 * 16 // sizeof_da
    smem_per_group_load_size = slots * (smem_linear_wave + smem_padding) * sizeof_da

    if k.WG_PER_CU not in (1, 2):
        errors.append(f"WG_PER_CU={k.WG_PER_CU} must be 1 or 2")

    lds_total = 163840
    max_lds_per_wg = lds_total // max(k.WG_PER_CU, 1)
    per_block_iter = (
        (num_load_groups_per_bm + num_load_groups_per_bn)
        * num_load_groups_per_bk
        * smem_per_group_load_size
    )
    pfk = max_lds_per_wg // per_block_iter if per_block_iter > 0 else 0
    if pfk < 3:
        errors.append(
            f"prefetch_k_iter={pfk} < 3 "
            f"(LDS budget {max_lds_per_wg} / per-iter {per_block_iter})"
        )

    com_rep_m = k.B_M // (k.W_M * 2)
    com_rep_n = k.B_N // k.W_N
    if k.WG_PER_CU == 1 and com_rep_m * com_rep_n > 16:
        errors.append(
            f"WG_PER_CU=1 requires COM_REP_M*COM_REP_N<=16 "
            f"(got {com_rep_m * com_rep_n}={com_rep_m}*{com_rep_n}); "
            f"larger WG=1 tiles spill VGPR to scratch, ~1000x slower"
        )

    min_k = pfk * k.B_K
    lds_footprint = pfk * per_block_iter

    if errors:
        msg = f"Invalid a16w16_flatmm_splitk instance '{k.name}':\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ValueError(msg)

    return {
        "pfk": pfk,
        "min_k": min_k,
        "lds_bytes": lds_footprint,
        "slots": slots,
        "com_rep_m": com_rep_m,
        "com_rep_n": com_rep_n,
    }


def _validate_a16w16_persistent(k: OpusGemmInstance):
    """gfx950 a16w16_persistent validator. Delegates to the shared split-barrier
    validator (which itself is arch-aware on ra/rb stride checks).
    """
    if (k.W_M, k.W_N, k.W_K) not in VALID_PERSISTENT_MFMA:
        raise ValueError(
            f"Invalid a16w16_persistent instance '{k.name}':\n"
            f"  - WAVE=({k.W_M},{k.W_N},{k.W_K}) not in {VALID_PERSISTENT_MFMA}"
        )
    if k.BLOCK_SIZE != 512:
        raise ValueError(
            f"Invalid a16w16_persistent instance '{k.name}':\n"
            f"  - BLOCK_SIZE={k.BLOCK_SIZE} must be 512 (mouter 8-wave WG)"
        )
    return _validate_a16w16(k)


def _validate_a16w16_mono_tile(k: OpusGemmInstance):
    """gfx950 a16w16_mono_tile validator."""
    errors = []
    sizeof_da = 2

    if k.BLOCK_SIZE != 512:
        errors.append(f"BLOCK_SIZE={k.BLOCK_SIZE} must be 512 (mono-tile 8-wave WG)")
    if k.T_M != 2:
        errors.append(f"T_M={k.T_M} must be 2 (mono-tile locked)")
    if k.T_N != 4:
        errors.append(f"T_N={k.T_N} must be 4 (mono-tile locked)")
    if (k.W_M, k.W_N, k.W_K) not in VALID_MONO_TILE_MFMA:
        errors.append(f"WAVE=({k.W_M},{k.W_N},{k.W_K}) not in {VALID_MONO_TILE_MFMA}")

    expected_vec = 16 // sizeof_da
    if k.VEC_A != expected_vec or k.VEC_B != expected_vec or k.VEC_C != expected_vec:
        errors.append(f"VEC=({k.VEC_A},{k.VEC_B},{k.VEC_C}) must all be {expected_vec}")

    if k.B_M > 192:
        errors.append(f"B_M={k.B_M} exceeds mono-tile cap of 192")

    if k.has_oob:
        errors.append("mono-tile is intrinsically non-OOB; has_oob must be False")

    if k.B_M % (k.W_M * k.T_M) != 0:
        errors.append(f"B_M={k.B_M} not div by W_M*T_M={k.W_M * k.T_M}")
    if k.B_N % (k.W_N * k.T_N) != 0:
        errors.append(f"B_N={k.B_N} not div by W_N*T_N={k.W_N * k.T_N}")
    if k.B_K % (k.W_K * 1) != 0:
        errors.append(f"B_K={k.B_K} not div by W_K*T_K={k.W_K}")

    E_M = k.B_M // (k.W_M * k.T_M) if (k.W_M * k.T_M) else 0
    E_N = k.B_N // (k.W_N * k.T_N) if (k.W_N * k.T_N) else 0
    E_K = k.B_K // k.W_K if k.W_K else 0

    if k.T_M and (E_N * k.T_M) % k.T_N != 0:
        errors.append(
            f"E_N={E_N} not div by T_N/T_M={k.T_N // k.T_M} "
            f"(mono-tile rb layout grouping; needs B_N % 128 == 0)"
        )

    smem_linear_wave = WARP_SIZE * 16 // sizeof_da
    if k.B_K and smem_linear_wave % k.B_K != 0:
        errors.append(
            f"B_K={k.B_K} does not divide smem_linear_wave={smem_linear_wave}"
        )
        total_lds = -1
    elif k.B_K:
        smem_sub = smem_linear_wave // k.B_K
        num_waves = k.BLOCK_SIZE // WARP_SIZE
        if k.B_M % smem_sub != 0:
            errors.append(f"B_M={k.B_M} not div by smem_sub={smem_sub}")
        if k.B_N % smem_sub != 0:
            errors.append(f"B_N={k.B_N} not div by smem_sub={smem_sub}")
        smem_m_rep = k.B_M // smem_sub if smem_sub else 0
        smem_n_rep = k.B_N // smem_sub if smem_sub else 0
        if smem_m_rep < num_waves or (smem_m_rep % num_waves) != 0:
            errors.append(
                f"smem_m_rep={smem_m_rep} must be >= {num_waves} "
                f"and divisible by {num_waves}"
            )
        if smem_n_rep < num_waves or (smem_n_rep % num_waves) != 0:
            errors.append(
                f"smem_n_rep={smem_n_rep} must be >= {num_waves} "
                f"and divisible by {num_waves}"
            )
        if k.T_N and (k.W_M % k.T_N) != 0:
            errors.append(f"W_M={k.W_M} not div by T_N={k.T_N} (mono-tile ra layout)")
        else:
            ratio = k.W_M // k.T_N
            if ratio and smem_sub % ratio != 0:
                errors.append(
                    f"smem_sub={smem_sub} not div by W_M/T_N={ratio} (ra layout)"
                )
            else:
                smem_sub_e_m = smem_sub // ratio if ratio else 0
                if smem_sub_e_m == 0 or (E_M % smem_sub_e_m) != 0:
                    errors.append(
                        f"E_M={E_M} not div by smem_sub_e_m={smem_sub_e_m} "
                        f"(ra layout)"
                    )

        smem_padding = 2 * 16 // sizeof_da
        smem_a_one = smem_m_rep * (smem_linear_wave + smem_padding) * sizeof_da
        smem_b_one = smem_n_rep * (smem_linear_wave + smem_padding) * sizeof_da
        total_lds = smem_a_one * 2 + smem_b_one * 3
        if total_lds > 160 * 1024:
            errors.append(f"LDS={total_lds // 1024}KiB exceeds 160KiB")
    else:
        total_lds = -1

    if errors:
        msg = f"Invalid a16w16_mono_tile instance '{k.name}':\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ValueError(msg)

    return {
        "E_M": E_M,
        "E_N": E_N,
        "E_K": E_K,
        "lds_bytes": total_lds,
        "min_k": 2 * k.B_K,
    }


def gen_persistent_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    A16W16_LAUNCH_HOST_EXTRA,
    **_unused,
):
    """gfx950 a16w16_persistent launcher emit. See gen_instances.opus_gemm_codegen._gen_persistent_instance."""
    _kargs_explicit_param, fwd_decl_kargs_tpl, fwd_decl_kargs_fnarg = (
        kargs_template_vars(k.kernel_tag, kargs_name)
    )
    has_oob_str = "true" if k.has_oob else "false"

    traits_aliases = f"""
template <typename D_C>
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, D_C, fp32_t>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>,
    opus::seq<{k.T_M}, {k.T_N}, 1>,
    opus::seq<{k.W_M}, {k.W_N}, {k.W_K}>,
    {has_oob_str},
    {k.cachectl_a},
    {k.cachectl_b},
    {cg.num_xcd}>;
"""

    min_k = 2 * k.B_K
    k_check = f"""
    int loops_ = (K + {k.B_K} - 1) / {k.B_K};
    AITER_CHECK(loops_ >= 2,
        "K=", K, " too small for B_K={k.B_K}, need K >= {min_k}");
    AITER_CHECK(loops_ % 2 == 0,
        "ceil_div(K, {k.B_K})=", loops_, " must be even (prefetch constraint)");
    AITER_CHECK(K % 2 == 0,
        "K=", K, " must be even (a16w16 family rejects odd K)");
    AITER_CHECK(M >= 1 && N >= 1, "M and N must be >= 1");
    AITER_CHECK(batch >= 1, "batch must be >= 1");
"""

    grid_setup = f"""
    const int NUM_CU = get_device_cu_num();
    constexpr int NUM_XCD = {cg.num_xcd};
    const int num_tiles_m = (M + {k.B_M} - 1) / {k.B_M};
    const int num_tiles_n = (N + {k.B_N} - 1) / {k.B_N};
    // The kernel's __launch_bounds__ keeps two workgroups resident per CU.
    constexpr int WG_PER_CU = 2;
    const int target_wgs = NUM_CU * WG_PER_CU;
    int split_m = std::max(1, (target_wgs + num_tiles_n - 1) / num_tiles_n);
    while (split_m < num_tiles_m && (num_tiles_m % split_m) != 0) split_m++;
    if (split_m > num_tiles_m) split_m = num_tiles_m;
    const int m_per_wg = num_tiles_m / split_m;
    AITER_CHECK(num_tiles_m % split_m == 0,
        "persistent: num_tiles_m=", num_tiles_m,
        " must be divisible by split_m=", split_m);

    // Pad grid.y so the XCD-local swizzle math stays bijective. See the
    // long comment in opus_gemm_pipeline_a16w16_persistent_gfx950.cuh
    // for why this is needed and why it is free on the large-M shapes
    // the swizzle is tuned for (split_m is already a multiple of
    // NUM_XCD there, so the pad is a no-op). When split_m < NUM_XCD
    // (small-M shapes like M=8192 N=8192 K=256), the pad multiplies
    // grid.y by NUM_XCD/split_m and the kernel's wave-uniform
    // early-return guard drops the over-shoot WGs.
    const int m_grp_per_xcd = (split_m + NUM_XCD - 1) / NUM_XCD;
    const int grid_y_padded = m_grp_per_xcd * NUM_XCD;

    kargs.m_per_wg = m_per_wg;
    kargs.num_tiles_n = num_tiles_n;
    kargs.split_m = split_m;          // un-padded; kernel uses for early-return
    kargs.m_grp_per_xcd = m_grp_per_xcd;

    dim3 grid(num_tiles_n, grid_y_padded, batch);
    dim3 block({k.BLOCK_SIZE});
"""

    preamble = instance_impl_preamble(
        '\n#include <algorithm>\n#include "gemm_dispatch_utils.h"'
    )
    host_tu_split = instance_impl_host_tu_split(
        traits_header,
        pipeline_header,
        fwd_decl_kargs_tpl,
        kernel_func,
        fwd_decl_kargs_fnarg,
    )
    INSTANCE_IMPL = f"""{preamble}
{host_tu_split}
{traits_aliases}
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
template <typename D_C>
void
{k.name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    std::optional<aiter_tensor_t> bias,
    int /*splitK*/)   // persistent ignores splitK; shares launch-table signature
{{{{
    int batch = XQ.size(0);
    int M = XQ.size(1);
    int N = WQ.size(1);
    int K = XQ.size(2);
{k_check}
    AITER_CHECK(!bias.has_value(),
        "bias is not supported on a16w16_persistent kid; use a16w16 "
        "split-barrier (kid 4..9) or a16w16_flatmm_splitk (kid 200..299)");

    {kargs_name} kargs{{{{}}}};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.m = M;
    kargs.n = N;
    kargs.k = K;
    kargs.batch = batch;
    kargs.stride_a = XQ.stride(1);
    kargs.stride_b = WQ.stride(1);
    kargs.stride_c = N;
    kargs.stride_a_batch = XQ.stride(0);
    kargs.stride_b_batch = WQ.stride(0);
    kargs.stride_c_batch = M * N;
{grid_setup}
    auto stream = aiter::getCurrentHIPStream();
    {kernel_func}<{k.name}_Traits<D_C>><<<grid, block, 0, stream>>>(kargs);

}}}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    record_one_instantiation(cg, k, kernel_func, kargs_name, A16W16_LAUNCH_HOST_EXTRA)


def gen_scale_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    A8W8_BLOCKSCALE_HOST_EXTRA,
    **_unused,
):
    """Emit the checked gfx950 A8W8 blockscale launcher."""
    _kargs_explicit_param, fwd_decl_kargs_tpl, fwd_decl_kargs_fnarg = (
        kargs_template_vars(k.kernel_tag, kargs_name)
    )
    traits_aliases = f"""
template <typename D_C>
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, D_C, fp32_t, {"unsigned char" if k.kernel_tag == "a8w8_mxscale" else "fp32_t"}>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>,
    opus::seq<{k.GROUP_M}, {k.GROUP_N}, {k.GROUP_K}>>;
"""

    preamble = instance_impl_preamble()
    host_tu_split = instance_impl_host_tu_split(
        traits_header,
        pipeline_header,
        fwd_decl_kargs_tpl,
        kernel_func,
        fwd_decl_kargs_fnarg,
    )
    INSTANCE_IMPL = f"""{preamble}
{host_tu_split}
{traits_aliases}
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
template <typename D_C>
void
{k.name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale)
{{{{
    AITER_CHECK(XQ.dim() == 3 && WQ.dim() == 3 && Y.dim() == 3,
        "opus_gemm_a8w8_blockscale_launch: XQ/WQ/Y must be 3D");
    AITER_CHECK(XQ.dtype() == AITER_DTYPE_fp8 && WQ.dtype() == AITER_DTYPE_fp8,
        "opus_gemm_a8w8_blockscale_launch: expected fp8 XQ/WQ");
    AITER_CHECK(Y.dtype() == AITER_DTYPE_fp32,
        "opus_gemm_a8w8_blockscale_launch: expected fp32 Y");
    AITER_CHECK(XQ.is_contiguous() && WQ.is_contiguous() && Y.is_contiguous(),
        "opus_gemm_a8w8_blockscale_launch: XQ/WQ must be K-contiguous "
        "and Y must be contiguous");
    int batch = XQ.size(0);
    int M = XQ.size(1);
    int N = WQ.size(1);
    int K = XQ.size(2);
    AITER_CHECK(batch >= 1 && WQ.size(0) == batch && Y.size(0) == batch,
        "opus_gemm_a8w8_blockscale_launch: batch dimensions must match");
    AITER_CHECK(WQ.size(2) == K && Y.size(1) == M && Y.size(2) == N,
        "opus_gemm_a8w8_blockscale_launch: tensor shapes must be "
        "[B,M,K], [B,N,K], [B,M,N]");
    AITER_CHECK(M >= 1 && N >= 1 && K >= {k.B_K},
        "opus_gemm_a8w8_blockscale_launch: requires positive M/N and "
        "K >= {k.B_K}");
    AITER_CHECK(M % {k.GROUP_M} == 0 && N % {k.GROUP_N} == 0 &&
                    K % {k.GROUP_K} == 0,
        "opus_gemm_a8w8_blockscale_launch: M/N/K must be divisible by "
        "scale groups ",
        {k.GROUP_M}, "/", {k.GROUP_N}, "/", {k.GROUP_K});

    // The pipeline primes two K tiles, then advances in pairs. Rejecting a
    // one-tile or odd-tile launch here prevents a negative final tile and an
    // out-of-range prefetch in device code.
    int loops_ = (K + {k.B_K} - 1) / {k.B_K};
    AITER_CHECK(loops_ >= 2,
        "opus_gemm_a8w8_blockscale_launch: ceil_div(K, B_K)=", loops_,
        " must be >= 2 (K=", K, ", B_K=", {k.B_K}, ")");
    AITER_CHECK(loops_ % 2 == 0,
        "opus_gemm_a8w8_blockscale_launch: ceil_div(K, B_K)=", loops_,
        " must be even (prefetch constraint)");
    AITER_CHECK(K % 2 == 0,
        "opus_gemm_a8w8_blockscale_launch: K must be even; got K=", K);

    using Traits = {k.name}_Traits<D_C>;

    int GROUP_M = {k.GROUP_M};
    int GROUP_N = {k.GROUP_N};
    int GROUP_K = {k.GROUP_K};
    int num_groups_m = M / GROUP_M;
    int num_groups_n = N / GROUP_N;
    int num_groups_k = K / GROUP_K;

    AITER_CHECK(x_scale.dtype() == AITER_DTYPE_fp32 &&
                    w_scale.dtype() == AITER_DTYPE_fp32,
        "opus_gemm_a8w8_blockscale_launch: expects fp32 scales");
    AITER_CHECK(x_scale.is_contiguous() && w_scale.is_contiguous(),
        "opus_gemm_a8w8_blockscale_launch: expects contiguous scales");
    AITER_CHECK(x_scale.device_id == XQ.device_id &&
                    w_scale.device_id == XQ.device_id,
        "opus_gemm_a8w8_blockscale_launch: scales must be on the XQ device");
    const bool x_scale_2d = x_scale.dim() == 2 && batch == 1 &&
        x_scale.size(0) == M && x_scale.size(1) == num_groups_k;
    const bool x_scale_3d = x_scale.dim() == 3 &&
        x_scale.size(0) == batch && x_scale.size(1) == M &&
        x_scale.size(2) == num_groups_k;
    const bool w_scale_2d = w_scale.dim() == 2 && batch == 1 &&
        w_scale.size(0) == num_groups_n && w_scale.size(1) == num_groups_k;
    const bool w_scale_3d = w_scale.dim() == 3 &&
        w_scale.size(0) == batch && w_scale.size(1) == num_groups_n &&
        w_scale.size(2) == num_groups_k;
    AITER_CHECK(x_scale_2d || x_scale_3d,
        "opus_gemm_a8w8_blockscale_launch: x_scale must be "
        "[B,M,K/128], or [M,K/128] when B=1");
    AITER_CHECK(w_scale_2d || w_scale_3d,
        "opus_gemm_a8w8_blockscale_launch: w_scale must be "
        "[B,N/128,K/128], or [N/128,K/128] when B=1");

    {kargs_name} kargs{{}};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.m = M;
    kargs.n = N;
    kargs.k = K;
    kargs.batch = batch;
    kargs.stride_a = K;
    kargs.stride_b = K;
    kargs.stride_c = N;
    kargs.stride_a_batch = M * K;
    kargs.stride_b_batch = N * K;
    kargs.stride_c_batch = M * N;

    kargs.ptr_sfa = x_scale.data_ptr();
    kargs.ptr_sfb = w_scale.data_ptr();
    kargs.stride_sfa = num_groups_k;
    kargs.stride_sfb = num_groups_k;
    kargs.stride_sfa_batch = num_groups_m * num_groups_k;
    kargs.stride_sfb_batch = num_groups_n * num_groups_k;

    int num_tiles_m = (M + {k.B_M} - 1) / {k.B_M};
    int num_tiles_n = (N + {k.B_N} - 1) / {k.B_N};
    dim3 grid(num_tiles_m * num_tiles_n, 1, batch);
    dim3 block({k.BLOCK_SIZE});

    auto stream = aiter::getCurrentHIPStream();
    {kernel_func}<{k.name}_Traits<D_C>><<<grid, block, 0, stream>>>(kargs);

}}}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    record_one_instantiation(cg, k, kernel_func, kargs_name, A8W8_BLOCKSCALE_HOST_EXTRA)


def gen_noscale_instance_gfx950(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    BIAS_HOST_VALIDATE,
    A16W16_KID_DISPATCH_TAGS,
    **_unused,
):
    """Emit a gfx950 A16W16 or A8W8 no-scale launcher."""
    kargs_explicit_param, fwd_decl_kargs_tpl, fwd_decl_kargs_fnarg = (
        kargs_template_vars(k.kernel_tag, kargs_name)
    )
    is_a16w16_split_barrier = k.kernel_tag == "a16w16"
    is_a16w16_traits_with_tile_wave = (
        is_a16w16_split_barrier  # gfx950 noscale only a16w16 SB
    )
    traits_extra = ""
    if is_a16w16_traits_with_tile_wave:
        traits_extra = (
            f",\n        opus::seq<{k.T_M}, {k.T_N}, 1>,"
            f"\n        opus::seq<{k.W_M}, {k.W_N}, {k.W_K}>"
        )

    min_k = 2 * k.B_K
    shape_preamble = ""
    if is_a16w16_split_barrier:
        k_check = f"""
    int loops_ = (K + {k.B_K} - 1) / {k.B_K};
    AITER_CHECK(loops_ >= 2,
        "K=", K, " too small for B_K={k.B_K}, need K >= {min_k}");
    AITER_CHECK(loops_ % 2 == 0,
        "ceil_div(K, {k.B_K})=", loops_, " must be even (prefetch constraint)");
    AITER_CHECK(K % 2 == 0,
        "K=", K, " must be even (a16w16 family rejects odd K due to a "
        "latent K-tail accumulation bug; pass an even K)");
    AITER_CHECK(M >= 1 && N >= 1, "M and N must be >= 1");
"""
    else:
        shape_preamble = """
    AITER_CHECK(XQ.dim() == 3 && WQ.dim() == 3 && Y.dim() == 3,
        "opus_gemm_a8w8_launch: XQ/WQ/Y must be 3D");
    AITER_CHECK(XQ.dtype() == AITER_DTYPE_fp8 && WQ.dtype() == AITER_DTYPE_fp8,
        "opus_gemm_a8w8_launch: expected fp8 XQ/WQ");
    AITER_CHECK(Y.dtype() == AITER_DTYPE_fp32,
        "opus_gemm_a8w8_launch: expected fp32 Y");
    AITER_CHECK(XQ.is_contiguous() && WQ.is_contiguous() && Y.is_contiguous(),
        "opus_gemm_a8w8_launch: XQ/WQ must be K-contiguous and Y must be "
        "contiguous");
"""
        k_check = f"""
    AITER_CHECK(batch >= 1 && WQ.size(0) == batch && Y.size(0) == batch,
        "opus_gemm_a8w8_launch: batch dimensions must match");
    AITER_CHECK(WQ.size(2) == K && Y.size(1) == M && Y.size(2) == N,
        "opus_gemm_a8w8_launch: tensor shapes must be "
        "[B,M,K], [B,N,K], [B,M,N]");
    int loops_ = (K + {k.B_K} - 1) / {k.B_K};
    AITER_CHECK(loops_ >= 2,
        "K=", K, " too small for B_K={k.B_K}, need K >= {min_k}");
    AITER_CHECK(loops_ % 2 == 0,
        "ceil_div(K, {k.B_K})=", loops_, " must be even (prefetch constraint)");
    AITER_CHECK(K % 2 == 0,
        "opus_gemm_a8w8_launch: K must be even; got K=", K);
    AITER_CHECK(M >= 1 && N >= 1, "M and N must be >= 1");
"""

    if k.kernel_tag in A16W16_KID_DISPATCH_TAGS:
        extra_param = (
            ",\n    std::optional<aiter_tensor_t> bias," "\n    int /*split_k*/"
        )
    else:
        extra_param = ""

    has_oob_str = "true" if k.has_oob else "false"

    if is_a16w16_split_barrier:
        bias_kargs_block = (
            BIAS_HOST_VALIDATE
            + "    kargs.ptr_bias = ptr_bias_;\n"
            + "    kargs.stride_bias_batch = stride_bias_batch_;\n"
        )
    elif k.kernel_tag in A16W16_KID_DISPATCH_TAGS:
        bias_kargs_block = (
            "    AITER_CHECK(!bias.has_value(),\n"
            '        "bias not supported on this a16w16 kid");\n'
        )
    else:
        bias_kargs_block = ""

    kargs_init_extra = ""

    cachectl_extra = ""
    if is_a16w16_split_barrier and hasattr(k, "cachectl_a") and k.cachectl_a >= 0:
        cachectl_extra = f",\n    {k.cachectl_a}, {k.cachectl_b}"
    traits_alias_tail = f",\n    {has_oob_str}"
    if is_a16w16_split_barrier:
        traits_alias_tail += f",\n    {cg.num_xcd}"
        traits_aliases = f"""
template <typename D_C>
using {k.name}_TraitsNoBias = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, D_C, fp32_t>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>{traits_extra},
    false,
    D_C{traits_alias_tail}{cachectl_extra}>;
template <typename D_C>
using {k.name}_TraitsBias = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, D_C, fp32_t>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>{traits_extra},
    true,
    D_C{traits_alias_tail}{cachectl_extra}>;
"""
    else:
        traits_aliases = f"""
template <typename D_C>
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, D_C, fp32_t>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>{traits_extra}>;
"""

    if is_a16w16_split_barrier:
        launch_block = f"""
    auto stream = aiter::getCurrentHIPStream();
    if (bias.has_value()) {{{{
        {kernel_func}<{k.name}_TraitsBias<D_C>><<<grid, block, 0, stream>>>(kargs);
    }}}} else {{{{
        {kernel_func}<{k.name}_TraitsNoBias<D_C>><<<grid, block, 0, stream>>>(kargs);
    }}}}"""
    else:
        launch_block = f"""
    auto stream = aiter::getCurrentHIPStream();
    {kernel_func}<{k.name}_Traits<D_C>><<<grid, block, 0, stream>>>(kargs);"""

    preamble = instance_impl_preamble()
    host_tu_split = instance_impl_host_tu_split(
        traits_header,
        pipeline_header,
        fwd_decl_kargs_tpl,
        kernel_func,
        fwd_decl_kargs_fnarg,
    )
    INSTANCE_IMPL = f"""{preamble}
{host_tu_split}
{traits_aliases}
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
template <typename D_C>
void
{k.name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y{extra_param})
{{{{
{shape_preamble}
    int batch = XQ.size(0);
    int M = XQ.size(1);
    int N = WQ.size(1);
    int K = XQ.size(2);
{k_check}
    {kargs_name} kargs{{}};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.m = M;
    kargs.n = N;
    kargs.k = K;
    kargs.batch = batch;
    kargs.stride_a = XQ.stride(1);
    kargs.stride_b = WQ.stride(1);
    kargs.stride_c = N;
    kargs.stride_a_batch = XQ.stride(0);
    kargs.stride_b_batch = WQ.stride(0);
    kargs.stride_c_batch = M * N;
{kargs_init_extra}{bias_kargs_block}
    int num_tiles_m = (M + {k.B_M} - 1) / {k.B_M};
    int num_tiles_n = (N + {k.B_N} - 1) / {k.B_N};
    dim3 grid(num_tiles_m * num_tiles_n, 1, batch);
    dim3 block({k.BLOCK_SIZE});
{launch_block}

}}}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)

    if k.kernel_tag in A16W16_KID_DISPATCH_TAGS:
        inst_extra_param = ",\n    std::optional<aiter_tensor_t>,\n    int"
    else:
        inst_extra_param = ""

    if is_a16w16_split_barrier:

        def _device_decl(dtype):
            return (
                f"template __global__ void {kernel_func}<\n"
                f"    {k.name}_TraitsNoBias<{dtype}>>({kargs_name});\n"
                f"template __global__ void {kernel_func}<\n"
                f"    {k.name}_TraitsBias<{dtype}>>({kargs_name});\n"
            )

    else:

        def _device_decl(dtype):
            return (
                f"template __global__ void {kernel_func}<\n"
                f"    {k.name}_Traits<{dtype}>{kargs_explicit_param}>({kargs_name});\n"
            )

    for CDtype in k.output_dtypes:
        host_decl = (
            f"template void\n"
            f"{k.name}<{CDtype}>(\n"
            f"    aiter_tensor_t &XQ,\n"
            f"    aiter_tensor_t &WQ,\n"
            f"    aiter_tensor_t &Y{inst_extra_param});\n"
        )
        cg._host_instantiations.append(
            {"kid_name": k.name, "dtype": CDtype, "host_decl": host_decl}
        )
        cg._device_instantiations.append(
            {"kid_name": k.name, "dtype": CDtype, "device_decl": _device_decl(CDtype)}
        )


def gen_mono_tile_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    **_unused,
):
    """gfx950 a16w16_mono_tile launcher emit."""
    traits_aliases = f"""
template <typename D_C>
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, D_C, fp32_t>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>>;
"""
    min_k = 2 * k.B_K
    k_check = f"""
    // A partial last K tile is allowed: the pipeline zeroes the K tail of the
    // A and B register fragments (opus_gemm_k_tail_mask_gfx950.cuh).
    int loops_ = (K + {k.B_K} - 1) / {k.B_K};
    AITER_CHECK(loops_ >= 2,
        "K=", K, " too small for B_K={k.B_K}, need K >= {min_k}");
    // The pipeline runs two MMAs per main-loop iteration plus two epilogue
    // MMAs, so an odd tile count would re-read tile loops-2 and consume a stale
    // buffer (this also held for odd aligned K before the K-tail mask).
    AITER_CHECK(loops_ % 2 == 0,
        "ceil_div(K, {k.B_K})=", loops_, " must be even (prefetch constraint)");
    AITER_CHECK(K % 2 == 0,
        "K=", K, " must be even (a16w16 family rejects odd K)");
    AITER_CHECK(M >= 1 && N >= 1, "M and N must be >= 1");
    AITER_CHECK(batch >= 1, "batch must be >= 1");
    AITER_CHECK(N % {k.B_N} == 0,
        "mono-tile requires N divisible by B_N={k.B_N}; got N=", N);
"""
    INSTANCE_IMPL = f"""// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include "aiter_tensor.h"
#include "aiter_stream.h"
#include <optional>
#endif
// See _gen_noscale_instance for the rationale of the host/device pass split.
#ifdef OPUS_FUSED_HOST_TU
#include "{traits_header}"
template<typename Traits>
__global__ void {kernel_func}({kargs_name} kargs);
#else
#include "{pipeline_header}"
#endif
{traits_aliases}
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
template <typename D_C>
void
{k.name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    std::optional<aiter_tensor_t> bias,
    int /*splitK*/)
{{{{
    int batch = XQ.size(0);
    int M = XQ.size(1);
    int N = WQ.size(1);
    int K = XQ.size(2);
{k_check}
    AITER_CHECK(!bias.has_value(),
        "bias is not supported on a16w16_mono_tile kid; use a16w16 "
        "split-barrier (kid 4..9) or a16w16_flatmm_splitk (kid 200..299)");

    {kargs_name} kargs{{{{}}}};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.m = M;
    kargs.n = N;
    kargs.k = K;
    kargs.batch = batch;
    kargs.stride_a = XQ.stride(1);
    kargs.stride_b = WQ.stride(1);
    kargs.stride_c = N;
    kargs.stride_a_batch = XQ.stride(0);
    kargs.stride_b_batch = WQ.stride(0);
    kargs.stride_c_batch = M * N;

    int num_tiles_m = (M + {k.B_M} - 1) / {k.B_M};
    int num_tiles_n = (N + {k.B_N} - 1) / {k.B_N};
    dim3 grid(num_tiles_m * num_tiles_n, 1, batch);
    dim3 block({k.BLOCK_SIZE});

    auto stream = aiter::getCurrentHIPStream();
    {kernel_func}<{k.name}_Traits<D_C>><<<grid, block, 0, stream>>>(kargs);

}}}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)

    for CDtype in k.output_dtypes:
        host_decl = (
            f"template void\n"
            f"{k.name}<{CDtype}>(\n"
            f"    aiter_tensor_t &XQ,\n"
            f"    aiter_tensor_t &WQ,\n"
            f"    aiter_tensor_t &Y,\n"
            f"    std::optional<aiter_tensor_t>,\n"
            f"    int);\n"
        )
        device_decl = (
            f"template __global__ void {kernel_func}<\n"
            f"    {k.name}_Traits<{CDtype}>>({kargs_name});\n"
        )
        cg._host_instantiations.append(
            {"kid_name": k.name, "dtype": CDtype, "host_decl": host_decl}
        )
        cg._device_instantiations.append(
            {"kid_name": k.name, "dtype": CDtype, "device_decl": device_decl}
        )


def gen_flatmm_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    A16W16_LAUNCH_HOST_EXTRA,
    **_unused,
):
    """gfx950 a16w16_flatmm launcher emit."""
    _kargs_explicit_param, fwd_decl_kargs_tpl, fwd_decl_kargs_fnarg = (
        kargs_template_vars(k.kernel_tag, kargs_name)
    )
    has_bias_str = "false"

    k_check = f"""
    int loops_ = (K + {k.B_K} - 1) / {k.B_K};
    AITER_CHECK(loops_ >= Traits::prefetch_k_iter,
        "K=", K, " too small for flatmm B_K={k.B_K}, need K >= pfk*B_K = ",
        Traits::prefetch_k_iter * {k.B_K}, " (pfk=", Traits::prefetch_k_iter, ")");
    AITER_CHECK(M >= 1 && N >= 1 && K >= 1, "M, N, K must be >= 1");
    AITER_CHECK(batch >= 1, "batch must be >= 1");
    AITER_CHECK(K % 2 == 0,
        "K=", K, " must be even (a16w16 family rejects odd K due to a "
        "latent K-tail accumulation bug; pass an even K)");
"""

    traits_aliases = f"""
template <typename D_C>
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, D_C, fp32_t, D_C>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>,
    opus::seq<{k.W_M}, {k.W_N}, {k.W_K}>,
    {k.WG_PER_CU},
    {has_bias_str}>;
"""

    preamble = instance_impl_preamble()
    host_tu_split = instance_impl_host_tu_split(
        traits_header,
        pipeline_header,
        fwd_decl_kargs_tpl,
        kernel_func,
        fwd_decl_kargs_fnarg,
    )
    INSTANCE_IMPL = f"""{preamble}
{host_tu_split}
{traits_aliases}
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
template <typename D_C>
void
{k.name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    std::optional<aiter_tensor_t> bias,
    int /*splitK*/)
{{{{
    int batch = XQ.size(0);
    int M = XQ.size(1);
    int N = WQ.size(1);
    int K = XQ.size(2);

    AITER_CHECK(!bias.has_value(),
        "bias is not yet supported on a16w16_flatmm kid; use a16w16 "
        "split-barrier (kid 4..9) or a16w16_flatmm_splitk (kid 200..299)");

    using Traits = {k.name}_Traits<D_C>;
{k_check}
    {kargs_name} kargs{{{{}}}};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.ptr_bias = nullptr;
    kargs.m = M;
    kargs.n = N;
    kargs.k = K;
    kargs.batch = batch;
    kargs.stride_a = XQ.stride(1);
    kargs.stride_b = WQ.stride(1);
    kargs.stride_c = N;
    kargs.stride_a_batch = XQ.stride(0);
    kargs.stride_b_batch = WQ.stride(0);
    kargs.stride_c_batch = M * N;

    int num_tiles_m = (M + {k.B_M} - 1) / {k.B_M};
    int num_tiles_n = (N + {k.B_N} - 1) / {k.B_N};
    dim3 grid(num_tiles_m * num_tiles_n, 1, batch);
    dim3 block({k.BLOCK_SIZE});

    auto stream = aiter::getCurrentHIPStream();
    {kernel_func}<{k.name}_Traits<D_C>><<<grid, block, 0, stream>>>(kargs);

}}}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    record_one_instantiation(cg, k, kernel_func, kargs_name, A16W16_LAUNCH_HOST_EXTRA)


def gen_flatmm_splitk_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    A16W16_WORKSPACE_LAUNCH_HOST_EXTRA,
    BIAS_HOST_VALIDATE,
    **_unused,
):
    """Emit a gfx950 split-K launcher using a caller-owned typed workspace."""
    workspace_dtype, _workspace_ptr_type, workspace_aiter_dtype = splitk_workspace_type(
        k
    )
    if workspace_dtype != "fp32_t":
        raise ValueError(
            f"gfx950 kid {k.name} declares {workspace_dtype} workspace, but "
            "the current gfx950 main/reduce kernels support fp32_t only"
        )
    _kargs_explicit_param, fwd_decl_kargs_tpl, fwd_decl_kargs_fnarg = (
        kargs_template_vars(k.kernel_tag, kargs_name)
    )
    has_oob_str = "true" if k.has_oob else "false"
    traits_aliases = f"""
template <typename D_C>
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, {workspace_dtype}, fp32_t, {da}>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>,
    opus::seq<{k.W_M}, {k.W_N}, {k.W_K}>,
    {k.WG_PER_CU},
    false,
    {has_oob_str}>;
"""

    preamble = instance_impl_preamble('\n#include "opus_gemm_common.cuh"')
    host_tu_split = instance_impl_host_tu_split(
        traits_header,
        pipeline_header,
        fwd_decl_kargs_tpl,
        kernel_func,
        fwd_decl_kargs_fnarg,
    )
    INSTANCE_IMPL = f"""{preamble}
{host_tu_split}
{traits_aliases}
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
template <typename D_C>
void
{k.name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &workspace,
    std::optional<aiter_tensor_t> bias,
    int splitK)
{{{{
    static_assert(std::is_same<D_C, fp32_t>::value,
        "split_k launcher uses the fp32 launch specialization");

    int batch = XQ.size(0);
    int M = XQ.size(1);
    int N = WQ.size(1);
    int K = XQ.size(2);

    AITER_CHECK(Y.dtype() == AITER_DTYPE_bf16
                || Y.dtype() == AITER_DTYPE_fp32,
        "flatmm_splitk requires Y dtype bf16 or fp32 "
        "(reduce kernel casts fp32 workspace to D_OUT)");
    AITER_CHECK(M >= 1 && N >= 1 && K >= 1 && batch >= 1,
        "M, N, K, batch must be >= 1");
    AITER_CHECK(K % 2 == 0,
        "K=", K, " must be even (a16w16 family rejects odd K due to a "
        "latent K-tail accumulation bug; pass an even K)");
{BIAS_HOST_VALIDATE}
    using Traits = {k.name}_Traits<D_C>;

    int split_k = (splitK <= 1) ? 1 : splitK;

    int total_iters = (K + {k.B_K} - 1) / {k.B_K};
    constexpr int pfk = Traits::prefetch_k_iter;
    while (split_k > 1) {{{{
        int iters_full = (total_iters + split_k - 1) / split_k;
        int last_loops = total_iters - (split_k - 1) * iters_full;
        if (iters_full >= pfk && last_loops >= pfk) break;
        split_k--;
    }}}}
    AITER_CHECK(total_iters >= pfk,
        "K=", K, " too small for flatmm_splitk B_K={k.B_K}: "
        "need total_iters >= pfk*B_K = ", pfk * {k.B_K},
        " (pfk=", pfk, ")");

    int num_tiles_m = 1 + (M - 1) / {k.B_M};
    int num_tiles_n = 1 + (N - 1) / {k.B_N};
    const size_t padded_M_size = opus_checked_extent_product(
        {{static_cast<size_t>(num_tiles_m), static_cast<size_t>({k.B_M})}},
        "{k.name}");
    const size_t padded_N_size = opus_checked_extent_product(
        {{static_cast<size_t>(num_tiles_n), static_cast<size_t>({k.B_N})}},
        "{k.name}");
    const size_t workspace_slice_numel = opus_checked_extent_product(
        {{padded_M_size, padded_N_size}}, "{k.name}");
    AITER_CHECK(padded_M_size <= static_cast<size_t>(std::numeric_limits<int>::max())
                    && padded_N_size <= static_cast<size_t>(std::numeric_limits<int>::max())
                    && workspace_slice_numel <= static_cast<size_t>(std::numeric_limits<int>::max()),
        "{k.name}: padded workspace extents exceed 32-bit kernel stride limits");
    int padded_M = static_cast<int>(padded_M_size);
    int padded_N = static_cast<int>(padded_N_size);

    const size_t required_numel = opus_checked_extent_product(
        {{static_cast<size_t>(split_k), static_cast<size_t>(batch),
          workspace_slice_numel}},
        "{k.name}");
    void* workspace_ptr_ = opus_validate_workspace(
        workspace, XQ, {workspace_aiter_dtype}, required_numel, 16, "{k.name}");
    auto stream = aiter::getCurrentHIPStream();

    {kargs_name} kargs{{{{}}}};
    kargs.ptr_a         = XQ.data_ptr();
    kargs.ptr_b         = WQ.data_ptr();
    kargs.ptr_ws        = workspace_ptr_;
    kargs.ptr_c         = Y.data_ptr();
    kargs.ptr_bias      = ptr_bias_;
    kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;
    kargs.split_k = split_k;
    kargs.stride_a        = XQ.stride(1);
    kargs.stride_b        = WQ.stride(1);
    kargs.stride_ws       = padded_N;
    kargs.stride_c        = N;
    kargs.stride_a_batch  = XQ.stride(0);
    kargs.stride_b_batch  = WQ.stride(0);
    kargs.stride_ws_batch = static_cast<int>(workspace_slice_numel);
    kargs.stride_c_batch  = M * N;
    kargs.stride_bias_batch = stride_bias_batch_;

    dim3 grid_main(num_tiles_m * num_tiles_n * split_k, 1, batch);
    dim3 block_main({k.BLOCK_SIZE});

    constexpr int REDUCE_VEC = 16;
    constexpr int REDUCE_BS  = 64;
    dim3 grid_reduce((N + REDUCE_VEC * REDUCE_BS - 1) / (REDUCE_VEC * REDUCE_BS),
                      batch * M, 1);
    dim3 block_reduce(REDUCE_BS);

    {kernel_func}<{k.name}_Traits<D_C>><<<grid_main, block_main, 0, stream>>>(kargs);
    if (Y.dtype() == AITER_DTYPE_bf16) {{{{
        if (bias.has_value()) {{{{
            splitk_reduce_kernel<REDUCE_VEC, REDUCE_BS, __bf16, true, __bf16, {has_oob_str}>
                <<<grid_reduce, block_reduce, 0, stream>>>(
                    workspace_ptr_,
                    reinterpret_cast<__bf16*>(Y.data_ptr()),
                    split_k, M, N, batch, padded_M, padded_N,
                    reinterpret_cast<const __bf16*>(ptr_bias_),
                    stride_bias_batch_);
        }}}} else {{{{
            splitk_reduce_kernel<REDUCE_VEC, REDUCE_BS, __bf16, false, __bf16, {has_oob_str}>
                <<<grid_reduce, block_reduce, 0, stream>>>(
                    workspace_ptr_,
                    reinterpret_cast<__bf16*>(Y.data_ptr()),
                    split_k, M, N, batch, padded_M, padded_N,
                    nullptr, 0);
        }}}}
    }}}} else {{{{
        if (bias.has_value()) {{{{
            splitk_reduce_kernel<REDUCE_VEC, REDUCE_BS, float, true, float, {has_oob_str}>
                <<<grid_reduce, block_reduce, 0, stream>>>(
                    workspace_ptr_,
                    reinterpret_cast<float*>(Y.data_ptr()),
                    split_k, M, N, batch, padded_M, padded_N,
                    reinterpret_cast<const float*>(ptr_bias_),
                    stride_bias_batch_);
        }}}} else {{{{
            splitk_reduce_kernel<REDUCE_VEC, REDUCE_BS, float, false, float, {has_oob_str}>
                <<<grid_reduce, block_reduce, 0, stream>>>(
                    workspace_ptr_,
                    reinterpret_cast<float*>(Y.data_ptr()),
                    split_k, M, N, batch, padded_M, padded_N,
                    nullptr, 0);
        }}}}
    }}}}

}}}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    record_one_instantiation(
        cg,
        k,
        kernel_func,
        kargs_name,
        A16W16_WORKSPACE_LAUNCH_HOST_EXTRA,
    )


def _assert_m_align(k, tile_mult):
    """Tie the declared m_align to the M guard the launcher body actually emits.

    `tile_mult` is the B_M multiple the body below hardcodes in its AITER_CHECK,
    or 0 when it emits no M check because the kernel masks the partial tile.
    OpusGemmInstance.m_align is what the tuner's candidate filter and the
    runtime's padded-M lookup read, so a guard edit that forgets to update
    _BMM_M_ALIGN_TILES must fail the build rather than silently teach the two
    consumers a wrong alignment.
    """
    expect = k.B_M * tile_mult if tile_mult else 1
    assert k.m_align == expect, (
        f"{k.name}: launcher guards M % {expect} == 0 but m_align says "
        f"{k.m_align}; fix _BMM_M_ALIGN_TILES in opus_gemm_common.py"
    )


# Body of the a8w8_mxscale BMM flatmm split-K launcher (mmajor layout), a
# faithful port of opus_bmm_a8w8_mxscale_flatmm_splitk_impl() in
# opus_bmm.cu. Written with @@TOKEN@@ placeholders + .replace() (NOT an
# f-string) so the C++ body keeps plain single braces and stays trivially
# reviewable against the hand-written original.
#
# Templated on D_C only to satisfy the codegen host-decl machinery
# (one <fp32_t> instantiation); the body ignores D_C and branches on Y.dtype()
# at runtime with native __bf16/float, exactly like the original. The fused
# reduce path (splitK==2 counter variant) is intentionally NOT ported -- the
# fused-reduce kid stays monolithic in opus_bmm.cu.
_BMM_MXSCALE_SPLITK_LAUNCHER_BODY = r"""
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#ifndef OPUS_BMM_XCD_COUNTERS_DEFINED
#define OPUS_BMM_XCD_COUNTERS_DEFINED
#include <cstdlib>
#include <map>
#include <mutex>
// Arrival counters for the same-XCD fused split-K, one int32 per (batch, tile).
// Like FlyDSL, cache one buffer per (device, stream). Initialization and all
// eager uses are ordered on that stream; another stream gets its own buffer.
// The last split re-arms each counter, so subsequent launches need no memset.
// Keep outgrown buffers alive: in-flight kernels or captured graphs may still
// reference them. If this stream needs allocation during capture, return nullptr
// for the workspace + reducer path. Warm up on the capture stream to use fusion.
// Graphs sharing a buffer must replay in order, even on different replay streams.
inline int* opus_bmm_xcd_counters(size_t n, hipStream_t stream)
{
  static const bool off = std::getenv("OPUS_BMM_NO_XCD_FUSE") != nullptr;
  if (off) return nullptr;
  struct Buf { int* p = nullptr; size_t capacity = 0; };
  static std::mutex mu;
  static std::map<int, std::map<hipStream_t, Buf>> bufs;
  int dev = 0;
  HIP_CALL(hipGetDevice(&dev));
  std::lock_guard<std::mutex> lock(mu);
  Buf& b = bufs[dev][stream];
  if (b.capacity < n) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    HIP_CALL(hipStreamIsCapturing(stream, &capture));
    if (capture != hipStreamCaptureStatusNone) return nullptr;
    const size_t capacity = n > (size_t(1) << 14) ? n : (size_t(1) << 14);
    int* p = nullptr;
    HIP_CALL(hipMalloc(&p, capacity * sizeof(int)));
    HIP_CALL(hipMemsetAsync(p, 0, capacity * sizeof(int), stream));
    b.p = p;
    b.capacity = capacity;
  }
  return b.p;
}
#endif
// mmajor: O/Y are [M, batch, *] (dim0=M, dim1=batch); wo_a stays batch-major
// [batch, N, K]. Caller (opus_bmm.cu switch) does dtype/arch/common checks.
template <typename D_C>
void
@@NAME@@(
    aiter_tensor_t &O,
    aiter_tensor_t &wo_a,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int splitK)
{
  using Traits = @@NAME@@_Traits;
  constexpr bool DIRECT_ONLY = @@DIRECT@@;
  constexpr bool PREFETCH_SCALE = @@PREFETCH@@;
  constexpr bool PRELOAD_SF_LDS = @@PRELOAD@@;
  // Whether a scale panel is really staged in LDS, which is what carries the K
  // bound below. The shuffle_scale layout reads both panels from global and compiles the
  // panel (and its bound) out, so a shuffle_scale kid runs any K even with PRELOAD_SF_LDS
  // set -- mirrors SF_LDS_A || SF_LDS_B in the wave8 pipeline.
  constexpr bool SF_PANEL_IN_LDS = @@PANEL@@;
  // The workspace (splitK>1) specialization carries its own preload flag: it
  // normally inherits the kid, but may differ as a per-instance workaround.
  constexpr bool SPLITK_PRELOAD_SF_LDS = @@SPLITK_PRELOAD@@;

  AITER_CHECK(splitK >= 1, "splitK must be >= 1");
  if constexpr (DIRECT_ONLY) {
    AITER_CHECK(splitK == 1, "@@NAME@@ consumer-self-load kernel requires splitK == 1");
  }

  const int M = O.size(0);
  const int batch = O.size(1);
  const int N = wo_a.size(1);
  const int K = O.size(2);
  // No M alignment at any tile size: A and SFA are bounded to the tile's valid row
  // count, the split_k==1 store bounds C the same way, split_k>1 partials go to a
  // workspace sized for padded_M, and both reducers touch only rows < M.
  AITER_CHECK(N % Traits::B_N == 0,
              "@@NAME@@ requires N % ", Traits::B_N, " == 0, got ", N);
  AITER_CHECK(K % Traits::B_K == 0,
              "@@NAME@@ requires K % ", Traits::B_K, " == 0, got ", K);

  const int split_k = splitK;
  const bool no_split_k = (split_k == 1);
  const int total_iters = K / Traits::B_K;
  const int iters_full = (total_iters + split_k - 1) / split_k;
  const int last_loops = total_iters - (split_k - 1) * iters_full;
  AITER_CHECK(last_loops >= Traits::prefetch_k_iter,
              "@@NAME@@ requires every split to have at least ",
              Traits::prefetch_k_iter, " K-tiles; K=", K,
              " gives total_iters=", total_iters, ", splitK=", split_k,
              ", last split loops=", last_loops);
  if constexpr (SF_PANEL_IN_LDS) {
    // Mirrors the kernel's own bail-out on the LDS scale panel: past this bound
    // it returns without writing Y, which a caller cannot tell apart from a
    // GEMM that produced zeros. iters_full is the largest per-split loop count,
    // so it is the one that has to fit.
    //
    // The shuffled panel has its own, smaller bound: its B half is twice the
    // plain panel's because shuffle_scale_b duplicates each byte. Checking the
    // plain bound for a shuffled kid would leave a window where the launcher
    // passes and the kernel returns zeros.
    constexpr int SF_K_TILES_MAX = @@PANELMAX@@;
    AITER_CHECK(iters_full <= SF_K_TILES_MAX,
                "@@NAME@@ preloads the scale panel into LDS and so takes at "
                "most ", SF_K_TILES_MAX,
                " K-tiles per split; K=", K, " with splitK=", split_k,
                " gives ", iters_full);
  }

  const int num_tiles_m = (M + Traits::B_M - 1) / Traits::B_M;
  const int num_tiles_n = (N + Traits::B_N - 1) / Traits::B_N;
  const int padded_M = num_tiles_m * Traits::B_M;
  const int padded_N = num_tiles_n * Traits::B_N;
  const size_t required_numel = (size_t)split_k * (size_t)batch
                              * (size_t)padded_M * (size_t)padded_N;

  auto stream = aiter::getCurrentHIPStream();

  opus_gemm_scale_splitk_kargs_gfx950 kargs{};
  kargs.ptr_a = O.data_ptr();
  kargs.ptr_b = wo_a.data_ptr();
  kargs.ptr_ws = nullptr;
  kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;
  kargs.split_k = split_k;
  kargs.stride_a = (int)O.stride(0);
  kargs.stride_b = (int)wo_a.stride(1);
  kargs.stride_ws = padded_N;
  kargs.stride_a_batch = (int)O.stride(1);
  kargs.stride_b_batch = (int)wo_a.stride(0);
  kargs.stride_ws_batch = padded_M * padded_N;
  kargs.ptr_sfa = x_scale.data_ptr();
  kargs.ptr_sfb = w_scale.data_ptr();
  kargs.stride_sfa = (int)x_scale.stride(0);
  kargs.stride_sfa_batch = (int)x_scale.stride(1);
  kargs.stride_sfb = (int)w_scale.stride(1);
  kargs.stride_sfb_batch = (int)w_scale.stride(0);

  dim3 grid_main(num_tiles_m * num_tiles_n * split_k, 1, batch);
  dim3 block_main(Traits::BLOCK_SIZE);
  if (no_split_k) {
    AITER_CHECK(!workspace.has_value(),
                "@@NAME@@ splitK == 1 does not use workspace");
    kargs.ptr_c = Y.data_ptr();
    kargs.stride_c = (int)Y.stride(0);
    kargs.stride_c_batch = (int)Y.stride(1);
    if (Y.dtype() == AITER_DTYPE_bf16) {
      @@KERNEL@@<Traits, __bf16, DIRECT_ONLY, PREFETCH_SCALE, PRELOAD_SF_LDS@@SFMPACK@@>
          <<<grid_main, block_main, 0, stream>>>(kargs);
    } else {
      @@KERNEL@@<Traits, float, DIRECT_ONLY, PREFETCH_SCALE, PRELOAD_SF_LDS@@SFMPACK@@>
          <<<grid_main, block_main, 0, stream>>>(kargs);
    }
    return;
  }

  if constexpr (!DIRECT_ONLY) {
    AITER_CHECK(workspace.has_value(),
                "@@NAME@@ splitK > 1 requires workspace");
    void* workspace_ptr = opus_validate_workspace(
        workspace.value(), O, AITER_DTYPE_fp32, required_numel, 16, "@@NAME@@");
    kargs.ptr_ws = workspace_ptr;

    // Same-XCD fused split-K: the splits reduce among themselves in the main
    // kernel (see xcd_fused in the pipeline), so there is no reduce launch and
    // no second pass over the workspace. Launched on the direct-output
    // specialization, whose D_OUT the last split writes.
    const size_t n_counters = (size_t)num_tiles_m * num_tiles_n * batch;
    int* xcd_counters = @@XCD_FUSE@@ ? opus_bmm_xcd_counters(n_counters, stream) : nullptr;
    if (xcd_counters) {
      kargs.ptr_xcd_counters = xcd_counters;
      kargs.ptr_c = Y.data_ptr();
      kargs.stride_c = (int)Y.stride(0);
      kargs.stride_c_batch = (int)Y.stride(1);
      const int tiles_per_batch = num_tiles_m * num_tiles_n;
      // Either form keeps a tile's splits on one XCD. @@XCD_SPLIT_IN_X@@ puts
      // them in x, next to each other in dispatch order, the kernel recovering
      // (tile, split) with divides by its compile-time split count; otherwise
      // split is y, a whole grid row apart.
      dim3 grid_xcd = @@XCD_SPLIT_IN_X@@
          ? dim3((unsigned)((tiles_per_batch + 7) / 8 * 8 * split_k), 1u, (unsigned)batch)
          : dim3((unsigned)((tiles_per_batch + 7) / 8 * 8), (unsigned)split_k,
                 (unsigned)batch);
      if (Y.dtype() == AITER_DTYPE_bf16) {
        @@KERNEL@@<Traits, __bf16, DIRECT_ONLY, PREFETCH_SCALE, PRELOAD_SF_LDS@@SFMPACK@@>
            <<<grid_xcd, block_main, 0, stream>>>(kargs);
      } else {
        @@KERNEL@@<Traits, float, DIRECT_ONLY, PREFETCH_SCALE, PRELOAD_SF_LDS@@SFMPACK@@>
            <<<grid_xcd, block_main, 0, stream>>>(kargs);
      }
      return;
    }

    // Pass all 4 template args explicitly (D_OUT=void: the split-K main kernel
    // writes an fp32 workspace, so its output dtype is irrelevant; the reduce
    // kernel casts to the runtime Y dtype). The fused host TU only sees a
    // no-default forward decl of @@KERNEL@@, so relying on the template's
    // default args here would fail overload resolution ("no matching function").
    // The workspace specialization may use a lower-register-pressure scale
    // path than this kid's tuned splitK=1 direct-output specialization, so it
    // takes SPLITK_PRELOAD_SF_LDS rather than PRELOAD_SF_LDS. The trailing
    // @@SFMPACK@@ args are unchanged: they describe the layout, not the split.
    @@KERNEL@@<Traits, void, DIRECT_ONLY, PREFETCH_SCALE, SPLITK_PRELOAD_SF_LDS@@SFMPACK@@>
        <<<grid_main, block_main, 0, stream>>>(kargs);

    constexpr int REDUCE_VEC = 8;
    constexpr int REDUCE_BS = 128;
    dim3 grid_reduce((N + REDUCE_VEC * REDUCE_BS - 1) / (REDUCE_VEC * REDUCE_BS),
                     batch * M, 1);
    dim3 block_reduce(REDUCE_BS);
    const int y_stride_c = (int)Y.stride(0);
    const int y_stride_c_batch = (int)Y.stride(1);
    if (Y.dtype() == AITER_DTYPE_bf16) {
      opus_bmm_splitk_reduce_kernel<__bf16, REDUCE_VEC, REDUCE_BS>
          <<<grid_reduce, block_reduce, 0, stream>>>(
              workspace_ptr, reinterpret_cast<__bf16*>(Y.data_ptr()),
              split_k, M, N, batch, padded_M, padded_N,
              y_stride_c, y_stride_c_batch);
    } else {
      opus_bmm_splitk_reduce_kernel<float, REDUCE_VEC, REDUCE_BS>
          <<<grid_reduce, block_reduce, 0, stream>>>(
              workspace_ptr, reinterpret_cast<float*>(Y.data_ptr()),
              split_k, M, N, batch, padded_M, padded_N,
              y_stride_c, y_stride_c_batch);
    }
  }
}
#endif // launcher only on regular host pass
"""


def gen_bmm_mxscale_flatmm_splitk_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    **_unused,
):
    """gfx950 a8w8_mxscale BMM flatmm split-K launcher emit.

    Differs from the GEMM emitters:
      * traits alias is NOT templated on D_C (fp32 workspace is fixed); the
        launcher is templated on D_C only for the host-decl machinery.
      * launcher signature is (O, wo_a, Y, x_scale, w_scale, int splitK) with
        the mmajor layout, matching opus_bmm.cu's _impl.
      * custom device-instantiation matrix over the kernel's (D_OUT, DIRECT_ONLY,
        PREFETCH_SCALE) template params (the standard record_one_instantiation
        assumes a single-template-arg <Traits<dtype>> kernel).
      * the split-K reduce kernel (opus_bmm_splitk_reduce_kernel) is declared in
        the a8w8_scale traits header and instantiated once in opus_bmm.cu, so it
        is NOT re-instantiated here.
    """
    _, fwd_decl_kargs_tpl, fwd_decl_kargs_fnarg = kargs_template_vars(
        k.kernel_tag, kargs_name
    )

    # Non-templated traits alias: fp32 split-K workspace is fixed; the workspace
    # tuple slot 4 (scale) is `unsigned char` for the e8m0 mxscale path.
    ring_arg = f", {k.wave1_ring}" if k.wave1_ring else ""
    traits_aliases = f"""
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, fp32_t, fp32_t, unsigned char>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>,
    opus::seq<{k.GROUP_M}, {k.GROUP_N}, {k.GROUP_K}>,
    {k.WG_PER_CU},
    {cg.num_xcd}{ring_arg}>;
"""

    preamble = instance_impl_preamble('\n#include "opus_gemm_common.cuh"')
    host_tu_split = instance_impl_host_tu_split(
        traits_header,
        pipeline_header,
        fwd_decl_kargs_tpl,
        kernel_func,
        fwd_decl_kargs_fnarg,
    )

    # Forward-declare the split-K reduce kernel. On the fused host TU pass
    # host_tu_split only pulls in the (light) traits header -- not the pipeline
    # header that defines this kernel -- so the launcher body's <<<...>>> call
    # needs a visible declaration. On the non-fused device pass the pipeline
    # header (via splitk_reduce_gfx950.cuh) provides a compatible definition, so
    # this is just a harmless redeclaration there.
    reduce_fwd_decl = """
template <typename D_OUT, int VEC, int BLOCK>
__global__ void opus_bmm_splitk_reduce_kernel(
    const void* __restrict__ workspace,
    D_OUT* __restrict__ out,
    int split_k, int M, int N, int batch,
    int padded_M, int padded_N,
    int stride_c, int stride_c_batch);
"""

    workspace_preload_sf = (
        k.preload_sf if k.workspace_preload_sf is None else k.workspace_preload_sf
    )
    # @@SFMPACK@@ is an extra trailing template arg rather than its own constexpr
    # bool so that pipelines that never heard of SFA_MPACK_GLOBAL emit
    # byte-identical text. The wave8 kernel declares it, and its kids all spell
    # it out: the fused host TU sees one forward decl per kid, so the parameter
    # cannot carry a default there to fall back on.
    # XCD_WGM rides along the same way, for the same reason.
    sfmpack = ""
    if kernel_func == "gemm_a8w8_mxscale_bpreshuffle_wave8_kernel":
        sfmpack = (
            (", true" if k.mpack_sfa else ", false")
            + f", {k.xcd_wgm}"
            + (", true" if k.shuffle_scale else ", false")
            + (", true" if k.sf_shuf_in_lds else ", false")
        )
    elif kernel_func == "gemm_a8w8_mxscale_flatmm_splitk_kernel":
        # SHUFFLE_SCALE, then SF_SHUF_IN_LDS -- spelled on every kid of this kernel,
        # not only the shuffled ones, because the forward decl carries no default
        # and the parameter cannot be reached positionally otherwise. This string
        # and the device instantiation's `mpack` must reach equally far.
        sfmpack = (", true" if k.shuffle_scale else ", false") + (
            ", true" if k.sf_shuf_in_lds else ", false"
        )

    launcher = (
        _BMM_MXSCALE_SPLITK_LAUNCHER_BODY.replace("@@NAME@@", k.name)
        .replace("@@KERNEL@@", kernel_func)
        .replace(
            "@@XCD_FUSE@@",
            (
                "Traits::XCD_FUSE"
                if kernel_func
                in (
                    "gemm_a8w8_mxscale_flatmm_splitk_kernel",
                    "gemm_a8w8_mxscale_bpreshuffle_wave1_kernel",
                    "gemm_a8w8_mxscale_bpreshuffle_wave8_kernel",
                )
                else "false"
            ),
        )
        .replace(
            "@@XCD_SPLIT_IN_X@@",
            (
                "true"
                if kernel_func == "gemm_a8w8_mxscale_bpreshuffle_wave1_kernel"
                else "false"
            ),
        )
        .replace("@@DIRECT@@", "true" if k.direct_only else "false")
        .replace("@@PREFETCH@@", "true" if k.prefetch_scale else "false")
        .replace("@@PRELOAD@@", "true" if k.preload_sf else "false")
        # A shuffled kid reads both panels from global and compiles the LDS panel
        # and its K bound out -- unless sf_shuf_in_lds puts it back, which is why
        # that term stands on its own rather than under preload_sf (a flatmm
        # panel kid necessarily has preload_sf False, the two panels being
        # alternative fills of the same LDS). Drop it and the kid skips the bound
        # and returns a fast buffer of zeros.
        .replace(
            "@@PANEL@@",
            (
                "true"
                if ((k.preload_sf and not k.shuffle_scale) or k.sf_shuf_in_lds)
                else "false"
            ),
        )
        .replace(
            "@@PANELMAX@@",
            (
                "Traits::SF_SHUF_K_TILES_MAX"
                if k.sf_shuf_in_lds
                else (
                    "Traits::SF_PRELOAD_K_MAX / Traits::B_K"
                    if k.preload_sf
                    # No panel: the bound is compiled out, and the wave1 traits
                    # carry no panel geometry to name.
                    else "0"
                )
            ),
        )
        .replace("@@SFMPACK@@", sfmpack)
        .replace("@@SPLITK_PRELOAD@@", "true" if workspace_preload_sf else "false")
    )

    INSTANCE_IMPL = (
        f"{preamble}\n{host_tu_split}\n{reduce_fwd_decl}\n{traits_aliases}\n{launcher}"
    )
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)

    # Host instantiation(s): launcher templated on D_C; a single <fp32_t> stub.
    # (XQ/WQ/Y positional names in _make_host_decl map to O/wo_a/Y by type.)
    host_extra = (
        ",\n    aiter_tensor_t &x_scale,"
        "\n    aiter_tensor_t &w_scale,"
        "\n    std::optional<aiter_tensor_t> workspace,"
        "\n    int splitK"
    )
    for dtype in k.output_dtypes:
        host_decl = (
            f"template void\n"
            f"{k.name}<{dtype}>(\n"
            f"    aiter_tensor_t &O,\n"
            f"    aiter_tensor_t &wo_a,\n"
            f"    aiter_tensor_t &Y{host_extra});\n"
        )
        cg._host_instantiations.append(
            {"kid_name": k.name, "dtype": dtype, "host_decl": host_decl}
        )

    # Device instantiation matrix: split-1 direct-store variants for both Y
    # dtypes, plus (non-direct kids only) the fp32-workspace variant used by the
    # split-K > 1 path (kernel default D_OUT=void).
    direct = "true" if k.direct_only else "false"
    prefetch = "true" if k.prefetch_scale else "false"
    preload = "true" if k.preload_sf else "false"
    splitk_preload = "true" if workspace_preload_sf else "false"
    # The wave8 kernel's four trailing params default, so they are only spelled
    # out when a kid needs them -- and then all of them up to the last one used,
    # since none can be reached positionally without the ones in front of it.
    # This list must reach at least as far as @@SFMPACK@@ does above, or the
    # launcher names a specialisation this TU never instantiated.
    if kernel_func == "gemm_a8w8_mxscale_flatmm_splitk_kernel":
        # Both, always -- see the matching note on `sfmpack` above.
        mpack = (", true" if k.shuffle_scale else ", false") + (
            ", true" if k.sf_shuf_in_lds else ", false"
        )
    elif k.mpack_sfa or k.xcd_wgm or k.shuffle_scale:
        mpack = f", {'true' if k.mpack_sfa else 'false'}, {k.xcd_wgm}"
        if k.shuffle_scale:
            mpack += ", true"
            if k.sf_shuf_in_lds:
                mpack += ", true"
    else:
        mpack = ""

    def _dev(dtype_tag, d_out, dir_flag, pfk_flag, preload_flag):
        decl = (
            f"template __global__ void {kernel_func}<\n"
            f"    {k.name}_Traits, {d_out}, {dir_flag}, {pfk_flag}, "
            f"{preload_flag}{mpack}>({kargs_name});\n"
        )
        cg._device_instantiations.append(
            {"kid_name": k.name, "dtype": dtype_tag, "device_decl": decl}
        )

    _dev("bf16", "__bf16", direct, prefetch, preload)
    _dev("fp32", "float", direct, prefetch, preload)
    if not k.direct_only:
        # Split-K > 1 workspace path: host launches <Traits, void, DIRECT_ONLY,
        # PREFETCH_SCALE, SPLITK_PRELOAD_SF_LDS>. DIRECT_ONLY is false here
        # (direct kids never take the workspace path).  The split-K preload flag
        # normally inherits the kid, with a per-instance compiler workaround
        # permitted by workspace_preload_sf.
        _dev("void", "void", "false", prefetch, splitk_preload)


_BMM_MXSCALE_MINTERLEAVE_LAUNCHER_BODY = r"""
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
// M-tile interleaved launcher: MI=2 consecutive M tiles per WG share the B
// stream (requires M % (MI*B_M) == 0). splitK arg is unused (must be 1). mmajor:
// O/Y are [M, batch, *] (dim0=M, dim1=batch); wo_a stays batch-major [batch,N,K].
// Caller (opus_bmm.cu dispatch) does dtype/arch/common checks.
template <typename D_C>
void
@@NAME@@(
    aiter_tensor_t &O,
    aiter_tensor_t &wo_a,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int splitK)
{
  using Traits = @@NAME@@_Traits;
  constexpr bool SKIP_SCALE_WAIT = @@SKIP@@;
  constexpr int MI = 2;
  AITER_CHECK(splitK == 1, "@@NAME@@ requires splitK == 1");
  AITER_CHECK(!workspace.has_value(), "@@NAME@@ does not use workspace");

  const int M = O.size(0);
  const int batch = O.size(1);
  const int N = wo_a.size(1);
  const int K = O.size(2);
  AITER_CHECK(M % (MI * Traits::B_M) == 0,
              "@@NAME@@ requires M % ", (MI * Traits::B_M), " == 0, got ", M);
  AITER_CHECK(N % Traits::B_N == 0,
              "@@NAME@@ requires N % ", Traits::B_N, " == 0, got ", N);
  AITER_CHECK(K % Traits::B_K == 0,
              "@@NAME@@ requires K % ", Traits::B_K, " == 0, got ", K);
  const int total_iters = K / Traits::B_K;
  AITER_CHECK(total_iters >= Traits::prefetch_k_iter,
              "@@NAME@@ requires at least ", Traits::prefetch_k_iter,
              " K-tiles, got ", total_iters);

  auto stream = aiter::getCurrentHIPStream();

  opus_gemm_scale_splitk_kargs_gfx950 kargs{};
  kargs.ptr_a = O.data_ptr();
  kargs.ptr_b = wo_a.data_ptr();
  kargs.ptr_ws = nullptr;
  kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;
  const int num_tiles_m = M / Traits::B_M;
  const int num_tiles_n = N / Traits::B_N;
  kargs.split_k = MI;
  kargs.stride_a = (int)O.stride(0);
  kargs.stride_b = (int)wo_a.stride(1);
  kargs.stride_a_batch = (int)O.stride(1);
  kargs.stride_b_batch = (int)wo_a.stride(0);
  kargs.ptr_sfa = x_scale.data_ptr();
  kargs.ptr_sfb = w_scale.data_ptr();
  kargs.stride_sfa = (int)x_scale.stride(0);
  kargs.stride_sfa_batch = (int)x_scale.stride(1);
  kargs.stride_sfb = (int)w_scale.stride(1);
  kargs.stride_sfb_batch = (int)w_scale.stride(0);
  kargs.ptr_c = Y.data_ptr();
  kargs.stride_c = (int)Y.stride(0);
  kargs.stride_c_batch = (int)Y.stride(1);

  const int split_m = num_tiles_m / MI;          // M-tile groups (WGs along M)
  constexpr int NUM_XCD = @@NUM_XCD@@;
  const int m_grp_per_xcd = (split_m + NUM_XCD - 1) / NUM_XCD;
  kargs.stride_ws = split_m;
  kargs.stride_ws_batch = m_grp_per_xcd;
  dim3 grid_main(NUM_XCD * m_grp_per_xcd * num_tiles_n, 1, batch);
  dim3 block_main(Traits::BLOCK_SIZE);
  if (Y.dtype() == AITER_DTYPE_bf16) {
    @@KERNEL@@<Traits, __bf16, SKIP_SCALE_WAIT>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  } else {
    @@KERNEL@@<Traits, float, SKIP_SCALE_WAIT>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  }
}
#endif // launcher only on regular host pass
"""


def gen_bmm_mxscale_minterleave_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    **_unused,
):
    """gfx950 a8w8_mxscale BMM M-tile-interleaved launcher emit (kids 162/163).

    Sibling of gen_bmm_mxscale_flatmm_splitk_instance:
      * kernel template is <Traits, D_OUT, bool SKIP_SCALE_WAIT> (no DIRECT_ONLY/
        PREFETCH_SCALE/PRELOAD_SF_LDS axes, no split-K workspace/reduce path).
      * MI=2 is baked in the launcher; splitK is ignored (must be 1).
      * device instantiation matrix is just (D_OUT in {bf16, float}) x the kid's
        fixed SKIP_SCALE_WAIT flag.
    """
    _, fwd_decl_kargs_tpl, fwd_decl_kargs_fnarg = kargs_template_vars(
        k.kernel_tag, kargs_name
    )

    # Non-templated traits alias: identical geometry/tuple to the flatmm split-K
    # family (fp32 workspace slot, unsigned char e8m0 scale slot).
    traits_aliases = f"""
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, fp32_t, fp32_t, unsigned char>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>,
    opus::seq<{k.GROUP_M}, {k.GROUP_N}, {k.GROUP_K}>,
    {k.WG_PER_CU},
    {cg.num_xcd}>;
"""

    preamble = instance_impl_preamble()
    host_tu_split = instance_impl_host_tu_split(
        traits_header,
        pipeline_header,
        fwd_decl_kargs_tpl,
        kernel_func,
        fwd_decl_kargs_fnarg,
    )

    launcher = (
        _BMM_MXSCALE_MINTERLEAVE_LAUNCHER_BODY.replace("@@NAME@@", k.name)
        .replace("@@NUM_XCD@@", str(cg.num_xcd))
        .replace("@@KERNEL@@", kernel_func)
        .replace("@@SKIP@@", "true" if k.skip_scale_wait else "false")
    )

    INSTANCE_IMPL = f"{preamble}\n{host_tu_split}\n{traits_aliases}\n{launcher}"
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)

    # Host instantiation: launcher templated on D_C; single <fp32_t> stub.
    host_extra = (
        ",\n    aiter_tensor_t &x_scale,"
        "\n    aiter_tensor_t &w_scale,"
        "\n    std::optional<aiter_tensor_t> workspace,"
        "\n    int splitK"
    )
    for dtype in k.output_dtypes:
        host_decl = (
            f"template void\n"
            f"{k.name}<{dtype}>(\n"
            f"    aiter_tensor_t &O,\n"
            f"    aiter_tensor_t &wo_a,\n"
            f"    aiter_tensor_t &Y{host_extra});\n"
        )
        cg._host_instantiations.append(
            {"kid_name": k.name, "dtype": dtype, "host_decl": host_decl}
        )

    # Device instantiation matrix: <Traits, D_OUT, SKIP_SCALE_WAIT> for both Y
    # dtypes (the kid's SKIP_SCALE_WAIT is fixed).
    skip = "true" if k.skip_scale_wait else "false"

    def _dev(dtype_tag, d_out):
        decl = (
            f"template __global__ void {kernel_func}<\n"
            f"    {k.name}_Traits, {d_out}, {skip}>({kargs_name});\n"
        )
        cg._device_instantiations.append(
            {"kid_name": k.name, "dtype": dtype_tag, "device_decl": decl}
        )

    _dev("bf16", "__bf16")
    _dev("fp32", "float")


def _bmm_specialized_traits_alias(k, traits_name, da, db, num_xcd):
    """Non-templated traits alias shared by all a8w8_mxscale BMM specialized
    pipelines (fp32 workspace slot, unsigned char e8m0 scale slot)."""
    return f"""
using {k.name}_Traits = {traits_name}<{k.BLOCK_SIZE},
    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,
    opus::tuple<{da}, {db}, fp32_t, fp32_t, unsigned char>,
    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>,
    opus::seq<{k.GROUP_M}, {k.GROUP_N}, {k.GROUP_K}>,
    {k.WG_PER_CU},
    {num_xcd}>;
"""


def _emit_bmm_specialized(
    cg,
    k,
    kernel_func,
    traits_name,
    kargs_name,
    da,
    db,
    preamble,
    host_tu_split,
    launcher,
    dev_flag_suffix,
    emit_device=True,
):
    """Shared tail for BMM specialized-pipeline emits: write impl/{name}.cuh
    (preamble + host-TU split + traits alias + inlined launcher), then register
    one <fp32_t> host stub and the (bf16, fp32) device instantiation pair.

    dev_flag_suffix is the comma-prefixed template-arg tail after D_OUT in the
    kernel instantiation (e.g. ", true, false, ..." for the wave families,
    "" for wave8n2).

    emit_device=False emits only the host launcher (used by mouter_tunable,
    which reuses the identical gemm_..._mouter_kernel<wg1, D_OUT, SKIP>
    specializations already emitted by the mouter family -- emitting them again
    under a different alias name would be a duplicate-symbol ODR violation).
    """
    if k.kernel_tag in (
        "a8w8_mxscale_bmm_bpreshuffle_compact",
        "a8w8_mxscale_bmm_compact",
    ):
        traits_aliases = (
            f"using {k.name}_Traits = {traits_name}<"
            f"{k.B_M}, {k.B_N}, {k.B_K}, {k.T_M}, {k.T_N}, {k.num_slots}, "
            f"{str(k.cachectl_b == 2).lower()}, {str(k.early_b).lower()}, "
            f"{cg.num_xcd}, "
            f"{str(k.kernel_tag == 'a8w8_mxscale_bmm_compact').lower()}>;"
        )
    else:
        traits_aliases = _bmm_specialized_traits_alias(
            k, traits_name, da, db, cg.num_xcd
        )
    INSTANCE_IMPL = f"{preamble}\n{host_tu_split}\n{traits_aliases}\n{launcher}"
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)

    host_extra = (
        ",\n    aiter_tensor_t &x_scale,"
        "\n    aiter_tensor_t &w_scale,"
        "\n    std::optional<aiter_tensor_t> workspace,"
        "\n    int splitK"
    )
    for dtype in k.output_dtypes:
        host_decl = (
            f"template void\n"
            f"{k.name}<{dtype}>(\n"
            f"    aiter_tensor_t &O,\n"
            f"    aiter_tensor_t &wo_a,\n"
            f"    aiter_tensor_t &Y{host_extra});\n"
        )
        cg._host_instantiations.append(
            {"kid_name": k.name, "dtype": dtype, "host_decl": host_decl}
        )

    if not emit_device:
        return
    for dtype_tag, d_out in (("bf16", "__bf16"), ("fp32", "float")):
        decl = (
            f"template __global__ void {kernel_func}<\n"
            f"    {k.name}_Traits, {d_out}{dev_flag_suffix}>({kargs_name});\n"
        )
        cg._device_instantiations.append(
            {"kid_name": k.name, "dtype": dtype_tag, "device_decl": decl}
        )


# Common launcher signature + shared checks/kargs preamble. mmajor: O/Y are
# [M, batch, *] (dim0=M, dim1=batch); wo_a stays batch-major. Caller does the
# dtype/arch/common checks (see opus_bmm.cu dispatch).
_BMM_SPEC_SIG = r"""
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
template <typename D_C>
void
@@NAME@@(
    aiter_tensor_t &O,
    aiter_tensor_t &wo_a,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int @@SPLITK_ARG@@)
{
  using Traits = @@NAME@@_Traits;
  AITER_CHECK(!workspace.has_value(), "@@NAME@@ does not use workspace");
"""

_BMM_SPEC_KARGS = r"""
  auto stream = aiter::getCurrentHIPStream();

  opus_gemm_scale_splitk_kargs_gfx950 kargs{};
  kargs.ptr_a = O.data_ptr();
  kargs.ptr_b = wo_a.data_ptr();
  kargs.ptr_ws = nullptr;
  kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;
  kargs.stride_a = (int)O.stride(0);
  kargs.stride_b = (int)wo_a.stride(1);
  kargs.stride_ws = N;
  kargs.stride_a_batch = (int)O.stride(1);
  kargs.stride_b_batch = (int)wo_a.stride(0);
  kargs.stride_ws_batch = M * N;
  kargs.ptr_sfa = x_scale.data_ptr();
  kargs.ptr_sfb = w_scale.data_ptr();
  kargs.stride_sfa = (int)x_scale.stride(0);
  kargs.stride_sfa_batch = (int)x_scale.stride(1);
  kargs.stride_sfb = (int)w_scale.stride(1);
  kargs.stride_sfb_batch = (int)w_scale.stride(0);
  kargs.ptr_c = Y.data_ptr();
  kargs.stride_c = (int)Y.stride(0);
  kargs.stride_c_batch = (int)Y.stride(1);
"""


# Compact family: one runtime-dimension path with bounded K segments.
_BMM_COMPACT_LAUNCHER_BODY = (
    _BMM_SPEC_SIG.replace("@@SPLITK_ARG@@", "splitK")
    + r"""  AITER_CHECK(splitK == 0 || splitK == 1, "@@NAME@@ requires splitK <= 1");
  const int64_t M = O.size(0), batch = O.size(1), N = wo_a.size(1), K = O.size(2);
  AITER_CHECK(M > 0 && M < 2048 && batch > 0 && batch <= 16 && N > 0 && N <= 2147483647 && K > 0 && K <= 2147483647,
              "@@NAME@@ requires M in [1,2047], batch in [1,16], positive int32 N and K");
  AITER_CHECK(N % 128 == 0 && N % Traits::B_N == 0 && K % Traits::B_K == 0,
              "@@NAME@@ requires N aligned to 128 and B_N, and K aligned to B_K");
  const int64_t output_bytes = Y.dtype() == AITER_DTYPE_bf16 ? 2 : 4;
  AITER_CHECK(M*batch*K <= 2147483647 && N*K <= 2147483647 &&
              M*batch*N*output_bytes <= 2147483647,
              "@@NAME@@ requires A, each B batch, and Y byte spans to fit signed int32");
  const int64_t scale_k = K / 128;
  // A, x_scale and Y may sit token-major or batch-major ([G, M, *] memory under
  // an [M, G, *] view). Size-one axes do not contribute to addresses and may
  // carry any stride after a transpose/clone, so theirs are taken as zero.
  const int64_t sam = M == 1 ? 0 : O.stride(0), sab = batch == 1 ? 0 : O.stride(1);
  const int64_t ssm = M == 1 ? 0 : x_scale.stride(0), ssb = batch == 1 ? 0 : x_scale.stride(1);
  const int64_t sym = M == 1 ? 0 : Y.stride(0), syb = batch == 1 ? 0 : Y.stride(1);
  AITER_CHECK(O.stride(2) == 1 && x_scale.stride(2) == 1 && Y.stride(2) == 1 &&
              sam >= 0 && sab >= 0 && ssm >= 0 && ssb >= 0 && sym >= 0 && syb >= 0 &&
              (batch == 1 || wo_a.stride(0) == N*K) && wo_a.stride(1) == K &&
              (batch == 1 || w_scale.stride(0) == (N/128)*scale_k) && w_scale.stride(1) == scale_k,
              "@@NAME@@ requires unit-stride K/N axes, non-negative strides and contiguous B");
  AITER_CHECK(sam % 16 == 0 && sab % 16 == 0 &&
              (sym * output_bytes) % 16 == 0 && (syb * output_bytes) % 16 == 0,
              "@@NAME@@ requires 16-byte A and Y row and batch strides");
  AITER_CHECK((M - 1)*sam + (batch - 1)*sab + K <= 2147483647 &&
              (M - 1)*ssm + (batch - 1)*ssb + scale_k <= 2147483647 &&
              ((M - 1)*sym + (batch - 1)*syb + N)*output_bytes <= 2147483647,
              "@@NAME@@ requires A, scale and Y extents to fit signed int32");
  AITER_CHECK(reinterpret_cast<uintptr_t>(O.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(wo_a.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(Y.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(x_scale.data_ptr()) % 4 == 0 &&
              reinterpret_cast<uintptr_t>(w_scale.data_ptr()) % 4 == 0,
              "@@NAME@@ requires 16-byte A/B/Y alignment and 4-byte scale alignment");
"""
    + r"""
  auto stream = aiter::getCurrentHIPStream();

  opus_bmm_compact_kargs_gfx950 kargs{};
  kargs.ptr_a = O.data_ptr(); kargs.ptr_b = wo_a.data_ptr();
  kargs.ptr_c = Y.data_ptr();
  kargs.ptr_sfa = x_scale.data_ptr(); kargs.ptr_sfb = w_scale.data_ptr();
  kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;
  kargs.sam = sam; kargs.sab = sab; kargs.ssm = ssm; kargs.ssb = ssb;
  kargs.sym = sym; kargs.syb = syb;
"""
    + r"""
  const int tiles = (M + Traits::B_M - 1) / Traits::B_M * (N / Traits::B_N);
  constexpr int NUM_XCD = Traits::NUM_XCD;
  dim3 grid_main((tiles * batch + NUM_XCD - 1) / NUM_XCD * NUM_XCD);
  dim3 block_main(Traits::BLOCK_SIZE);
  if (Y.dtype() == AITER_DTYPE_bf16)
    @@KERNEL@@<Traits, __bf16><<<grid_main, block_main, 0, stream>>>(kargs);
  else
    @@KERNEL@@<Traits, float><<<grid_main, block_main, 0, stream>>>(kargs);
}
#endif
"""
)


def gen_bmm_mxscale_compact_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    **_unused,
):
    _, tpl, fn = kargs_template_vars(k.kernel_tag, kargs_name)
    launcher = _BMM_COMPACT_LAUNCHER_BODY.replace("@@NAME@@", k.name).replace(
        "@@KERNEL@@", kernel_func
    )
    _emit_bmm_specialized(
        cg,
        k,
        kernel_func,
        traits_name,
        kargs_name,
        da,
        db,
        instance_impl_preamble(),
        instance_impl_host_tu_split(
            traits_header, pipeline_header, tpl, kernel_func, fn
        ),
        launcher,
        "",
    )


# ---- wave8n2 (kid 132) ----
_BMM_WAVE8N2_LAUNCHER_BODY = (
    _BMM_SPEC_SIG.replace("@@SPLITK_ARG@@", "splitK")
    + r"""  AITER_CHECK(splitK == 1, "@@NAME@@ requires splitK == 1");
  const int M = O.size(0);
  const int batch = O.size(1);
  const int N = wo_a.size(1);
  const int K = O.size(2);
  constexpr int LOGICAL_B_N = Traits::B_N * 2;
  AITER_CHECK(M % Traits::B_M == 0,
              "@@NAME@@ requires M % ", Traits::B_M, " == 0, got ", M);
  AITER_CHECK(N % LOGICAL_B_N == 0,
              "@@NAME@@ requires N % ", LOGICAL_B_N, " == 0, got ", N);
  AITER_CHECK(K % Traits::B_K == 0,
              "@@NAME@@ requires K % ", Traits::B_K, " == 0, got ", K);
"""
    + _BMM_SPEC_KARGS.replace(
        "kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;",
        "kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;\n  kargs.split_k = 1;",
    )
    + r"""
  const int num_tiles_m = M / Traits::B_M;
  const int num_tiles_n = N / LOGICAL_B_N;
  dim3 grid_main(num_tiles_m * num_tiles_n, 1, batch);
  dim3 block_main(512);
  if (Y.dtype() == AITER_DTYPE_bf16) {
    @@KERNEL@@<Traits, __bf16>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  } else {
    @@KERNEL@@<Traits, float>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  }
}
#endif // launcher only on regular host pass
"""
)


def gen_bmm_mxscale_wave8n2_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    **_unused,
):
    _, tpl, fn = kargs_template_vars(k.kernel_tag, kargs_name)
    launcher = _BMM_WAVE8N2_LAUNCHER_BODY.replace("@@NAME@@", k.name).replace(
        "@@KERNEL@@", kernel_func
    )
    _emit_bmm_specialized(
        cg,
        k,
        kernel_func,
        traits_name,
        kargs_name,
        da,
        db,
        instance_impl_preamble(),
        instance_impl_host_tu_split(
            traits_header, pipeline_header, tpl, kernel_func, fn
        ),
        launcher,
        "",
    )


def _cppbool(v):
    return "true" if v else "false"


# ---- wave4m2_selfload (kids 134/142/148) ----
_BMM_WAVE4M2_LAUNCHER_BODY = (
    _BMM_SPEC_SIG.replace("@@SPLITK_ARG@@", "splitK")
    + r"""  AITER_CHECK(splitK == 1, "@@NAME@@ requires splitK == 1");
  constexpr bool SKIP_SCALE_WAIT = @@SSW@@;
  constexpr bool PACK_SCALE_ON_DEMAND = @@PSOD@@;
  const int M = O.size(0);
  const int batch = O.size(1);
  const int N = wo_a.size(1);
  const int K = O.size(2);
  constexpr int LOGICAL_B_M = Traits::B_M * @@MFAC@@;
  AITER_CHECK(M % LOGICAL_B_M == 0,
              "@@NAME@@ requires M % ", LOGICAL_B_M, " == 0, got ", M);
  AITER_CHECK(N % Traits::B_N == 0,
              "@@NAME@@ requires N % ", Traits::B_N, " == 0, got ", N);
  AITER_CHECK(K % Traits::B_K == 0,
              "@@NAME@@ requires K % ", Traits::B_K, " == 0, got ", K);
"""
    + _BMM_SPEC_KARGS.replace(
        "kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;",
        "kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;\n  kargs.split_k = 1;",
    )
    + r"""
  const int num_tiles_m = M / LOGICAL_B_M;
  const int num_tiles_n = N / Traits::B_N;
  dim3 grid_main(num_tiles_m * num_tiles_n, 1, batch);
  dim3 block_main(256);
  if (Y.dtype() == AITER_DTYPE_bf16) {
    @@KERNEL@@<
        Traits, __bf16, SKIP_SCALE_WAIT, PACK_SCALE_ON_DEMAND>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  } else {
    @@KERNEL@@<
        Traits, float, SKIP_SCALE_WAIT, PACK_SCALE_ON_DEMAND>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  }
}
#endif // launcher only on regular host pass
"""
)


def _gen_bmm_mxscale_wave4m2_family_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    m_factor,
    **_unused,
):
    """Self-contained split_k=1 launcher shared by the four-wave direct kernels.

    m_factor is how many B_M row blocks one workgroup covers: 2 for the wave4m2
    kernels, which stack two M phases, and 1 for the all-wave 2x2 grid, where
    the four waves split a single tile.
    """
    _, tpl, fn = kargs_template_vars(k.kernel_tag, kargs_name)
    launcher = (
        _BMM_WAVE4M2_LAUNCHER_BODY.replace("@@NAME@@", k.name)
        .replace("@@KERNEL@@", kernel_func)
        .replace("@@SSW@@", _cppbool(k.skip_scale_wait))
        .replace("@@PSOD@@", _cppbool(k.pack_scale_on_demand))
        .replace("@@MFAC@@", str(m_factor))
    )
    suffix = f", {_cppbool(k.skip_scale_wait)}, {_cppbool(k.pack_scale_on_demand)}"
    _emit_bmm_specialized(
        cg,
        k,
        kernel_func,
        traits_name,
        kargs_name,
        da,
        db,
        instance_impl_preamble(),
        instance_impl_host_tu_split(
            traits_header, pipeline_header, tpl, kernel_func, fn
        ),
        launcher,
        suffix,
    )


def gen_bmm_mxscale_wave4m2_selfload_instance(*args, **kwargs):
    return _gen_bmm_mxscale_wave4m2_family_instance(*args, m_factor=2, **kwargs)


# ---- mouter (kids 131/144) + mouter_tunable (kids 160/161) ----
# Shared persistent-mouter kernel; the two families differ only in how m_per_wg
# is derived (heuristic vs API-splitK sweep). XCD-aware grid remap is identical.
_BMM_MOUTER_CHECKS = r"""  constexpr bool SKIP_SCALE_WAIT = @@SSW@@;
  const int M = O.size(0);
  const int batch = O.size(1);
  const int N = wo_a.size(1);
  const int K = O.size(2);
  AITER_CHECK(M % Traits::B_M == 0,
              "@@NAME@@ requires M % ", Traits::B_M, " == 0, got ", M);
  AITER_CHECK(N % Traits::B_N == 0,
              "@@NAME@@ requires N % ", Traits::B_N, " == 0, got ", N);
  AITER_CHECK(K % Traits::B_K == 0,
              "@@NAME@@ requires K % ", Traits::B_K, " == 0, got ", K);
  const int total_iters = K / Traits::B_K;
  AITER_CHECK(total_iters >= Traits::prefetch_k_iter,
              "@@NAME@@ requires at least ", Traits::prefetch_k_iter,
              " K-tiles, got ", total_iters);
"""

_BMM_MOUTER_KARGS = r"""
  auto stream = aiter::getCurrentHIPStream();

  opus_gemm_scale_splitk_kargs_gfx950 kargs{};
  kargs.ptr_a = O.data_ptr();
  kargs.ptr_b = wo_a.data_ptr();
  kargs.ptr_ws = nullptr;
  kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;
  const int num_tiles_m = M / Traits::B_M;
  const int num_tiles_n = N / Traits::B_N;
"""

_BMM_MOUTER_TAIL = r"""  kargs.split_k = m_per_wg;
  kargs.stride_a = (int)O.stride(0);
  kargs.stride_b = (int)wo_a.stride(1);
  kargs.stride_ws = N;
  kargs.stride_a_batch = (int)O.stride(1);
  kargs.stride_b_batch = (int)wo_a.stride(0);
  kargs.stride_ws_batch = M * N;
  kargs.ptr_sfa = x_scale.data_ptr();
  kargs.ptr_sfb = w_scale.data_ptr();
  kargs.stride_sfa = (int)x_scale.stride(0);
  kargs.stride_sfa_batch = (int)x_scale.stride(1);
  kargs.stride_sfb = (int)w_scale.stride(1);
  kargs.stride_sfb_batch = (int)w_scale.stride(0);
  kargs.ptr_c = Y.data_ptr();
  kargs.stride_c = (int)Y.stride(0);
  kargs.stride_c_batch = (int)Y.stride(1);

  const int split_m = (num_tiles_m + m_per_wg - 1) / m_per_wg;
  constexpr int NUM_XCD = @@NUM_XCD@@;
  const int m_grp_per_xcd = (split_m + NUM_XCD - 1) / NUM_XCD;
  kargs.stride_ws = split_m;
  kargs.stride_ws_batch = m_grp_per_xcd;
  dim3 grid_main(NUM_XCD * m_grp_per_xcd * num_tiles_n, 1, batch);
  dim3 block_main(Traits::BLOCK_SIZE);
  if (Y.dtype() == AITER_DTYPE_bf16) {
    @@KERNEL@@<Traits, __bf16, SKIP_SCALE_WAIT>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  } else {
    @@KERNEL@@<Traits, float, SKIP_SCALE_WAIT>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  }
}
#endif // launcher only on regular host pass
"""

_BMM_MOUTER_LAUNCHER_BODY = (
    _BMM_SPEC_SIG.replace("@@SPLITK_ARG@@", "splitK")
    + '  AITER_CHECK(splitK == 1, "@@NAME@@ requires splitK == 1");\n'
    + _BMM_MOUTER_CHECKS
    + _BMM_MOUTER_KARGS
    + "  const int m_per_wg = (num_tiles_m >= 16) ? 2 : 1;\n"
    + _BMM_MOUTER_TAIL
)

# Tunable variant: API splitK is repurposed as m_per_wg (clamped to [1,
# num_tiles_m]); reuses the same mouter kernel.
_BMM_MOUTER_TUNABLE_LAUNCHER_BODY = (
    _BMM_SPEC_SIG.replace("@@SPLITK_ARG@@", "splitK")
    + '  AITER_CHECK(splitK >= 1, "@@NAME@@ requires splitK >= 1");\n'
    + _BMM_MOUTER_CHECKS
    + _BMM_MOUTER_KARGS
    + "  int m_per_wg = splitK;\n"
    "  if (m_per_wg > num_tiles_m) m_per_wg = num_tiles_m;\n"
    "  if (m_per_wg < 1) m_per_wg = 1;\n" + _BMM_MOUTER_TAIL
)


def gen_bmm_mxscale_mouter_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    **_unused,
):
    _, tpl, fn = kargs_template_vars(k.kernel_tag, kargs_name)
    launcher = (
        _BMM_MOUTER_LAUNCHER_BODY.replace("@@NAME@@", k.name)
        .replace("@@NUM_XCD@@", str(cg.num_xcd))
        .replace("@@KERNEL@@", kernel_func)
        .replace("@@SSW@@", _cppbool(k.skip_scale_wait))
    )
    _emit_bmm_specialized(
        cg,
        k,
        kernel_func,
        traits_name,
        kargs_name,
        da,
        db,
        instance_impl_preamble(),
        instance_impl_host_tu_split(
            traits_header, pipeline_header, tpl, kernel_func, fn
        ),
        launcher,
        f", {_cppbool(k.skip_scale_wait)}",
    )


def gen_bmm_mxscale_mouter_tunable_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    **_unused,
):
    _, tpl, fn = kargs_template_vars(k.kernel_tag, kargs_name)
    launcher = (
        _BMM_MOUTER_TUNABLE_LAUNCHER_BODY.replace("@@NAME@@", k.name)
        .replace("@@NUM_XCD@@", str(cg.num_xcd))
        .replace("@@KERNEL@@", kernel_func)
        .replace("@@SSW@@", _cppbool(k.skip_scale_wait))
    )
    # host-only: device instantiations are shared with the mouter family.
    _emit_bmm_specialized(
        cg,
        k,
        kernel_func,
        traits_name,
        kargs_name,
        da,
        db,
        instance_impl_preamble(),
        instance_impl_host_tu_split(
            traits_header, pipeline_header, tpl, kernel_func, fn
        ),
        launcher,
        f", {_cppbool(k.skip_scale_wait)}",
        emit_device=False,
    )


# ---- pipeline (kids 150/158/151/152) ----
# Dual bf16/fp32 traits (output dtype baked into the traits tuple slot 3),
# non-splitk scale kargs, BLOCK_SIZE 512. Flags pick one of four scale kernels.
_BMM_PIPELINE_LAUNCHER_BODY = r"""
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
// mmajor: O/Y are [M, batch, *] (dim0=M, dim1=batch); wo_a stays batch-major.
// splitK must be 1 (checked by caller). Caller does dtype/arch/common checks.
template <typename D_C>
void
@@NAME@@(
    aiter_tensor_t &O,
    aiter_tensor_t &wo_a,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int splitK)
{
  using Bf16Traits = @@NAME@@_Bf16Traits;
  using Fp32Traits = @@NAME@@_Fp32Traits;
  AITER_CHECK(splitK == 1, "@@NAME@@ requires splitK == 1");
  AITER_CHECK(!workspace.has_value(), "@@NAME@@ does not use workspace");
  const int M = O.size(0);
  const int batch = O.size(1);
  const int N = wo_a.size(1);
  const int K = O.size(2);
  // No M alignment requirement: the kernel bounds its A / sfa / C buffers to the
  // tile's valid row window, so a partial trailing M tile is masked by buffer OOB.
  AITER_CHECK(N % Bf16Traits::B_N == 0,
              "@@NAME@@ requires N % ", Bf16Traits::B_N, " == 0, got ", N);
  AITER_CHECK(K % Bf16Traits::B_K == 0,
              "@@NAME@@ requires K % ", Bf16Traits::B_K, " == 0, got ", K);
  // The main loop and its tail consume K tiles in pairs; an odd count reads
  // one tile past the end and silently corrupts Y.
  AITER_CHECK((K / Bf16Traits::B_K) % 2 == 0,
              "@@NAME@@ requires an even K / ", Bf16Traits::B_K, ", got K=", K);
@@PRELOAD_CHECK@@
  opus_gemm_scale_kargs_gfx950 kargs{};
  kargs.ptr_a = O.data_ptr();
  kargs.ptr_b = wo_a.data_ptr();
  kargs.ptr_c = Y.data_ptr();
  kargs.m = M;
  kargs.n = N;
  kargs.k = K;
  kargs.batch = batch;
  kargs.stride_a = (int)O.stride(0);
  kargs.stride_b = (int)wo_a.stride(1);
  kargs.stride_c = (int)Y.stride(0);
  kargs.stride_a_batch = (int)O.stride(1);
  kargs.stride_b_batch = (int)wo_a.stride(0);
  kargs.stride_c_batch = (int)Y.stride(1);
  kargs.ptr_sfa = x_scale.data_ptr();
  kargs.ptr_sfb = w_scale.data_ptr();
  kargs.stride_sfa = (int)x_scale.stride(0);
  kargs.stride_sfa_batch = (int)x_scale.stride(1);
  kargs.stride_sfb = (int)w_scale.stride(1);
  kargs.stride_sfb_batch = (int)w_scale.stride(0);

  const int num_tiles_m = (M + Bf16Traits::B_M - 1) / Bf16Traits::B_M;
  const int num_tiles_n = N / Bf16Traits::B_N;
  dim3 grid_main(num_tiles_m * num_tiles_n, 1, batch);
  dim3 block_main(Bf16Traits::BLOCK_SIZE);
  auto stream = aiter::getCurrentHIPStream();
  if (Y.dtype() == AITER_DTYPE_bf16) {
    @@KERNEL@@<Bf16Traits><<<grid_main, block_main, 0, stream>>>(kargs);
  } else {
    @@KERNEL@@<Fp32Traits><<<grid_main, block_main, 0, stream>>>(kargs);
  }
}
#endif // launcher only on regular host pass
"""


def _bmm_pipeline_sf_unbounded(k):
    """Whether every LDS scale panel of the pipeline kid slides with K.

    The GROUP_N=1 preload kids already slide both windows, so only their
    launch guard held them to the panel ceiling; sf_long_k kids slide the
    B block panel too.
    """
    return k.sf_long_k or (k.GROUP_N == 1 and (k.preload_sf_lds or k.preload_sfa_lds))


def _bmm_pipeline_dual_traits_alias(k, traits_name):
    def one(suffix, out_dtype):
        base = (
            f"{traits_name}<{k.BLOCK_SIZE},\n"
            f"    opus::seq<{k.B_M}, {k.B_N}, {k.B_K}>,\n"
            f"    opus::tuple<fp8_t, fp8_t, {out_dtype}, fp32_t, unsigned char>,\n"
            f"    opus::seq<{k.VEC_A}, {k.VEC_B}, {k.VEC_C}>,\n"
            f"    opus::seq<{k.GROUP_M}, {k.GROUP_N}, {k.GROUP_K}>>"
        )
        if _bmm_pipeline_sf_unbounded(k):
            return (
                f"struct {k.name}_{suffix} : {base} {{\n"
                "    static constexpr int SF_PRELOAD_K_MAX = 1 << 20;\n"
                "};\n"
            )
        return f"using {k.name}_{suffix} = {base};\n"

    return "\n" + one("Bf16Traits", "bf16_t") + one("Fp32Traits", "fp32_t")


def gen_bmm_mxscale_pipeline_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    **_unused,
):
    if k.preload_sf_lds:
        real_kernel = "gemm_a8w8_scale_preload_sf_kernel"
    elif k.preload_sfa_lds:
        real_kernel = "gemm_a8w8_scale_preload_sfa_kernel"
    else:
        real_kernel = "gemm_a8w8_scale_kernel"

    _, tpl, fn = kargs_template_vars(k.kernel_tag, kargs_name)
    preload_check = ""
    if k.preload_sf_lds or k.preload_sfa_lds:
        # The kernel returns without writing Y when K exceeds the LDS scale
        # panel, which a caller reads as a GEMM that produced zeros. Check the
        # traits bound here so it raises instead.
        preload_check = (
            "  AITER_CHECK(K <= Bf16Traits::SF_PRELOAD_K_MAX,\n"
            f'              "{k.name} preloads the scale panel into LDS and '
            'so requires K <= ", Bf16Traits::SF_PRELOAD_K_MAX, ", got ", K);\n'
        )
    launcher = (
        _BMM_PIPELINE_LAUNCHER_BODY.replace("@@NAME@@", k.name)
        .replace("@@KERNEL@@", real_kernel)
        .replace("@@PRELOAD_CHECK@@", preload_check)
    )

    traits_aliases = _bmm_pipeline_dual_traits_alias(k, traits_name)
    host_tu = instance_impl_host_tu_split(
        traits_header, pipeline_header, tpl, real_kernel, fn
    )
    INSTANCE_IMPL = (
        f"{instance_impl_preamble()}\n{host_tu}\n{traits_aliases}\n{launcher}"
    )
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)

    host_extra = (
        ",\n    aiter_tensor_t &x_scale,"
        "\n    aiter_tensor_t &w_scale,"
        "\n    std::optional<aiter_tensor_t> workspace,"
        "\n    int splitK"
    )
    for dtype in k.output_dtypes:
        host_decl = (
            f"template void\n{k.name}<{dtype}>(\n"
            f"    aiter_tensor_t &O,\n    aiter_tensor_t &wo_a,\n"
            f"    aiter_tensor_t &Y{host_extra});\n"
        )
        cg._host_instantiations.append(
            {"kid_name": k.name, "dtype": dtype, "host_decl": host_decl}
        )

    for dtype_tag, traits_suffix in (("bf16", "Bf16Traits"), ("fp32", "Fp32Traits")):
        decl = (
            f"template __global__ void {real_kernel}<\n"
            f"    {k.name}_{traits_suffix}>({kargs_name});\n"
        )
        cg._device_instantiations.append(
            {"kid_name": k.name, "dtype": dtype_tag, "device_decl": decl}
        )


# ---- fused (kid 100) ----
# Fused-reduce split-K path (counter/atomic variant). Same 256x32x128x128 wg2
# traits + gemm_a8w8_mxscale_flatmm_splitk_kernel<Traits, D_OUT, false, false,
# false> device symbols as standard kid 0/32 -> host-only emit.
_BMM_FUSED_LAUNCHER_BODY = r"""
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
// mmajor fused-reduce launcher: the main kernel accumulates partials into the
// Y buffer directly via an atomic tile counter (no separate reduce kernel).
// Caller (opus_bmm.cu dispatch) does dtype/arch/common checks.
template <typename D_C>
void
@@NAME@@(
    aiter_tensor_t &O,
    aiter_tensor_t &wo_a,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int splitK)
{
  using Traits = @@NAME@@_Traits;
  AITER_CHECK(splitK >= 1, "splitK must be >= 1");

  const int M = O.size(0);
  const int batch = O.size(1);
  const int N = wo_a.size(1);
  const int K = O.size(2);
  // No M alignment: the partial tile is masked in-kernel (see the launcher above).
  AITER_CHECK(N % Traits::B_N == 0,
              "@@NAME@@ requires N % ", Traits::B_N, " == 0, got ", N);
  AITER_CHECK(K % Traits::B_K == 0,
              "@@NAME@@ requires K % ", Traits::B_K, " == 0, got ", K);

  const int split_k = splitK;
  const bool no_split_k = (split_k == 1);
  const int total_iters = K / Traits::B_K;
  const int iters_full = (total_iters + split_k - 1) / split_k;
  const int last_loops = total_iters - (split_k - 1) * iters_full;
  AITER_CHECK(last_loops >= Traits::prefetch_k_iter,
              "@@NAME@@ requires every split to have at least ",
              Traits::prefetch_k_iter, " K-tiles; K=", K,
              " gives total_iters=", total_iters, ", splitK=", split_k,
              ", last split loops=", last_loops);

  const int num_tiles_m = (M + Traits::B_M - 1) / Traits::B_M;
  const int num_tiles_n = (N + Traits::B_N - 1) / Traits::B_N;
  const int padded_M = num_tiles_m * Traits::B_M;
  const int padded_N = num_tiles_n * Traits::B_N;
  const size_t partial_bytes = (size_t)split_k * (size_t)batch
                             * (size_t)padded_M * (size_t)padded_N * sizeof(float);
  const size_t counter_offset = (partial_bytes + 255) & ~((size_t)255);
  const size_t counter_bytes = (size_t)batch * (size_t)num_tiles_m
                             * (size_t)num_tiles_n * sizeof(int);

  auto stream = aiter::getCurrentHIPStream();

  opus_gemm_scale_splitk_kargs_gfx950 kargs{};
  kargs.ptr_a = O.data_ptr();
  kargs.ptr_b = wo_a.data_ptr();
  kargs.ptr_ws = nullptr;
  kargs.m = M; kargs.n = N; kargs.k = K; kargs.batch = batch;
  kargs.split_k = split_k;
  kargs.stride_a = (int)O.stride(0);
  kargs.stride_b = (int)wo_a.stride(1);
  kargs.stride_ws = padded_N;
  kargs.stride_a_batch = (int)O.stride(1);
  kargs.stride_b_batch = (int)wo_a.stride(0);
  kargs.stride_ws_batch = padded_M * padded_N;
  kargs.ptr_sfa = x_scale.data_ptr();
  kargs.ptr_sfb = w_scale.data_ptr();
  kargs.stride_sfa = (int)x_scale.stride(0);
  kargs.stride_sfa_batch = (int)x_scale.stride(1);
  kargs.stride_sfb = (int)w_scale.stride(1);
  kargs.stride_sfb_batch = (int)w_scale.stride(0);

  dim3 grid_main(num_tiles_m * num_tiles_n * split_k, 1, batch);
  dim3 block_main(Traits::BLOCK_SIZE);
  if (no_split_k) {
    AITER_CHECK(!workspace.has_value(),
                "@@NAME@@ splitK == 1 does not use workspace");
    kargs.ptr_c = Y.data_ptr();
    kargs.stride_c = (int)Y.stride(0);
    kargs.stride_c_batch = (int)Y.stride(1);
    if (Y.dtype() == AITER_DTYPE_bf16) {
      @@KERNEL@@<Traits, __bf16, false, false, false, false, false>
          <<<grid_main, block_main, 0, stream>>>(kargs);
    } else {
      @@KERNEL@@<Traits, float, false, false, false, false, false>
          <<<grid_main, block_main, 0, stream>>>(kargs);
    }
    return;
  }

  const size_t ws_bytes = counter_offset + counter_bytes;
  const size_t required_numel = (ws_bytes + sizeof(float) - 1) / sizeof(float);
  AITER_CHECK(workspace.has_value(),
              "@@NAME@@ splitK > 1 requires workspace");
  void* workspace_ptr = opus_validate_workspace(
      workspace.value(), O, AITER_DTYPE_fp32, required_numel, 16, "@@NAME@@");
  kargs.ptr_ws = workspace_ptr;

  kargs.ptr_c = Y.data_ptr();
  kargs.stride_c = (int)Y.stride(0);
  kargs.stride_c_batch = (int)Y.stride(1);
  kargs.counter_offset_bytes = counter_offset;
  HIP_CALL(hipMemsetAsync(static_cast<char*>(workspace_ptr) + counter_offset,
                          0, counter_bytes, stream));
  if (Y.dtype() == AITER_DTYPE_bf16) {
    @@KERNEL@@<Traits, __bf16, false, false, false, false, false>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  } else {
    @@KERNEL@@<Traits, float, false, false, false, false, false>
        <<<grid_main, block_main, 0, stream>>>(kargs);
  }
}
#endif // launcher only on regular host pass
"""


def gen_bmm_mxscale_fused_instance(
    cg,
    k,
    pipeline_header,
    traits_header,
    kernel_func,
    da,
    db,
    traits_name,
    kargs_name,
    kargs_template_vars,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    record_one_instantiation,
    **_unused,
):
    _, tpl, fn = kargs_template_vars(k.kernel_tag, kargs_name)
    launcher = _BMM_FUSED_LAUNCHER_BODY.replace("@@NAME@@", k.name).replace(
        "@@KERNEL@@", kernel_func
    )
    # host-only: device symbols
    # <Traits, D_OUT, false, false, false, false, false> are shared with the
    # standard flatmm split-K kid 0/32 (same traits) and emitted there.
    #
    # _BMM_FUSED_LAUNCHER_BODY spells the trailing bools out in full at both
    # launch sites, and must: under OPUS_FUSED_HOST_TU the impl header emits a
    # bare forward declaration instead of including the pipeline header, so no
    # default template argument is in scope.
    _emit_bmm_specialized(
        cg,
        k,
        kernel_func,
        traits_name,
        kargs_name,
        da,
        db,
        instance_impl_preamble('\n#include "opus_gemm_common.cuh"'),
        instance_impl_host_tu_split(
            traits_header, pipeline_header, tpl, kernel_func, fn
        ),
        launcher,
        "",
        emit_device=False,
    )


# ---------- a4w4 (MXFP4 x MXFP4 NT, 1x32 e8m0 scales), layout="plain" ----------
# Plain row-major inputs (the layout of Triton gemm_afp4wfp4): XQ [batch, M, K/2]
# and WQ [batch, N, K/2] fp4x2, x_scale / w_scale e8m0 [rows, K/32] per batch
# (2D [batch * rows, K/32] or 3D [batch, rows, K/32]; rows >= M / N, no
# padding), Y [batch, M, N] bf16. opus_gemm_a4w4_launch (opus_gemm.cu)
# checks the shapes.

_A4W4_PARAMS = """(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int splitK)"""

# Shape and row-major scale geometry shared by both a4w4 launchers.
_A4W4_KARGS = """
    static_assert(std::is_same<D_C, bf16_t>::value, "a4w4 writes bf16");
    const int batch = XQ.size(0);
    const int M = XQ.size(1);
    // fp4x2: two elements per byte. opus_gemm_a4w4_launch bounds M / N / K to int.
    const int K = (int)(XQ.size(2) * 2);
    const int N = WQ.size(1);
    const int sf_cols_a = x_scale.size(-1), sf_cols_b = w_scale.size(-1);
    // Scale bytes per batch, the row count in 64 bits: rows >= M / N has no upper bound
    // (2^31 rows of 8 columns are +16 GiB; narrowed to int they were -16 GiB).
    constexpr auto sf_batch_bytes = [](int64_t rows, int64_t cols) {{ return rows * cols; }};
    static_assert(sf_batch_bytes(int64_t(1) << 31, 8) == int64_t(1) << 34, "scale rows narrowed");

    {kargs_name} kargs{{}};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.ptr_sfa = x_scale.data_ptr();
    kargs.ptr_sfb = w_scale.data_ptr();
    kargs.m = M;
    kargs.n = N;
    kargs.k = K;
    kargs.batch = batch;
    kargs.stride_a = K / 2;  // bytes
    kargs.stride_b = K / 2;
    kargs.stride_c = N;
    kargs.stride_a_batch = (long long)M * (K / 2);
    kargs.stride_b_batch = (long long)N * (K / 2);
    kargs.stride_c_batch = (long long)M * N;
    kargs.stride_sfa = sf_cols_a;  // bytes of one row-major scale row (K/32)
    kargs.stride_sfb = sf_cols_b;
    kargs.stride_sfa_batch = sf_batch_bytes(x_scale.dim() == 3 ? x_scale.size(1) : x_scale.size(0) / batch, sf_cols_a);
    kargs.stride_sfb_batch = sf_batch_bytes(w_scale.dim() == 3 ? w_scale.size(1) : w_scale.size(0) / batch, sf_cols_b);
    auto stream = aiter::getCurrentHIPStream();
    // The kernel binds one tile of A / B / C to a buffer descriptor with a 32-bit
    // byte range and indexes it with int offsets over the full tile.
    AITER_CHECK((int64_t){tile_max} * (K / 2) <= INT32_MAX && (int64_t)2 * {bm} * N <= INT32_MAX,
                "{name}: one {bm}x{bn} tile of the operands is over the 2 GiB buffer range the kernel "
                "addresses (needs {tile_max} * K / 2 <= ", INT32_MAX, " and 2 * {bm} * N <= ", INT32_MAX,
                ", got N=", N, " K=", K, ")");"""


def _a4w4_kargs(k, kargs_name, bm, bn):
    return _A4W4_KARGS.format(
        kargs_name=kargs_name, name=k.name, bm=bm, bn=bn, tile_max=max(bm, bn)
    )


def _record_a4w4_host(cg, k):
    for CDtype in k.output_dtypes:
        cg._host_instantiations.append(
            {
                "kid_name": k.name,
                "dtype": CDtype,
                "host_decl": f"template void\n{k.name}<{CDtype}>{_A4W4_PARAMS};\n",
            }
        )


def gen_a4w4_co_instance(
    cg, k, traits_header, kargs_name, instance_impl_preamble, **_unused
):
    """Host launcher of one pre-compiled a4w4 kid.

    The device code is gen_co/gfx950/a4w4/<k.name>.co (build_co.py --arch gfx950
    --family a4w4), loaded at runtime by opus_co_launch_gfx950.cuh; no device TU.
    No split-K variant: splitK must be <= 1 and workspace is unused.
    """
    from opus_gemm_common import A4W4_CO_DIR

    A4W4_KARGS_BYTES = (
        128  # sizeof(opus_gemm_mxfp4_kargs_gfx950), as build_co.py checks
    )

    nob_check = (
        f"""
    AITER_CHECK(M % {k.B_M} == 0 && N % {k.B_N} == 0,
                "{k.name} needs M % {k.B_M} == 0 and N % {k.B_N} == 0 (M=", M, " N=", N, ")");"""
        if k.co_variant == "nob"
        else ""
    )
    # "np": one tile per block; "" / "nob": persistent, at most one block per CU.
    grid = (
        "tiles" if k.co_variant == "np" else "std::min(tiles, (int)get_num_cu_func())"
    )
    kargs_code = _a4w4_kargs(k, kargs_name, k.B_M, k.B_N)
    INSTANCE_IMPL = f"""{instance_impl_preamble()}
#include "{traits_header}"
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include <algorithm>
#include <cstdint>
#include "opus_gemm_common.cuh"
#include "gfx950/opus_co_launch_gfx950.cuh"
template <typename D_C>
void
{k.name}{_A4W4_PARAMS}
{{{kargs_code}
    AITER_CHECK(splitK <= 1, "{k.name} does not split K (splitK=", splitK, ")");{nob_check}
    const int64_t tiles64 = (int64_t)((M + {k.B_M} - 1) / {k.B_M}) * ((N + {k.B_N} - 1) / {k.B_N}) * batch;
    AITER_CHECK(tiles64 <= INT32_MAX, "{k.name}: ", tiles64, " tiles exceed int32 (M=", M, " N=", N, " batch=", batch, ")");
    const int tiles = (int)tiles64;
    const int grid_x = {grid};
    kargs.grid_blocks = grid_x;
    static AiterAsmKernelFast& kernel = opus_gfx950_co::co_kernel("{k.name}", "{k.name}.co", "{A4W4_CO_DIR}");
    opus_co_launch_gfx950<{A4W4_KARGS_BYTES}>(kernel, dim3(grid_x), dim3({k.BLOCK_SIZE}), kargs, stream);
}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    _record_a4w4_host(cg, k)


def gen_a4w4_small_instance(
    cg,
    k,
    traits_header,
    pipeline_header,
    kernel_func,
    traits_name,
    kargs_name,
    instance_impl_preamble,
    **_unused,
):
    """Launcher + device instantiation of one small-tile a4w4 kid (JIT-built).

    splitK = S > 1: the blocks write fp32 partial tiles, splitk_reduce_kernel
    (splitk_reduce_gfx950.cuh) sums them into Y. Caller-owned fp32 workspace:
    [256 B: opus_splitk_ws_handle][S][batch][padded_M][padded_N] partials; the
    handle the kernel reads the partials pointer from is written in stream order.
    """
    from opus_gemm_common import A4W4_SMALL_CFG_OF

    bm, bn, d, ks = A4W4_SMALL_CFG_OF[k.name]
    traits = f"{traits_name}<{bm}, {bn}, {d}, {ks}>"
    kargs_code = _a4w4_kargs(k, kargs_name, bm, bn)
    INSTANCE_IMPL = f"""{instance_impl_preamble()}
#ifdef OPUS_FUSED_HOST_TU
#include "{traits_header}"
template<class Traits>
__global__ __launch_bounds__(256, 1) void {kernel_func}({kargs_name} kargs);
#else
#include "{pipeline_header}"
#endif
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include "opus_gemm_common.cuh"
#include <cstdint>
template <typename D_C>
void
{k.name}{_A4W4_PARAMS}
{{{kargs_code}
    const int S = splitK < 1 ? 1 : splitK;
    AITER_CHECK(K / {k.B_K} >= S, "{k.name}: K / {k.B_K} must be >= splitK (K=", K, " splitK=", S, ")");
    kargs.split_k = S;
    const int tm = (M + {bm} - 1) / {bm}, tn = (N + {bn} - 1) / {bn};
    // grid = (tn, tm, batch * S): y and z within hipDeviceProp_t::maxGridSize.
    AITER_CHECK(tm <= 65536 && (int64_t)batch * S <= 65536,
                "{k.name}: launch grid needs ceil(M / {bm}) <= 65536 and batch * splitK <= 65536 (M=",
                M, " batch=", batch, " splitK=", S, ")");
    if (S == 1) {{
        {kernel_func}<{traits}><<<dim3(tn, tm, batch), dim3(256), 0, stream>>>(kargs);
        return;
    }}
    AITER_CHECK(workspace.has_value(), "{k.name}: splitK > 1 requires a workspace");
    // splitk_reduce_kernel runs one grid.y block per output row.
    AITER_CHECK((int64_t)batch * M <= 65535,
                "{k.name}: split-K reduce requires batch * M <= 65535 (M=", M, " batch=", batch, ")");
    const int padded_m = tm * {bm}, padded_n = tn * {bn};
    const size_t partial_numel = (size_t)S * batch * padded_m * padded_n;
    // splitk_reduce_kernel addresses the partials (and, smaller, Y) through 32-bit
    // buffer ranges and int element indices.
    AITER_CHECK(partial_numel * sizeof(float) <= UINT32_MAX,
                "{k.name}: splitK=", S, " needs ", partial_numel * sizeof(float),
                " bytes of fp32 partials, over the 4 GiB the split-K reduce kernel addresses");
    char* ws = static_cast<char*>(opus_validate_workspace(
        workspace.value(), XQ, AITER_DTYPE_fp32, 64 + partial_numel, 256, "{k.name}"));
    // opus_splitk_ws_handle::ptr (the kernel does not read .bytes), as two dword
    // memsets so the write is stream-ordered and graph-capturable.
    const uint64_t partials = reinterpret_cast<uintptr_t>(ws + 256);
    HIP_CALL(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(ws),
                               static_cast<int>(static_cast<uint32_t>(partials)), 1, stream));
    HIP_CALL(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(ws + 4),
                               static_cast<int>(static_cast<uint32_t>(partials >> 32)), 1, stream));
    kargs.ws_handle = reinterpret_cast<const opus_splitk_ws_handle*>(ws);
    {kernel_func}<{traits}><<<dim3(tn, tm, batch * S), dim3(256), 0, stream>>>(kargs);
    splitk_reduce_kernel<16, 64, __bf16, false, __bf16, true>
        <<<dim3((N + 1023) / 1024, batch * M), dim3(64), 0, stream>>>(
            ws + 256, reinterpret_cast<__bf16*>(Y.data_ptr()), S, M, N, batch,
            padded_m, padded_n, nullptr, 0);
}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    _record_a4w4_host(cg, k)
    for CDtype in k.output_dtypes:
        cg._device_instantiations.append(
            {
                "kid_name": k.name,
                "dtype": CDtype,
                "device_decl": f"template __global__ void {kernel_func}<{traits}>({kargs_name});\n",
                # splitK > 1 launches the shared gfx950 reduce kernel (splitk_reduce TU).
                "splitk_reduce_arch": "gfx950",
            }
        )


# ---------- a4w4 (MXFP4 x MXFP4 NT, 1x32 e8m0 scales), layout="bpreshuffle" ----------
# Inputs as aiter gemm_a4w4(bpreshuffle=True): XQ [batch, M, K/2] fp4x2
# row-major, WQ [batch, N, K/2] fp4x2 in shuffle_weight(w, layout=(16, 16)),
# x_scale / w_scale e8m0 in the e8m0_shuffle layout (2D [batch * rows, cols] or
# 3D [batch, rows, cols]; rows >= M / N padded to 32, cols = K/32 padded to 8),
# Y [batch, M, N] bf16 or fp16 (the launcher's D_C). opus_gemm_a4w4_bpreshuffle_launch
# (opus_gemm.cu) checks the shapes.

_A4W4_BPRESHUFFLE_HOST_EXTRA = (
    ",\n    aiter_tensor_t &x_scale,\n    aiter_tensor_t &w_scale,"
    "\n    std::optional<aiter_tensor_t> workspace,\n    int splitK"
)

_A4W4_BPRESHUFFLE_SIGNATURE = """template <typename D_C>
void
{name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int splitK)"""

# Shape and scale geometry shared by both a4w4 launchers.
_A4W4_BPRESHUFFLE_KARGS = """
    static_assert(std::is_same<D_C, bf16_t>::value || std::is_same<D_C, fp16_t>::value,
                  "a4w4 bpreshuffle writes bf16 or fp16");
    // opus_gemm_a4w4_bpreshuffle_launch bounds batch / M / N / K and the scale rows to int.
    const int batch = XQ.size(0);
    const int M = XQ.size(1);
    const int K = XQ.size(2) * 2;  // fp4x2: two elements per byte
    const int N = WQ.size(1);
    const int sf_cols_a = x_scale.size(-1), sf_cols_b = w_scale.size(-1);
    const int sf_rows_a = x_scale.dim() == 3 ? x_scale.size(1) : x_scale.size(0) / batch;
    const int sf_rows_b = w_scale.dim() == 3 ? w_scale.size(1) : w_scale.size(0) / batch;
    // The kernel binds one tile of A / B / C to a buffer descriptor with a 32-bit
    // byte range and indexes it with int offsets over the full tile.
    AITER_CHECK((int64_t){tile_max} * (K / 2) <= INT32_MAX && (int64_t)2 * {bm} * N <= INT32_MAX,
                "{name}: one {bm}x{bn} tile of the operands is over the 2 GiB buffer range the kernel "
                "addresses (needs {tile_max} * K / 2 <= ", INT32_MAX, " and 2 * {bm} * N <= ", INT32_MAX,
                ", got N=", N, " K=", K, ")");

    {kargs_name} kargs{{}};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.ptr_sfa = x_scale.data_ptr();
    kargs.ptr_sfb = w_scale.data_ptr();
    kargs.m = M;
    kargs.n = N;
    kargs.k = K;
    kargs.batch = batch;
    kargs.stride_a = K / 2;  // bytes
    kargs.stride_b = K / 2;  // bytes (shuffle_weight keeps the row-major row stride)
    kargs.stride_c = N;
    kargs.stride_a_batch = static_cast<long long>(M) * (K / 2);
    kargs.stride_b_batch = static_cast<long long>(N) * (K / 2);
    kargs.stride_c_batch = static_cast<long long>(M) * N;
    kargs.stride_sfa = 32 * sf_cols_a;  // bytes of one 32-row e8m0_shuffle block
    kargs.stride_sfb = 32 * sf_cols_b;
    kargs.stride_sfa_batch = static_cast<long long>(sf_rows_a) * sf_cols_a;
    kargs.stride_sfb_batch = static_cast<long long>(sf_rows_b) * sf_cols_b;
    auto stream = aiter::getCurrentHIPStream();"""


def _a4w4_bpreshuffle_kargs(k, kargs_name, bm, bn):
    return _A4W4_BPRESHUFFLE_KARGS.format(
        kargs_name=kargs_name, name=k.name, bm=bm, bn=bn, tile_max=max(bm, bn)
    )


# splitk_reduce_kernel indexes the workspace with 32-bit element offsets and a 32-bit byte range,
# and runs one output row per grid.y block (HIP caps grid.y at 65535).
# D_Y: the launcher's D_C as splitk_reduce_kernel is instantiated for it (bf16: __bf16).
_A4W4_BPRESHUFFLE_REDUCE_DOUT = (
    "using D_Y = std::conditional_t<std::is_same<D_C, fp16_t>::value, fp16_t, __bf16>;"
)
_A4W4_BPRESHUFFLE_REDUCE_LIMIT = """        AITER_CHECK({numel} <= UINT32_MAX / sizeof(float), "{name}: split-K workspace of ", {numel},
                    " fp32 elements exceeds the reduce kernel's 4 GiB range; use a smaller splitK");
        AITER_CHECK((int64_t)batch * M <= 65535,
                    "{name}: split-K reduce requires batch * M <= 65535 (M=", M, " batch=", batch, ")");"""


def _record_a4w4_bpreshuffle_host(cg, k, uses_splitk_reduce=False):
    for CDtype in k.output_dtypes:
        cg._host_instantiations.append(
            {
                "kid_name": k.name,
                "dtype": CDtype,
                "uses_splitk_reduce": uses_splitk_reduce,
                "host_decl": (
                    f"template void\n{k.name}<{CDtype}>(\n    aiter_tensor_t &XQ,\n"
                    f"    aiter_tensor_t &WQ,\n    aiter_tensor_t &Y{_A4W4_BPRESHUFFLE_HOST_EXTRA});\n"
                ),
            }
        )


def gen_a4w4_bpreshuffle_co_instance(
    cg, k, traits_header, kargs_name, instance_impl_preamble, **_unused
):
    """Host launcher of one pre-compiled a4w4 kid.

    The device code is gen_co/gfx950/a4w4_bpreshuffle/<k.name>.co (build_co.py --arch gfx950),
    <k.name>_fp16.co for fp16 output, loaded at runtime by opus_co_launch_gfx950.cuh; no device TU.
    Split-K (variant "sk"): splitK = S segments of K, resolved by the caller
    (aiter/ops/opus/gemm_op_a4w4.py); S > 1: the blocks write fp32 partials to a
    caller-owned workspace of opus_mxfp4_bpreshuffle_sk_ws_numel() elements and
    splitk_reduce_kernel (splitk_reduce_gfx950.cuh) sums them into Y.
    """
    from opus_gemm_common import (
        A4W4_BPRESHUFFLE_CO_DIR,
        A4W4_BPRESHUFFLE_CO_MODE,
        A4W4_BPRESHUFFLE_FP16_SUFFIX,
    )

    A4W4_BPRESHUFFLE_KARGS_BYTES = (
        136  # sizeof(opus_gemm_mxfp4_bpreshuffle_kargs_gfx950), as build_co.py checks
    )

    variant = k.co_variant
    mode = A4W4_BPRESHUFFLE_CO_MODE[variant]
    if mode == 2:
        mode_code = f"""const int S = splitK < 1 ? 1 : splitK;
    // S <= K / {k.B_K} first: S * {k.B_K} below stays within K.
    AITER_CHECK(K / {k.B_K} >= S, "{k.name}: K / {k.B_K} must be >= splitK (K=", K, " splitK=", S, ")");
    AITER_CHECK(K % (S * {k.B_K}) == 0, "{k.name}: K=", K, " is not a multiple of splitK * {k.B_K} (splitK=", S, ")");
    kargs.split_k = S;
    AITER_CHECK(tiles64 * S <= INT32_MAX, "{k.name}: ", tiles64 * S, " blocks exceed int32 (M=", M, " N=", N,
                " batch=", batch, " splitK=", S, ")");
    grid_x = tiles * S;
    if (S > 1) {{
        AITER_CHECK(workspace.has_value(), "{k.name}: splitK > 1 requires a workspace");
        const size_t ws_numel = opus_mxfp4_bpreshuffle_sk_ws_numel(M, N, batch, S, {k.B_M}, {k.B_N});
{_A4W4_BPRESHUFFLE_REDUCE_LIMIT.format(name=k.name, numel="ws_numel")}
        kargs.ptr_ws = opus_validate_workspace(workspace.value(), XQ, AITER_DTYPE_fp32, ws_numel, 256, "{k.name}");
    }}"""
        reduce_code = f"""
    {_A4W4_BPRESHUFFLE_REDUCE_DOUT}
    if (kargs.split_k > 1)
        splitk_reduce_kernel<16, 64, D_Y, false, D_Y, true>
            <<<dim3((N + 1023) / 1024, batch * M), dim3(64), 0, stream>>>(
                kargs.ptr_ws, reinterpret_cast<D_Y*>(Y.data_ptr()), kargs.split_k, M, N, batch,
                (M + {k.B_M} - 1) / {k.B_M} * {k.B_M}, (N + {k.B_N} - 1) / {k.B_N} * {k.B_N}, nullptr, 0);"""
    else:
        reduce_code = ""
        mode_code = f"""AITER_CHECK(splitK <= 1, "{k.name} does not split K (splitK=", splitK, ")");"""
        if mode == 0:  # persistent: at most one block per CU
            mode_code += "\n    grid_x = tiles < cus ? tiles : cus;"
    kargs_code = _a4w4_bpreshuffle_kargs(k, kargs_name, k.B_M, k.B_N)
    signature = _A4W4_BPRESHUFFLE_SIGNATURE.format(name=k.name)
    INSTANCE_IMPL = f"""{instance_impl_preamble()}
#include "{traits_header}"
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include "opus_gemm_common.cuh"
#include "gfx950/opus_co_launch_gfx950.cuh"
{signature}
{{{kargs_code}
    kargs.stride_b = K / 2;  // row stride of the unshuffled B (bytes)
    const int64_t tiles64 = (int64_t)((M + {k.B_M} - 1) / {k.B_M}) * ((N + {k.B_N} - 1) / {k.B_N}) * batch;
    AITER_CHECK(tiles64 <= INT32_MAX, "{k.name}: ", tiles64, " tiles exceed int32 (M=", M, " N=", N, " batch=", batch, ")");
    const int tiles = (int)tiles64;
    const int cus = (int)get_num_cu_func();
    (void)cus;
    int grid_x = tiles;
    kargs.split_k = 1;
    kargs.ptr_ws = nullptr;
    {mode_code}
    kargs.grid_blocks = grid_x;
    static const std::string image =
        std::is_same<D_C, fp16_t>::value ? "{k.name}{A4W4_BPRESHUFFLE_FP16_SUFFIX}" : "{k.name}";
    static AiterAsmKernelFast& kernel = opus_gfx950_co::co_kernel(image, image + ".co", "{A4W4_BPRESHUFFLE_CO_DIR}");
    opus_co_launch_gfx950<{A4W4_BPRESHUFFLE_KARGS_BYTES}>(kernel, dim3(grid_x), dim3({k.BLOCK_SIZE}), kargs, stream);{reduce_code}
}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    # No device TU of its own: a split-K kid still needs the shared reduce TU.
    _record_a4w4_bpreshuffle_host(cg, k, uses_splitk_reduce=mode == 2)


def gen_a4w4_bpreshuffle_small_instance(
    cg,
    k,
    traits_header,
    pipeline_header,
    kernel_func,
    traits_name,
    kargs_name,
    instance_impl_preamble,
    **_unused,
):
    """Launcher + device instantiation of one small-tile a4w4 kid (JIT-built).

    splitK = S > 1: the blocks write fp32 partial tiles, splitk_reduce_kernel
    (splitk_reduce_gfx950.cuh) sums them into Y. Caller-owned fp32 workspace:
    [256 B: opus_splitk_ws_handle][S][batch][padded_M][padded_N] partials; the
    handle the kernel reads the partials pointer from is written in stream order.
    """
    from opus_gemm_common import A4W4_BPRESHUFFLE_SMALL_CFG_OF

    bm, bn, d, ks = A4W4_BPRESHUFFLE_SMALL_CFG_OF[k.name]
    cfg = f"{bm}, {bn}, {d}, {ks}"
    traits = f"{traits_name}<{cfg}, D_C>"
    kargs_code = _a4w4_bpreshuffle_kargs(k, kargs_name, bm, bn)
    signature = _A4W4_BPRESHUFFLE_SIGNATURE.format(name=k.name)
    INSTANCE_IMPL = f"""{instance_impl_preamble()}
#ifdef OPUS_FUSED_HOST_TU
#include "{traits_header}"
template<class Traits>
__global__ __launch_bounds__(256, 1) void {kernel_func}({kargs_name} kargs);
#else
#include "{pipeline_header}"
#endif
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include "opus_gemm_common.cuh"
#include <cstdint>
{signature}
{{{kargs_code}
    const int S = splitK < 1 ? 1 : splitK;
    AITER_CHECK(K / {k.B_K} >= S, "{k.name}: K / {k.B_K} must be >= splitK (K=", K, " splitK=", S, ")");
    kargs.split_k = S;
    const int tm = (M + {bm} - 1) / {bm}, tn = (N + {bn} - 1) / {bn};
    // grid = (tn, tm, batch * S): y and z within hipDeviceProp_t::maxGridSize.
    AITER_CHECK(tm <= 65536 && (int64_t)batch * S <= 65536,
                "{k.name}: launch grid needs ceil(M / {bm}) <= 65536 and batch * splitK <= 65536 (M=",
                M, " batch=", batch, " splitK=", S, ")");
    // The kernel binds each scale from the tile's first 32-row block to the last
    // block of the matrix, and holds that byte count in an int.
    AITER_CHECK((int64_t)((M + 31) / 32) * kargs.stride_sfa <= INT32_MAX &&
                    (int64_t)((N + 31) / 32) * kargs.stride_sfb <= INT32_MAX,
                "{k.name}: the scales of one tile run to the end of the matrix, over the 2 GiB buffer "
                "range the kernel addresses (needs ceil(M / 32) * K <= ", INT32_MAX,
                " and ceil(N / 32) * K <= ", INT32_MAX, ", got M=", M, " N=", N, " K=", K, ")");
    if (S == 1) {{
        {kernel_func}<{traits}><<<dim3(tn, tm, batch), dim3(256), 0, stream>>>(kargs);
        return;
    }}
    AITER_CHECK(workspace.has_value(), "{k.name}: splitK > 1 requires a workspace");
    const int padded_m = tm * {bm}, padded_n = tn * {bn};
    const size_t partial_numel = (size_t)S * batch * padded_m * padded_n;
{_A4W4_BPRESHUFFLE_REDUCE_LIMIT.format(name=k.name, numel="partial_numel").replace("        ", "    ")}
    char* ws = static_cast<char*>(opus_validate_workspace(
        workspace.value(), XQ, AITER_DTYPE_fp32, 64 + partial_numel, 256, "{k.name}"));
    // opus_splitk_ws_handle::ptr (the kernel does not read .bytes), as two dword
    // memsets so the write is stream-ordered and graph-capturable.
    const uint64_t partials = reinterpret_cast<uintptr_t>(ws + 256);
    HIP_CALL(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(ws),
                               static_cast<int>(static_cast<uint32_t>(partials)), 1, stream));
    HIP_CALL(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(ws + 4),
                               static_cast<int>(static_cast<uint32_t>(partials >> 32)), 1, stream));
    kargs.ws_handle = reinterpret_cast<const opus_splitk_ws_handle*>(ws);
    {kernel_func}<{traits}><<<dim3(tn, tm, batch * S), dim3(256), 0, stream>>>(kargs);
    {_A4W4_BPRESHUFFLE_REDUCE_DOUT}
    splitk_reduce_kernel<16, 64, D_Y, false, D_Y, true>
        <<<dim3((N + 1023) / 1024, batch * M), dim3(64), 0, stream>>>(
            ws + 256, reinterpret_cast<D_Y*>(Y.data_ptr()), S, M, N, batch,
            padded_m, padded_n, nullptr, 0);
}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    _record_a4w4_bpreshuffle_host(cg, k)
    for CDtype in k.output_dtypes:
        cg._device_instantiations.append(
            {
                "kid_name": k.name,
                "dtype": CDtype,
                "device_decl": f"template __global__ void {kernel_func}<{traits_name}<{cfg}, opus::{CDtype}>>({kargs_name});\n",
                # splitK > 1 launches the shared reduce kernel (splitk_reduce TU).
                "uses_splitk_reduce": True,
            }
        )


# Every buffer view of an MXFP8 NT / NN / TT / TN kernel stays below this many bytes
# (VIEW_MAX in the pipeline; the offsets past it reject a load or store).
_MXFP8_VIEW_MAX = 0x7FFFFF00


def _bpreshuffle_arguments(direction=None):
    """Host checks / kargs of a bpreshuffle kernel for an "NT", "NN", "TT" or "TN" layout.

    The first letter is A, the second B (BLAS op): A T = stored [K,M] (M-contiguous),
    B T = stored [N,K] (K-contiguous), B N = stored [K,N] (N-contiguous).

    direction None is the preshuffled-B family (contiguous NT operands, M / N / K
    multiples of the tile). The MXFP8 family passes its direction, NT included, and takes
    any M, N and K >= 1: kg = ceil(K / 128) and ng = ceil(N / 128) are the scale groups.
    An MXFP8 operand may be a view of a wider buffer: the rows of a K-contiguous one any
    pitch >= K apart, the K rows of a [K, M] / [K, N] one any pitch >= M / N apart; Y may
    have rows any pitch >= N apart."""
    if direction is None:
        return """
    AITER_CHECK((XQ.dim() == 2 || XQ.dim() == 3) && WQ.dim() == XQ.dim() && Y.dim() == XQ.dim() &&
                (XQ.dim() == 2 || (XQ.size(0) == 1 && WQ.size(0) == 1 && Y.size(0) == 1)), "requires GEMM batch=1");
    const int64_t m = XQ.size(-2), n = WQ.size(-2), k = XQ.size(-1);
    const int64_t kg = (k + 127) / 128;
    AITER_CHECK(m > 0 && n > 0 && k > 0 && m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX &&
                WQ.size(-1) == k && Y.size(-2) == m && Y.size(-1) == n &&
                XQ.is_contiguous() && WQ.is_contiguous() && Y.is_contiguous(), "matrix layout differs");
    const auto e8m0 = [](const aiter_tensor_t& tensor) {
        return tensor.dtype() == AITER_DTYPE_fp8_e8m0 || tensor.dtype() == AITER_DTYPE_u8;
    };
    AITER_CHECK(e8m0(x_scale) && e8m0(w_scale) && x_scale.dim() == 2 && w_scale.dim() == 2 &&
                x_scale.size(0) == m && x_scale.size(1) == kg &&
                (x_scale.is_contiguous() || (x_scale.stride(0) == 1 && x_scale.stride(1) == m)) &&
                w_scale.size(0) == n / 128 && w_scale.size(1) == kg && w_scale.is_contiguous(), "scale layout differs");
    opus_gemm_blockscale_mxscale_bpreshuffle_kargs_gfx950 args{};
    args.ptr_a = XQ.data_ptr(); args.ptr_b = WQ.data_ptr(); args.ptr_c = Y.data_ptr();
    args.m = m; args.n = n; args.k = k; args.batch = 1;
    args.stride_a = k; args.stride_b = k; args.stride_c = n;
    args.stride_a_batch = m * k; args.stride_b_batch = n * k; args.stride_c_batch = int(uint64_t(m) * n);
    args.ptr_sfa = x_scale.data_ptr(); args.ptr_sfb = w_scale.data_ptr();
    args.stride_sfa = m; args.stride_sfb = kg;
    args.stride_sfa_batch = m * kg; args.stride_sfb_batch = (n / 128) * kg;
"""
    # (row stride, column stride) of the logical [M, K] / [N, K] operand, as checked; a
    # dimension of size 1 has no stride to check.
    a_t, b_t = direction[0] == "T", direction[1] == "N"
    a_check = (
        "(m == 1 || XQ.stride(-2) == 1) && (k == 1 || XQ.stride(-1) >= m)"
        if a_t
        else "(m == 1 || XQ.stride(-2) >= k) && (k == 1 || XQ.stride(-1) == 1)"
    )
    b_check = (
        "(n == 1 || WQ.stride(-2) == 1) && (k == 1 || WQ.stride(-1) >= n)"
        if b_t
        else "(n == 1 || WQ.stride(-2) >= k) && (k == 1 || WQ.stride(-1) == 1)"
    )
    a_expect = "(1, >= m)" if a_t else "(>= k, 1)"
    b_expect = "(1, >= n)" if b_t else "(>= k, 1)"
    stride_a = "(k == 1 ? m : XQ.stride(-1))" if a_t else "(m == 1 ? k : XQ.stride(-2))"
    stride_b = "(k == 1 ? n : WQ.stride(-1))" if b_t else "(n == 1 ? k : WQ.stride(-2))"
    sfb_strides = ("1", "ng") if b_t else ("kg", "1")
    return f"""
    AITER_CHECK((XQ.dim() == 2 || XQ.dim() == 3) && WQ.dim() == XQ.dim() && Y.dim() == XQ.dim() &&
                (XQ.dim() == 2 || (XQ.size(0) == 1 && WQ.size(0) == 1 && Y.size(0) == 1)), "requires GEMM batch=1");
    const int64_t m = XQ.size(-2), n = WQ.size(-2), k = XQ.size(-1);
    const int64_t kg = (k + 127) / 128, ng = (n + 127) / 128;
    AITER_CHECK(m > 0 && n > 0 && k > 0 && m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX &&
                WQ.size(-1) == k && Y.size(-2) == m && Y.size(-1) == n, "matrix shapes differ");
    AITER_CHECK((n == 1 || Y.stride(-1) == 1) && (m == 1 || Y.stride(-2) >= n),
                "Y must have contiguous rows (strides (>= n, 1)); got (", Y.stride(-2), ", ", Y.stride(-1), ")");
    AITER_CHECK({a_check} &&
                {b_check},
                "{direction} CO expects XQ strides {a_expect} and WQ strides {b_expect}; got (",
                XQ.stride(-2), ", ", XQ.stride(-1), ") and (", WQ.stride(-2), ", ", WQ.stride(-1), ")");
    const auto e8m0 = [](const aiter_tensor_t& tensor) {{
        return tensor.dtype() == AITER_DTYPE_fp8_e8m0 || tensor.dtype() == AITER_DTYPE_u8;
    }};
    AITER_CHECK(e8m0(x_scale) && e8m0(w_scale) && x_scale.dim() == 2 && w_scale.dim() == 2 &&
                x_scale.size(0) == m && x_scale.size(1) == kg &&
                (x_scale.is_contiguous() || ((m == 1 || x_scale.stride(0) == 1) && (kg == 1 || x_scale.stride(1) == m))) &&
                w_scale.size(0) == ng && w_scale.size(1) == kg &&
                (ng == 1 || w_scale.stride(0) == {sfb_strides[0]}) && (kg == 1 || w_scale.stride(1) == {sfb_strides[1]}),
                "{direction} CO expects E8M0 scales: x_scale [M, ceil(K/128)] with column-major bytes (contiguous, as per_group_quant_hip(transpose_scale=True) emits, or a strides (1, M) view), w_scale [ceil(N/128), ceil(K/128)] strides ({sfb_strides[0]}, {sfb_strides[1]})");
    opus_gemm_blockscale_mxscale_bpreshuffle_kargs_gfx950 args{{}};
    args.ptr_a = XQ.data_ptr(); args.ptr_b = WQ.data_ptr(); args.ptr_c = Y.data_ptr();
    args.m = m; args.n = n; args.k = k; args.batch = 1;
    const int64_t stride_a = {stride_a}, stride_b = {stride_b};
    const int64_t stride_c = m == 1 ? n : Y.stride(-2);
    AITER_CHECK(stride_a <= INT32_MAX && stride_b <= INT32_MAX && stride_c <= INT32_MAX, "row pitch exceeds 2**31");
    args.stride_a = stride_a; args.stride_b = stride_b; args.stride_c = stride_c;
    args.stride_a_batch = 0; args.stride_b_batch = 0; args.stride_c_batch = 0;
    args.ptr_sfa = x_scale.data_ptr(); args.ptr_sfb = w_scale.data_ptr();
    args.stride_sfa = m; args.stride_sfb = {"ng" if b_t else "kg"};
    args.stride_sfa_batch = m * kg; args.stride_sfb_batch = ng * kg;
"""


_BPRESHUFFLE_HOST_TEMPLATE = """#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
{host_header}
template<typename D_C>
void {name}(aiter_tensor_t& XQ, aiter_tensor_t& WQ,
              aiter_tensor_t& x_scale, aiter_tensor_t& w_scale, aiter_tensor_t& Y{workspace_extra}) {{
    static_assert(std::is_same_v<D_C, opus::bf16_t>);
{arguments}
    {body}
}}
#endif
"""


def gen_mxscale_bpreshuffle_instance(
    cg,
    k,
    instance_impl_preamble,
    instance_impl_host_tu_split,
    make_a8w8_bpreshuffle_host_decl,
    **_unused,
):
    workspace_extra = ""
    split_k = 1
    if k.bpreshuffle_co is not None:
        if any(row["kid_name"] == k.name for row in cg._host_instantiations):
            return
        entry = k.bpreshuffle_co
        symbol = entry["symbol"]
        # any_shape COs (MXFP8 NT / NN / TT / TN) take every M, N and K >= 1: partial
        # tiles are handled by the kernel.
        any_shape = bool(entry.get("any_shape"))
        if any_shape:
            grid_setup = ""
        else:
            grid_setup = f'AITER_CHECK(n % {k.B_N} == 0 && k % {k.B_K} == 0, "shape is unsupported by this CO");\n'
        if entry.get("grid_layout") in ("xcd", "linear"):
            grid_x = (
                "((tiles + 7) / 8) * 8" if entry["grid_layout"] == "xcd" else "tiles"
            )
            grid_setup += (
                f"    const int tiles = ((m + {k.B_M - 1}) / {k.B_M}) * (n / {k.B_N});\n"
                f"    const dim3 grid({grid_x}), block({k.BLOCK_SIZE});\n"
            )
        elif any_shape:
            grid_setup += f"    const dim3 grid((n + {k.B_N - 1}) / {k.B_N}, (m + {k.B_M - 1}) / {k.B_M}), block({k.BLOCK_SIZE});\n"
        else:
            grid_setup += f"    const dim3 grid(n / {k.B_N}, (m + {k.B_M - 1}) / {k.B_M}), block({k.BLOCK_SIZE});\n"
        grid_setup += "    const unsigned dynamic_lds = 0;"
        limit = min(2147483647, k.max_tensor_bytes)
        if any_shape:
            # What the kernel addresses or counts in 32 bits, each at most
            # _MXFP8_VIEW_MAX: the same list as mxfp8_view_extents in
            # opus_gemm_common.py (see there). m, n, k, kg, ng and the pitches are
            # int64_t here.
            direction = mxfp8_direction(entry)
            a_rows = k.B_M if direction[0] == "N" else k.B_K
            b_rows = k.B_N if direction[1] == "T" else k.B_K
            conditions = [
                f"m <= {_MXFP8_VIEW_MAX} && n <= {_MXFP8_VIEW_MAX} && k <= {_MXFP8_VIEW_MAX}",
                f"{a_rows} * stride_a + 256 <= {_MXFP8_VIEW_MAX}",
                f"{b_rows} * stride_b + 256 <= {_MXFP8_VIEW_MAX}",
                f"m * kg <= {_MXFP8_VIEW_MAX}",
                f"ng * kg <= {_MXFP8_VIEW_MAX}",
                f"2 * ({k.B_M - 1} * stride_c + {k.B_N}) <= {_MXFP8_VIEW_MAX}",
                f"((m + {k.B_M - 1}) / {k.B_M}) * ((n + {k.B_N - 1}) / {k.B_N}) <= {_MXFP8_VIEW_MAX}",
            ]
        else:
            conditions = [f"m * k <= {limit}", f"n * k <= {limit}"]
        if not any_shape:
            conditions.append(f"2 * m * n <= {k.max_tensor_bytes}")
        if k.max_k is not None:
            conditions.append(f"k <= {k.max_k}")
        if not any_shape:
            conditions.append(
                f"2 * (((m < {k.B_M} ? m : {k.B_M}) - 1) * n + {k.B_N}) <= {limit}"
            )
        grid_setup += (
            "\n    AITER_CHECK("
            + " && ".join(conditions)
            + ', "CO tensor extent exceeds pipeline limits");'
        )
        image = f'"{entry["image"]}", "gfx950/{entry["image_dir"]}"'
        kernel_select = f'static AiterAsmKernelFast& kernel = opus_gfx950_co::co_kernel("{symbol}", {image});'
        if entry.get("short_symbol"):
            kernel_select = f"""static AiterAsmKernelFast& normal = opus_gfx950_co::co_kernel("{symbol}", {image});
    static AiterAsmKernelFast& short_k = opus_gfx950_co::co_kernel("{entry['short_symbol']}", {image});
    AiterAsmKernelFast& kernel = k <= {entry['short_max_k']} ? short_k : normal;"""
        body = f"""{grid_setup}
    {kernel_select}
    opus_co_launch_gfx950(kernel, grid, block, args, aiter::getCurrentHIPStream(), dynamic_lds);"""
        extra_includes = '#include "gfx950/opus_gemm_traits_a8w8_blockscale_mxscale_bpreshuffle_4wave_pin_agpr_gfx950.cuh"'
        device_source = ""
        header = "gfx950/opus_co_launch_gfx950.cuh"
        host_header = f'#include "{header}"'
    else:
        entry = k.bpreshuffle_entry
        kernel, alias = entry["kernel"], f"{k.name}_Traits"
        dynamic_lds = entry["pipeline"] in ("direct_b", "staged_b")
        split_k = entry.get("split_k", 1)
        if split_k > 1:
            workspace_extra = ",\n    aiter_tensor_t &workspace"
        header = entry["headers"][-1]
        traits_header = entry.get(
            "traits_header", header.replace("_pipeline_", "_traits_", 1)
        )
        checks = [
            "n % 128 == 0",
            f"k % {split_k * k.B_K} == 0",
            f"n % {k.B_N} == 0",
        ]
        if k.max_k is not None:
            checks.append(f"k <= {k.max_k}")
        if dynamic_lds:
            checks.extend((f"m <= {k.max_m}", f"k / {k.B_K} >= {split_k}"))
        checks.append(f"2ULL * (m < {k.B_M} ? m : {k.B_M}) * n <= INT32_MAX")
        if dynamic_lds and entry["pipeline"] == "staged_b":
            checks.append(f"2ULL * {k.B_M} * n <= INT32_MAX")
        input_limit = min(2147483647, k.max_tensor_bytes)
        output_bytes = 4 * split_k if split_k > 1 else 2
        checks.extend(
            (
                f"m * k <= {input_limit}",
                f"n * k <= {input_limit}",
                f"{output_bytes}ULL * m * n <= {k.max_tensor_bytes}",
            )
        )
        shape_check = (
            "AITER_CHECK("
            + " && ".join(checks)
            + ', "shape exceeds this pipeline configuration");'
        )

        grid = (
            "dim3(tiles_n, tiles_m)"
            if entry.get("grid_layout") == "n_m"
            else "dim3(Traits::XCD_ORDER ? (tiles + 7) / 8 * 8 : tiles)"
        )
        abi = "opus_gemm_blockscale_mxscale_bpreshuffle_kargs_gfx950"
        b_pipeline = entry["pipeline"] in ("prefetch_b_vgpr", "prefetch_b_vgpr_overlap")
        threads, lds = "dim3(Traits::BLOCK_SIZE)", "0"
        stream = "aiter::getCurrentHIPStream()"
        condition, grid_setup = None, ""
        if b_pipeline:
            condition = "k <= (Traits::SCALE_COLS < 16 ? Traits::SCALE_COLS : 16) * Traits::GROUP_K"
        if dynamic_lds:
            grid = (
                "dim3(n / Traits::B_N, (m + Traits::B_M - 1) / Traits::B_M, Traits::SPLIT_K)"
                if split_k > 1
                else "dim3(tiles_n, tiles_m)"
            )
            lds = "Traits::lds_bytes(k)"
            stream = "stream"
            condition = "Traits::short_k(k)"
            if entry["pipeline"] == "staged_b":
                lds = "Traits::lds_bytes(k, m)"
                grid_setup = f"""const bool ring8 = Traits::ring8_eligible(m, k);
    const bool short_k = !ring8 && Traits::short_k(k, m);
    const dim3 main_grid = ring8 ? dim3(n / Traits::RING8_BLOCK_N, (m + Traits::RING8_BLOCK_M - 1) / Traits::RING8_BLOCK_M, Traits::SPLIT_K) : {grid};
    const dim3 main_threads(ring8 ? Traits::RING8_BLOCK_SIZE : Traits::BLOCK_SIZE);
    const size_t main_lds = ring8 ? Traits::ring8_lds_bytes(k) : (short_k ? Traits::resident_a_lds_bytes(k, m) : {lds});
    """
                grid = "main_grid"
                threads = "main_threads"
                lds = "main_lds"
                condition = "short_k"
        call = (
            f"{kernel}<{alias}{{mode}}><<<{grid}, {threads}, {lds}, {stream}>>>(args);"
        )
        if condition is None:
            launch = call.format(mode="")
        else:
            launch = f"""{grid_setup}if ({condition})
        {call.format(mode=", true")}
    else
        {call.format(mode=", false")}"""
        params = (
            ", bool ShortK" if dynamic_lds else (", bool Short" if b_pipeline else "")
        )
        modes = (
            (", true", ", false")
            if dynamic_lds
            else ((", false", ", true") if b_pipeline else ("",))
        )
        device_decl = "".join(
            f"template __global__ void {kernel}<{alias}{mode}>({abi});\n"
            for mode in modes
        )
        fwd = ""
        if split_k > 1:
            fwd = "template<int VEC, int BLOCK, class D_OUT, bool HAS_BIAS, class D_BIAS, bool HAS_OOB> __global__ void splitk_reduce_kernel(const void*, D_OUT*, int, int, int, int, int, int, const D_BIAS*, int);"
        host_tu_split = instance_impl_host_tu_split(
            traits_header, entry["headers"], params, kernel, abi, fwd
        )
        device_source = f"""{host_tu_split}
struct {alias} : {entry["traits"]} {{}};
"""
        setup = (
            "auto stream = aiter::getCurrentHIPStream();\n    " if dynamic_lds else ""
        )
        if split_k > 1:
            setup += f"""static_assert(Traits::SPLIT_K > 1);
    const size_t workspace_numel = opus_checked_extent_product(
        {{Traits::SPLIT_K, size_t(m), size_t(n)}}, "{k.name}");
    AITER_CHECK(m * n <= INT32_MAX && workspace_numel <= UINT32_MAX / sizeof(float) && workspace_numel <= {k.max_tensor_bytes} / sizeof(float),
                "split-K workspace exceeds reducer limits");
    args.ptr_c = opus_validate_workspace(
        workspace, Y, AITER_DTYPE_fp32, workspace_numel, 16, "{k.name}");
    """
            launch += """
    const int elements = int(m * n);
    splitk_reduce_kernel<16, 64, __bf16, false, __bf16, false><<<
        dim3((uint64_t(elements) + 1023) / 1024), dim3(64), 0,
        stream>>>(args.ptr_c, reinterpret_cast<__bf16*>(Y.data_ptr()), Traits::SPLIT_K, 1, elements, 1, 1, elements, nullptr, 0);"""
        else:
            setup += f"""const unsigned tiles_m = (m + Traits::B_M - 1) / Traits::B_M;
    const unsigned tiles_n = n / Traits::B_N{", tiles = tiles_m * tiles_n" if not dynamic_lds else ""};
    """

        body = f"""{shape_check}
    using Traits = {alias};
    {setup}{launch}"""
        extra_includes = (
            "" if dynamic_lds and split_k == 1 else '#include "opus_gemm_common.cuh"'
        )
        host_header = ""
    preamble = instance_impl_preamble(
        "\n#include <climits>\n#include <type_traits>\n" + extra_includes
    )
    source = f"{preamble}\n{device_source}" + _BPRESHUFFLE_HOST_TEMPLATE.format(
        host_header=host_header,
        name=k.name,
        workspace_extra=workspace_extra,
        arguments=_bpreshuffle_arguments(mxfp8_direction(k.bpreshuffle_co)),
        body=body,
    )
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), source)
    cg._kid_pipeline_header[k.name] = header
    cg._host_instantiations.append(
        {
            "kid_name": k.name,
            "dtype": "bf16_t",
            "host_decl": make_a8w8_bpreshuffle_host_decl(
                k.name, "bf16_t", workspace_extra
            ),
        }
    )
    if k.bpreshuffle_co is None:
        cg._device_instantiations.append(
            {
                "kid_name": k.name,
                "dtype": "bf16_t",
                "device_decl": device_decl,
                **({"splitk_reduce_arch": "gfx950"} if split_k > 1 else {}),
            }
        )


# ---------- a8w8_mxfp8 / a8w8_mxfp8_bpreshuffle (MXFP8 x MXFP8, 1x32 e8m0) ----------
# XQ / WQ are the logical [batch, M, K] / [batch, N, K] views of the stored
# operands; the launcher picks the layout from their strides (as the gfx950
# a16w16 4-wave launchers do) and runs that layout's image (index A_T * 2 + B_T),
# loaded by opus_co_launch_gfx950.cuh from gen_co/gfx950/<family>/ (112-byte kargs):
#   XQ K-contiguous (K, 1) = A [M, K]; M-contiguous (1, M) = A stored [K, M] (T).
#   WQ K-contiguous (K, 1) = B [N, K]; N-contiguous (1, N) = B stored [K, N].
# a8w8_mxfp8: plain operands, images <name>_<nt|nn|tt|tn>.co.
# a8w8_mxfp8_bpreshuffle: NT only, WQ = shuffle_weight(w, layout=(16, 16)) of
# B [N, K], image <name>.co.
# x_scale / w_scale e8m0 row-major [batch * rows, K/32] (or [batch, rows, K/32])
# and Y [batch, M, N] bf16 in every layout. opus_gemm_a8w8_mxfp8(_bpreshuffle)_launch
# (opus_gemm.cu) checks the shapes.


def gen_a8w8_mxfp8_co_instance(
    cg, k, traits_header, kargs_name, instance_impl_preamble, **_unused
):
    """Host launcher of one pre-compiled a8w8_mxfp8(_bpreshuffle) kid.

    The device code is the kid's layout images (build_co.py --arch gfx950),
    loaded at runtime by opus_co_launch_gfx950.cuh; no device TU.
    Variant "" persistent (grid = min(tiles, CUs)), "np" / "nob" one tile per
    block ("nob": no M/N boundary handling), "sk" split-K: splitK = S segments
    of K, resolved by the caller (aiter/ops/opus/gemm_op_a8w8.py); S > 1 needs a
    caller-owned fp32 workspace [S][batch][padded_M][padded_N] (padded to whole
    tiles) for the partials, which splitk_reduce_kernel sums into Y.
    """
    from opus_gemm_common import (
        A8W8_MXFP8_CO_MODE,
        A8W8_MXFP8_KARGS_BYTES,
        A8W8_MXFP8_LAYOUTS,
        a8w8_mxfp8_co_dir,
        a8w8_mxfp8_co_images,
        a8w8_mxfp8_overlap,
    )

    variant = k.co_variant
    mode = A8W8_MXFP8_CO_MODE[variant]
    # A K that is a multiple of 32 but not of 2 B_K runs on the boundary kids ("np", persistent): the kernel rounds
    # its K tiles up to a pair and the caller zeroes the scales of the 1x32 groups past K (see below). "nob" has no
    # buffer ranges and split-K splits whole tile pairs, so those need K % (2 B_K) == 0.
    ragged_ok = variant in ("np", "")
    co_dir = a8w8_mxfp8_co_dir(k)
    symbols = dict(a8w8_mxfp8_co_images(k))
    images = ", ".join(
        f'"{symbols[layout]}"' if layout in symbols else "nullptr"
        for layout in A8W8_MXFP8_LAYOUTS
    )
    # Overlap images (plain "np"): the last M / N tile starts at M - B_M / N - B_N, so only a matrix smaller than a
    # tile keeps the 16-byte alignment of its partial tile.
    overlap = a8w8_mxfp8_overlap(k)
    if variant == "nob":
        align_code = f"""AITER_CHECK(M % {k.B_M} == 0 && N % {k.B_N} == 0,
                "{k.name} needs M % {k.B_M} == 0 and N % {k.B_N} == 0 (M=", M, " N=", N, ")");"""
    else:
        align_code = (
            f"""AITER_CHECK(N % 16 == 0, "{k.name} needs N % 16 == 0 (N=", N, ")");"""
        )
    if ragged_ok:
        # The kernel runs ceil(K / {2 * k.B_K}) * 2 K tiles of 4 scale groups each. The groups past K / 32 multiply
        # whatever follows the operands' K bytes (the next row, or zero past the buffer range), so their scales must
        # be 0x00 (2^-127 each: the products underflow to 0): scales of a ragged K have every group of those tiles.
        # The kernel and k_groups round such a K up to a K tile pair in int32.
        k_groups_code = f"""AITER_CHECK(K % {2 * k.B_K} == 0 || K <= INT_MAX - {2 * k.B_K - 1},
                "{k.name}: K=", K, " is not a multiple of {2 * k.B_K} and exceeds INT_MAX - {2 * k.B_K - 1}");
    const int k_groups = K % {2 * k.B_K} == 0 ? K / 32 : (K + {2 * k.B_K - 1}) / {2 * k.B_K} * {2 * k.B_K // 32};
    AITER_CHECK(x_scale.size(-1) >= k_groups && w_scale.size(-1) >= k_groups,
                "{k.name}: K=", K, " is not a multiple of {2 * k.B_K}: x_scale / w_scale need ", k_groups,
                " columns, those past ceil(K / 32) = ", (K + 31) / 32, " on 0x00 (got ", x_scale.size(-1), " / ",
                w_scale.size(-1), ")");"""
        k_base_check = f"""AITER_CHECK(K % 32 == 0, "{k.name} needs K % 32 == 0 (K=", K, ")");
    {k_groups_code}"""
    else:
        k_base_check = (
            f"AITER_CHECK(K % {2 * k.B_K} == 0, "
            f'"{k.name} needs K % {2 * k.B_K} == 0 (K=", K, ")");'
        )
    if mode == 2:
        mode_code = f"""const int S = splitK < 1 ? 1 : splitK;
    // S segments of whole K tile pairs: S * {2 * k.B_K} divides K. splitK is any int here (a caller reaches this launcher
    // without the Python planner), so each check computes only what the ones before it bound: K / {2 * k.B_K} bounds S
    // first, which keeps S * {2 * k.B_K} at most K.
    AITER_CHECK(S <= K / {2 * k.B_K}, "{k.name}: splitK=", S, " exceeds K / {2 * k.B_K} = ", K / {2 * k.B_K}, " (K=", K, ")");
    AITER_CHECK(K % (S * {2 * k.B_K}) == 0, "{k.name}: K=", K, " is not a multiple of splitK * {2 * k.B_K} (splitK=", S, ")");
    const int64_t padded_m = tiles_m * {k.B_M}, padded_n = tiles_n * {k.B_N};
    if (S > 1) {{
        AITER_CHECK(workspace.has_value(), "{k.name}: splitK > 1 requires a workspace");
        // splitk_reduce_kernel runs one row per grid.y block.
        AITER_CHECK((int64_t)batch * M <= 65535,
                    "{k.name}: split-K reduce requires batch * M <= 65535 (M=", M, " batch=", batch, ")");
        // splitk_reduce_kernel reads the fp32 partials [S][batch][padded_M][padded_N] through one 32-bit buffer
        // range. One segment's elements are exact in 64 bits (batch * M <= 65535); the limit is divided by S
        // instead of the size multiplied by it.
        const uint64_t ws_segment = (uint64_t)batch * padded_m * padded_n;
        AITER_CHECK(ws_segment <= UINT32_MAX / 4 / (uint64_t)S,
                    "{k.name}: split-K workspace of splitK=", S, " exceeds 4 GiB");
        kargs.ptr_ws = opus_validate_workspace(workspace.value(), XQ, AITER_DTYPE_fp32,
                                               ws_segment * S, 256, "{k.name}");
        check_writes(workspace.value(), ws_segment * S, "workspace");
    }}
    // One block per (tile, K segment). S > 1: the workspace limit above bounds S * tiles * {k.B_M} * {k.B_N} * 4 bytes,
    // so tiles * S is below 2^16.
    kargs.split_k = S;
    const dim3 grid(tiles * S);"""
        reduce_code = """if (S > 1) {
        // fp32 partials [S][batch][padded_M][padded_N] -> Y.
        splitk_reduce_kernel<16, 64, __bf16, false, __bf16, true>
            <<<dim3((N + 1023) / 1024, batch * M), dim3(64), 0, stream>>>(
                kargs.ptr_ws, reinterpret_cast<__bf16*>(Y.data_ptr()), S, M, N, batch,
                padded_m, padded_n, nullptr, 0);
    }"""
    else:
        reduce_code = ""
        mode_code = f"""AITER_CHECK(splitK <= 1, "{k.name} does not split K (splitK=", splitK, ")");"""
        # persistent: at most one block per CU, walking the batch-major tile list
        if mode == 0:
            mode_code += """
    const int cus = (int)get_num_cu_func();
    kargs.grid_blocks = tiles < cus ? tiles : cus;
    const dim3 grid(kargs.grid_blocks);"""
        else:  # one tile per block: (tiles per batch, 1, batch)
            mode_code += f"""
    // grid.z holds the batch: within hipDeviceProp_t::maxGridSize.
    AITER_CHECK(batch <= 65536, "{k.name}: launch grid needs batch <= 65536 (batch=", batch, ")");
    const dim3 grid(tiles / batch, 1, batch);"""
    if overlap:
        # Any M, N >= 8 (one 16-byte C store) and K: the kernel rewrites the 16-byte chunks its copies cannot load
        # whole -- those at K of a row-major operand (K % 32 != 0) and the one that holds M / N in the last K row of an
        # operand stored [K, M] / [K, N] below one tile. When it has such a chunk and the K tile count is odd it runs
        # its zero-scale K tile first, so the scales carry 4 zeroed groups in front (aiter.ops.opus builds them:
        # _a8w8_mxfp8_k_prepend / _a8w8_mxfp8_scale).
        layout_checks = f"""AITER_CHECK(N >= 8, "{k.name} needs N >= 8 (N=", N, ")");"""
        early_checks = f"""AITER_CHECK(M > 0 && N > 0 && K > 0, "{k.name}: M, N and K must be positive");
    {k_groups_code}"""
    else:
        layout_checks = f"""// A / B stored [K, M] / [K, N]: 16-byte rows of M / N.
    AITER_CHECK(!a_t || M % 16 == 0, "{k.name}: A stored [K, M] needs M % 16 == 0 (M=", M, ")");
    AITER_CHECK(!b_t || N % 16 == 0, "{k.name}: B stored [K, N] needs N % 16 == 0 (N=", N, ")");"""
        early_checks = f"{k_base_check}\n    {align_code}"
    INSTANCE_IMPL = f"""{instance_impl_preamble()}
#include "{traits_header}"
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include "opus_gemm_common.cuh"
#include "gfx950/opus_co_launch_gfx950.cuh"
#include <climits>
#include <cstdint>
template <typename D_C>
void
{k.name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int splitK)
{{
    static_assert(std::is_same<D_C, bf16_t>::value, "{k.kernel_tag} writes bf16");
    const int batch = XQ.size(0);
    const int M = XQ.size(1);
    const int K = XQ.size(2);
    const int N = WQ.size(1);
    {early_checks}
    // 32-bit buffer ranges: one C tile (the kernel bases C per tile in 64 bits) stays under 2 GiB.
    // C is bounded on a whole {k.B_M}-row tile whatever M is: the epilogue stores every tile row at
    // r * N + c (+ 2^30 elements for a masked column) and the buffer range drops the rows past M, so
    // that offset must not wrap back into the range.
    AITER_CHECK(2 * ((int64_t)({k.B_M} - 1) * N + {k.B_N}) <= INT32_MAX &&
                    (batch == 1 || (int64_t)M * N <= INT32_MAX),
                "{k.name}: M=", M, " N=", N, " batch=", batch, " exceeds the 32-bit buffer ranges of C");
    // Layout from strides: operand [rows, K] is dense K-contiguous (stored [rows, K]) or dense
    // rows-contiguous (stored [K, rows]); batch strides rows * K (checked only for batch > 1).
    // The stride of a dimension of size 1 says nothing, so one row (or K == 1), which is the same
    // memory either way, is row-major: [1, K] keeps its parent's row stride through contiguous(),
    // and a 16-byte copy of an operand stored [K, 1] spans K rows the kernel does not rewrite.
    auto transposed = [&](const aiter_tensor_t& t, int64_t rows, const char* what) {{
        const bool batch_ok = batch == 1 || t.stride(0) == rows * K;
        if ((K == 1 || t.stride(2) == 1) && (rows == 1 || t.stride(1) == K) && batch_ok) return false;
        AITER_CHECK(t.stride(1) == 1 && t.stride(2) == rows && batch_ok, "{k.name}: ", what,
                    " must be dense K-contiguous (strides (", K, ", 1)) or dense ", rows,
                    "-row-contiguous (strides (1, ", rows, ")); got strides (", t.stride(0), ", ",
                    t.stride(1), ", ", t.stride(2), ")");
        return true;
    }};
    const bool a_t = transposed(XQ, M, "XQ");
    const bool b_t = transposed(WQ, N, "WQ");
    // Images by layout index A_T * 2 + B_T (nt, nn, tt, tn; nullptr: not built for this family).
    static const char* const kImages[4] = {{{images}}};
    const int layout = (a_t ? 2 : 0) + (b_t ? 1 : 0);
    AITER_CHECK(kImages[layout] != nullptr, "{k.name}: takes K-contiguous XQ / WQ only (NT)");
    {layout_checks}
    // A / B are based in 64 bits per tile (row-major [rows, K], the shuffled B too: per tile of rows; stored
    // [K, rows]: per K tile), so an operand may exceed 4 GiB and only one tile of it -- {k.B_M} / {k.B_N} rows of K, or
    // {k.B_K} k rows of M / N -- and its e8m0 scales (64-bit base per tile, 32-bit offsets) are bounded. The scales are bounded
    // on their own row stride (sf_stride): it is wider than ceil(K / 32) for a ragged K or a wider scale tensor.
    // batch > 1: the 32-bit batch strides keep the whole operand under 2 GiB.
    auto operand_fits = [&](bool t, int64_t rows, int64_t tile_rows, int64_t sf_stride) {{
        if (rows * sf_stride * batch > INT32_MAX) return false;
        if (batch > 1) return rows * K * batch <= INT32_MAX;
        return (t ? ({k.B_K} + 1) * rows : tile_rows * K) <= INT32_MAX;
    }};
    AITER_CHECK(operand_fits(a_t, M, {k.B_M}, x_scale.size(-1)), "{k.name}: A M=", M, " K=", K, " batch=", batch,
                " exceeds the 32-bit buffer ranges");
    AITER_CHECK(operand_fits(b_t, N, {k.B_N}, w_scale.size(-1)), "{k.name}: B N=", N, " K=", K, " batch=", batch,
                " exceeds the 32-bit buffer ranges");
    const int64_t tiles_m = ((int64_t)M + {k.B_M} - 1) / {k.B_M};
    const int64_t tiles_n = ((int64_t)N + {k.B_N} - 1) / {k.B_N};
    const int64_t tiles64 = tiles_m * tiles_n * batch;
    AITER_CHECK(tiles64 <= INT32_MAX, "{k.name}: ", tiles64, " tiles exceed int32 (M=", M, " N=", N, " batch=", batch, ")");
    const int tiles = (int)tiles64;
    // All views are dense (including transposes). data_ptr includes the view offset;
    // compare unsigned distances, not unrelated pointers or potentially wrapping ends.
    auto check_writes = [&](const aiter_tensor_t& dst, size_t count, const char* name) {{
        const auto start = reinterpret_cast<std::uintptr_t>(dst.data_ptr());
        const size_t bytes = count * dst.element_size();
        auto check = [&](const aiter_tensor_t& src, const char* other) {{
            const auto p = reinterpret_cast<std::uintptr_t>(src.data_ptr());
            const size_t n = src.numel() * src.element_size();
            AITER_CHECK(start <= p ? p - start >= bytes : start - p >= n,
                        "{k.name}: ", name, " must not overlap ", other);
        }};
        check(XQ, "XQ");
        check(WQ, "WQ");
        check(x_scale, "x_scale");
        check(w_scale, "w_scale");
        if (&dst != &Y) check(Y, "Y");
    }};
    check_writes(Y, Y.numel(), "Y");
    static AiterAsmKernelFast* kKernels[4] = {{}};   // loaded on first use (the module cache is thread-safe)
    static std::once_flag kLoaded[4];                // once per layout, whichever host thread launches it first
    std::call_once(kLoaded[layout], [&] {{
        kKernels[layout] = &opus_gfx950_co::co_kernel(kImages[layout], std::string(kImages[layout]) + ".co", "gfx950/{co_dir}");
    }});

    {kargs_name} kargs{{}};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.ptr_sfa = x_scale.data_ptr();
    kargs.ptr_sfb = w_scale.data_ptr();
    kargs.m = M;
    kargs.n = N;
    kargs.k = K;
    kargs.batch = batch;
    kargs.stride_a = a_t ? M : K;  // row stride of the stored A (bytes)
    kargs.stride_b = b_t ? N : K;  // row stride of the stored B (bpreshuffle: of B [N, K] before the shuffle)
    kargs.stride_c = N;
    // batch == 1: the batch strides are unused (batch_id is 0), and M * K / N * K / M * N may exceed int.
    kargs.stride_a_batch = batch == 1 ? 0 : M * K;
    kargs.stride_b_batch = batch == 1 ? 0 : N * K;
    kargs.stride_c_batch = batch == 1 ? 0 : M * N;
    // Row-major e8m0 scales; the row stride is the scale's own width (K / 32, or more for a ragged K, see above).
    kargs.stride_sfa = (int)x_scale.size(-1);
    kargs.stride_sfb = (int)w_scale.size(-1);
    kargs.stride_sfa_batch = batch == 1 ? 0 : M * (int)x_scale.size(-1);
    kargs.stride_sfb_batch = batch == 1 ? 0 : N * (int)w_scale.size(-1);
    kargs.grid_blocks = tiles;
    kargs.split_k = 1;
    auto stream = aiter::getCurrentHIPStream();
    {mode_code}
    opus_co_launch_gfx950<{A8W8_MXFP8_KARGS_BYTES}>(*kKernels[layout], grid, dim3({k.BLOCK_SIZE}), kargs, stream);
    {reduce_code}
}}
#endif // launcher only on regular host pass
"""
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), INSTANCE_IMPL)
    # Same host signature as the a4w4 bpreshuffle kids; split-K needs the reduce TU.
    _record_a4w4_bpreshuffle_host(cg, k, uses_splitk_reduce=mode == 2)


# ---------- Self-register at import time ----------
# ---------------- gfx950 a16w16 4-wave (pre-built .co) ----------------

_A16W16_4WAVE_LAUNCHER = r"""// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated. Do not edit. See codegen/gen_instances_gfx950.py:gen_a16w16_4wave_instance.
// Pre-built gfx950 4-wave kid: host launcher only; the device images are
// @NAME@_<image>.co (gen_co/build_co.py --arch gfx950 --family a16w16).
#pragma once
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include "aiter_tensor.h"
#include "aiter_stream.h"
#include "opus_gemm_common.cuh"
#include <algorithm>
#include <climits>
#include <optional>
#endif
#include "@TRAITS_HEADER@"

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include "gfx950/opus_co_launch_gfx950.cuh"

template <typename D_C>
void
@NAME@(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,@WS_PARAM@
    std::optional<aiter_tensor_t> bias,
    int splitK)
{
    static_assert(@HOST_DTYPE_OK@,
        "@NAME@: wrong launch specialization");
    constexpr int B_M = @B_M@;
    constexpr int B_N = @B_N@;
    constexpr int B_K = 64;
    constexpr int BLOCK_SIZE = 256;

    AITER_CHECK(XQ.dim() == 3 && WQ.dim() == 3 && Y.dim() == 3,
        "@NAME@: XQ/WQ/Y must be 3D [batch,M,K] / [batch,N,K] / [batch,M,N]");
    const int64_t batch = XQ.size(0), M = XQ.size(1), K = XQ.size(2), N = WQ.size(1);
    AITER_CHECK(WQ.size(0) == batch && WQ.size(2) == K && Y.size(0) == batch
                    && Y.size(1) == M && Y.size(2) == N,
        "@NAME@: shapes must be XQ [batch,M,K], WQ [batch,N,K], Y [batch,M,N]");
    AITER_CHECK(XQ.dtype() == AITER_DTYPE_bf16 && WQ.dtype() == AITER_DTYPE_bf16,
        "@NAME@: XQ/WQ must be bf16");
    AITER_CHECK(Y.dtype() == @Y_DTYPE@,
        "@NAME@: Y must be ", AiterDtype_to_str(@Y_DTYPE@), ", got ", AiterDtype_to_str(Y.dtype()));
    AITER_CHECK(batch >= 1 && M >= 1 && N >= 1 && K >= 1, "M, N, K and batch must be >= 1");
    // The kernel walks ceil(K / B_K) K tiles, at least 2, and cuts the last one at K.
    const int64_t k_tiles = std::max<int64_t>(2, (K + B_K - 1) / B_K);

    // Layout from strides: operand [rows, K] is K-contiguous (stored [rows, K], row pitch
    // stride(1)) or rows-contiguous (stored [K, rows], row pitch stride(2)). The kernel reads
    // the operands as stored: any M / N / K, any row pitch, any base address.
    auto layout_of = [&](const aiter_tensor_t& t, int64_t rows, const char* what,
                         bool& transposed, int64_t& ld) {
        // One row is stored [1, K] and [K, 1] alike: [K, 1] (row pitch 1) for the fp32 image,
        // which reads [K, rows] operands only.
        if (rows == 1 && t.stride(2) == 1 && std::is_same<D_C, fp32_t>::value) {
            transposed = true;
            ld = 1;
        } else if (t.stride(2) == 1 && (rows == 1 || t.stride(1) >= K)) {
            transposed = false;
            // one row: its stride is the leading dimension when it holds the row (a padded
            // buffer), else the row is all there is
            ld = (rows == 1 && t.stride(1) < K) ? K : t.stride(1);
        } else if (t.stride(1) == 1 && t.stride(2) >= rows) {
            transposed = true;
            ld = t.stride(2);
        } else {
            AITER_CHECK(false, "@NAME@: ", what, " must be K-contiguous (stride(2)==1, stride(1)>=K) "
                "or ", what == std::string("XQ") ? "M" : "N", "-contiguous (stride(1)==1, stride(2)>=",
                rows, "); got strides (", t.stride(0), ", ", t.stride(1), ", ", t.stride(2), ")");
        }
        const int64_t batch_stride = batch == 1 ? 0 : t.stride(0);
        AITER_CHECK(batch_stride >= 0, "@NAME@: ", what, " batch stride must not be negative");
        // The kernel copies 4 bytes at a time. With an odd number of contiguous elements per
        // row (rows stored [K, rows], K stored [rows, K]) the copy holding the operand's last
        // element takes the 2 bytes after it too (never used). They are in the page of the last
        // element unless the operand ends on a page boundary; then the device allocation it
        // lies in has to go on past it.
        const int64_t last = transposed ? (K - 1) * ld + rows : (rows - 1) * ld + K;
        const uintptr_t end = reinterpret_cast<uintptr_t>(t.data_ptr())
            + static_cast<uintptr_t>(((batch - 1) * batch_stride + last) * 2);
        if ((transposed ? rows : K) % 2 != 0 && end % 4096 == 0) {
            hipDeviceptr_t base = nullptr;
            size_t bytes = 0;
            const bool mapped = hipMemGetAddressRange(&base, &bytes, t.data_ptr()) == hipSuccess
                && end < reinterpret_cast<uintptr_t>(base) + bytes;
            AITER_CHECK(mapped, "@NAME@: ", what, " with an odd ",
                transposed ? "row count" : "K", " ends on a page boundary at the end of its "
                "allocation; the kernel would read 2 bytes into the next page");
        }
        // Offsets the kernel forms: to the end of the last K tile of a [K, rows] operand, one K
        // tile past the last row of a [rows, K] operand (past the operand: zeros).
        const int64_t span = transposed ? k_tiles * B_K * ld : rows * ld + B_K;
        AITER_CHECK(span * 2 <= INT_MAX && (batch - 1) * batch_stride * 2 <= INT_MAX,
            "@NAME@: ", what, " exceeds the kernel's 32-bit byte offsets");
        return batch_stride;
    };
    bool a_t = false, b_t = false;
    int64_t lda = 0, ldb = 0;
    const int64_t stride_a_batch = layout_of(XQ, M, "XQ", a_t, lda);
    const int64_t stride_b_batch = layout_of(WQ, N, "WQ", b_t, ldb);
    AITER_CHECK(Y.stride(2) == 1 && Y.stride(1) == N && (batch == 1 || Y.stride(0) == M * N),
        "@NAME@: Y must be contiguous [batch,M,N]");
    // One batch of Y is a single descriptor whose masked columns are stored at byte offset 2^31,
    // so it has to stay below 2^31 bytes; batch offsets are 32-bit element counts.
    AITER_CHECK(M * N * @Y_BYTES@ <= INT_MAX && batch * M * N <= INT_MAX,
        "@NAME@: Y exceeds the kernel's 32-bit byte offsets");
@BIAS_HOST_VALIDATE@
    const int64_t tiles_m = (M + B_M - 1) / B_M;
    const int64_t tiles_n = (N + B_N - 1) / B_N;

    opus_gemm_a16w16_4wave_kargs_gfx950 kargs{};
    kargs.ptr_a = XQ.data_ptr();
    kargs.ptr_b = WQ.data_ptr();
    kargs.ptr_c = Y.data_ptr();
    kargs.m = static_cast<int>(M);
    kargs.n = static_cast<int>(N);
    kargs.k = static_cast<int>(K);
    kargs.batch = static_cast<int>(batch);
    kargs.stride_a = static_cast<int>(lda);
    kargs.stride_b = static_cast<int>(ldb);
    kargs.stride_c = static_cast<int>(N);
    kargs.stride_a_batch = static_cast<int>(stride_a_batch);
    kargs.stride_b_batch = static_cast<int>(stride_b_batch);
    kargs.stride_c_batch = static_cast<int>(M * N);
    // Image <symbol>_<layout>; layout index = A_T * 2 + B_T (direct kids: then tn_f32_acc, TN adding into fp32 C).
    static const char* const kImages[@NUM_IMAGES@] = {@IMAGES@};
    const int layout = (a_t ? 2 : 0) + (b_t ? 1 : 0);
    auto stream = aiter::getCurrentHIPStream();
@LAUNCH@
}
#endif
"""

_A16W16_4WAVE_DIRECT_LAUNCH = """
    AITER_CHECK(splitK == 0 || splitK == 1,
        "@NAME@ is the direct (no split-K) launcher; use a16w16_4wave_ws kids for split-K "
        "(got splitK=", splitK, ")");
    // C is stored in 16-byte vectors (per element at the column-N tail): any N, 16-byte aligned Y base.
    AITER_CHECK(reinterpret_cast<uintptr_t>(Y.data_ptr()) % 16 == 0,
        "@NAME@: the direct 4wave kernel needs a 16-byte aligned Y");
    kargs.split_k = 1;
    // fp32 Y: Y += the fp32 sums (no rounding to bf16), every element read and written once. One
    // image, the TN layout of a weight gradient added into an fp32 main_grad.
    constexpr bool Y_FP32 = std::is_same<D_C, fp32_t>::value;
    AITER_CHECK(!Y_FP32 || (a_t && b_t),
        "@NAME@: fp32 Y (accumulated) is built for the TN layout only (XQ stored [K,M], WQ stored [K,N])");
    const int image = Y_FP32 ? @FP32_IMAGE@ : layout;
    AiterAsmKernelFast& kernel = opus_gfx950_co::co_kernel(
        kImages[image], std::string(kImages[image]) + ".co", "@CO_DIR@");
    opus_co_launch_gfx950<@KARGS_BYTES@>(kernel, dim3(static_cast<unsigned>(tiles_m * tiles_n), 1,
                                                  static_cast<unsigned>(batch)),
                                             dim3(BLOCK_SIZE), kargs, stream);"""

_A16W16_4WAVE_WS_LAUNCH = """
    // The reducer runs one grid.y block per output row even with one split.
    AITER_CHECK(batch * M <= @MAX_M@,
        "@NAME@: split-K reduce requires batch * M <= @MAX_M@ (M=", M, ", batch=", batch, ")");
    // Each split needs >= 2 K tiles; mirrored by launch_plan._plan_gfx950_4wave_split_k.
    const int max_split_k = static_cast<int>(k_tiles / 2);
    const int split_k = std::min(std::max(splitK, 1), max_split_k);
    const int64_t padded_m = tiles_m * B_M;
    const int64_t padded_n = tiles_n * B_N;
    const size_t required_numel = opus_checked_extent_product(
        {static_cast<size_t>(split_k), static_cast<size_t>(batch),
         static_cast<size_t>(padded_m), static_cast<size_t>(padded_n)},
        "@NAME@");
    // splitk_reduce_kernel addresses the workspace with one 32-bit buffer resource.
    AITER_CHECK(required_numel * sizeof(float) <= UINT_MAX && padded_m * padded_n <= INT_MAX,
        "@NAME@: fp32 workspace (split_k=", split_k, ") exceeds 4 GiB");
    void* workspace_ptr_ = opus_validate_workspace(
        workspace, XQ, AITER_DTYPE_fp32, required_numel, 16, "@NAME@");
    kargs.ptr_ws = workspace_ptr_;
    kargs.split_k = split_k;
    kargs.stride_ws = static_cast<int>(padded_n);
    kargs.stride_ws_batch = static_cast<int>(padded_m * padded_n);
    AiterAsmKernelFast& kernel = opus_gfx950_co::co_kernel(
        kImages[layout], std::string(kImages[layout]) + ".co", "@CO_DIR@");
    opus_co_launch_gfx950<@KARGS_BYTES@>(kernel, dim3(static_cast<unsigned>(tiles_m * tiles_n * split_k), 1,
                                                  static_cast<unsigned>(batch)),
                                             dim3(BLOCK_SIZE), kargs, stream);

    constexpr int REDUCE_VEC = 16;
    constexpr int REDUCE_BS = 64;
    dim3 grid_reduce(static_cast<unsigned>((N + REDUCE_VEC * REDUCE_BS - 1) / (REDUCE_VEC * REDUCE_BS)),
                     static_cast<unsigned>(batch * M), 1);
    if (bias.has_value()) {
        splitk_reduce_kernel<REDUCE_VEC, REDUCE_BS, __bf16, true, __bf16, true>
            <<<grid_reduce, dim3(REDUCE_BS), 0, stream>>>(
                workspace_ptr_, reinterpret_cast<__bf16*>(Y.data_ptr()), split_k,
                kargs.m, kargs.n, kargs.batch, static_cast<int>(padded_m), static_cast<int>(padded_n),
                reinterpret_cast<const __bf16*>(ptr_bias_), stride_bias_batch_);
    } else {
        splitk_reduce_kernel<REDUCE_VEC, REDUCE_BS, __bf16, false, __bf16, true>
            <<<grid_reduce, dim3(REDUCE_BS), 0, stream>>>(
                workspace_ptr_, reinterpret_cast<__bf16*>(Y.data_ptr()), split_k,
                kargs.m, kargs.n, kargs.batch, static_cast<int>(padded_m), static_cast<int>(padded_n),
                nullptr, 0);
    }"""


def gen_a16w16_4wave_instance(
    cg,
    k,
    traits_header,
    BIAS_HOST_VALIDATE,
    make_host_decl,
    A16W16_LAUNCH_HOST_EXTRA,
    A16W16_WORKSPACE_LAUNCH_HOST_EXTRA,
    **_unused,
):
    """Emit the host launcher of one pre-built gfx950 4-wave kid.

    a16w16_4wave uses the five-argument direct ABI (no bias: use the _ws kids;
    bf16 Y, or fp32 Y += for the TN layout: the tn_f32_acc image),
    a16w16_4wave_ws the workspace ABI (fp32 split-K partials, then the shared
    gfx950 splitk_reduce_kernel adds the bias and writes bf16 Y). No device
    instantiation is emitted: each image is loaded at first use.
    """
    from opus_gemm_common import A16W16_CO_DIR, a16w16_4wave_co_images

    A16W16_KARGS_BYTES = (
        88  # sizeof(opus_gemm_a16w16_4wave_kargs_gfx950), as build_co.py checks
    )

    workspace = k.kernel_tag == "a16w16_4wave_ws"
    images = a16w16_4wave_co_images(k)
    # The launcher indexes kImages by layout (A_T * 2 + B_T); the fp32 image of a
    # direct kid follows them.
    names = [image for image, _ in images]
    assert names[:4] == ["nt", "nn", "tt", "tn"], images
    assert names[4:] == ([] if workspace else ["tn_f32_acc"]), images
    if workspace and k.splitk_workspace_dtype != "fp32_t":
        raise ValueError(f"{k.name}: the 4wave workspace kid needs fp32_t storage")

    text = (
        _A16W16_4WAVE_LAUNCHER.replace(
            "@LAUNCH@",
            _A16W16_4WAVE_WS_LAUNCH if workspace else _A16W16_4WAVE_DIRECT_LAUNCH,
        )
        .replace("@WS_PARAM@", "\n    aiter_tensor_t &workspace," if workspace else "")
        .replace(
            "@HOST_DTYPE_OK@",
            (
                "std::is_same<D_C, fp32_t>::value"
                if workspace
                else "(std::is_same<D_C, bf16_t>::value || std::is_same<D_C, fp32_t>::value)"
            ),
        )
        # The workspace launcher is the <fp32_t> specialization and its reduce
        # writes bf16 Y; the direct launcher's D_C is Y's dtype.
        .replace(
            "@Y_DTYPE@",
            (
                "AITER_DTYPE_bf16"
                if workspace
                else "(std::is_same<D_C, fp32_t>::value ? AITER_DTYPE_fp32 : AITER_DTYPE_bf16)"
            ),
        )
        .replace("@Y_BYTES@", "2" if workspace else "static_cast<int64_t>(sizeof(D_C))")
        .replace("@FP32_IMAGE@", str(len(images) - 1))
        .replace("@CO_DIR@", A16W16_CO_DIR)
        .replace("@KARGS_BYTES@", str(A16W16_KARGS_BYTES))
        .replace(
            "@BIAS_HOST_VALIDATE@",
            (
                BIAS_HOST_VALIDATE
                if workspace
                else "    AITER_CHECK(!bias.has_value(),\n"
                '        "@NAME@: bias is not supported on the direct a16w16_4wave kid; "\n'
                '        "use an a16w16_4wave_ws kid (the split-K reduce adds it, split_k 1 included)");'
            ),
        )
        .replace("@NUM_IMAGES@", str(len(images)))
        .replace("@IMAGES@", ", ".join(f'"{symbol}"' for _, symbol in images))
        .replace("@TRAITS_HEADER@", traits_header)
        .replace("@B_M@", str(k.B_M))
        .replace("@B_N@", str(k.B_N))
        .replace("@MAX_M@", str(k.max_m))
        .replace("@NAME@", k.name)
    )
    write_if_changed(os.path.join(cg.impl_path, f"{k.name}.cuh"), text)

    # Host specialization only (the compile bypass that keeps the release JIT
    # toolchain away from the pinned device pipeline). Workspace kids still
    # need the gfx950 reduce TU; gen_instances keys it on the "_splitk_" name.
    for c_dtype in k.output_dtypes:
        cg._host_instantiations.append(
            {
                "kid_name": k.name,
                "dtype": c_dtype,
                "host_decl": make_host_decl(
                    k.name,
                    c_dtype,
                    (
                        A16W16_WORKSPACE_LAUNCH_HOST_EXTRA
                        if workspace
                        else A16W16_LAUNCH_HOST_EXTRA
                    ),
                ),
            }
        )


register_emit(
    "gfx950",
    "a8w8_blockscale_mxscale_gemm_bpreshuffle",
    gen_mxscale_bpreshuffle_instance,
)
# Plain-B MXFP8 NT / NN / TT / TN COs: the same CO launcher, its own family and table.
register_emit("gfx950", "a8w8_blockscale_mxfp8", gen_mxscale_bpreshuffle_instance)
register_emit("gfx950", "a16w16_persistent", gen_persistent_instance)
register_emit("gfx950", "a8w8_scale", gen_scale_instance)
register_emit("gfx950", "a8w8_mxscale", gen_scale_instance)
register_emit("gfx950", "a16w16", gen_noscale_instance_gfx950)
register_emit("gfx950", "a8w8", gen_noscale_instance_gfx950)
register_emit("gfx950", "a16w16_mono_tile", gen_mono_tile_instance)
register_emit("gfx950", "a16w16_flatmm", gen_flatmm_instance)
register_emit("gfx950", "a16w16_flatmm_splitk", gen_flatmm_splitk_instance)
register_emit("gfx950", "a8w8_mxfp8_co", gen_a8w8_mxfp8_co_instance)
register_emit("gfx950", "a8w8_mxfp8_bpreshuffle_co", gen_a8w8_mxfp8_co_instance)
register_emit(
    "gfx950", "a4w4_mxfp4_nt_bpreshuffle_co", gen_a4w4_bpreshuffle_co_instance
)
register_emit(
    "gfx950", "a4w4_mxfp4_nt_bpreshuffle_small", gen_a4w4_bpreshuffle_small_instance
)
register_emit("gfx950", "a16w16_4wave", gen_a16w16_4wave_instance)
register_emit("gfx950", "a16w16_4wave_ws", gen_a16w16_4wave_instance)
register_emit("gfx950", "a4w4_mxfp4_nt_co", gen_a4w4_co_instance)
register_emit("gfx950", "a4w4_mxfp4_nt_small", gen_a4w4_small_instance)


def _register_bmm_emit(kernel_tag, fn, launcher_tile_mult):
    """register_emit + the m_align cross-check for the BMM families.

    `launcher_tile_mult` is the B_M multiple this family's launcher body
    hardcodes in its M guard, or 0 for the bodies that mask a partial M tile and
    emit no M check. Checking it at emit time is what stops the guard and
    OpusGemmInstance.m_align -- which the tuner and the runtime dispatch both
    read -- from drifting apart.
    """

    def emit(cg, k, **kwargs):
        _assert_m_align(k, launcher_tile_mult)
        return fn(cg, k, **kwargs)

    emit.__name__ = fn.__name__
    register_emit("gfx950", kernel_tag, emit)


# _BMM_MXSCALE_SPLITK_LAUNCHER_BODY / _BMM_PIPELINE_LAUNCHER_BODY /
# _BMM_FUSED_LAUNCHER_BODY emit no M check ("No M alignment ..."); minterleave
# guards MI(=2)*B_M, wave4m2 guards LOGICAL_B_M(=2*B_M), the rest guard B_M.
_register_bmm_emit(
    "a8w8_mxscale_bmm_flatmm_splitk", gen_bmm_mxscale_flatmm_splitk_instance, 0
)
# bdirect: bpreshuffle with B skipping LDS (consumers buffer_load their own MFMA
# B fragments); again only the traits alias differs.
_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_bdirect", gen_bmm_mxscale_flatmm_splitk_instance, 0
)
# bdirect_tilen: bdirect forced onto the T_M=1 / T_N=2 consumer grid at B_M > 16,
# which B_M == 16 gets on its own. A separate tag rather than a flag because the
# traits alias emitter passes BLOCK_SIZE..WG_PER_CU only, so the grid has to
# arrive baked into a named traits struct -- the same reason bdirect is a tag.
_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen",
    gen_bmm_mxscale_flatmm_splitk_instance,
    0,
)
# blds: bpreshuffle keeping B's LDS staging, i.e. bdirect's traits with
# B_DIRECT_REG left false. The control the family was missing -- it separates what
# B's layout is worth from what skipping LDS is worth, which the bdirect tag
# changes together.
_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_blds", gen_bmm_mxscale_flatmm_splitk_instance, 0
)
# allwave: blds with no producer waves -- all four stage A and B and all four
# compute, on the 2x2 grid ALL_WAVE derives.
_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_allwave", gen_bmm_mxscale_flatmm_splitk_instance, 0
)
# wave8n4: eight all-compute waves over a 256x256 tile with direct-B, on a 2x4
# grid. 256 MFMA per WG per K tile against the 64 every 4-wave kid here runs; the
# tile only fits because eight waves cut the accumulator to 128 registers each.
# The grid is 2x4 rather than the 4x2 this family started on because it halves
# how many waves read each of B's bytes -- the one thing direct-B cannot share
# through LDS. The 4x2 tag is gone; see kid192 in opus_gemm_common.py.
_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_wave8n4", gen_bmm_mxscale_flatmm_splitk_instance, 0
)
# wavetm1: T_M=1, the far end of the sweep, at the only B_M where it fits -- one
# wave owns all B_M rows, and A stays in registers at 128 but not at 256. WAVES
# follows BLOCK_SIZE, so this tag covers both the 1x8 (512 threads) and 1x4 (256)
# grids, and it holds the fastest kid here.
_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1", gen_bmm_mxscale_flatmm_splitk_instance, 0
)
# wavetm1_blds: the same kernel on traits that stage B through the LDS ring.
_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds",
    gen_bmm_mxscale_flatmm_splitk_instance,
    0,
)
# wave1: one wave per workgroup, every operand global -> registers, no LDS and
# no barrier -- the decode schedule. Shares the split-K launcher, fused tail
# included.
_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_wave1", gen_bmm_mxscale_flatmm_splitk_instance, 0
)
_register_bmm_emit(
    "a8w8_mxscale_bmm_minterleave", gen_bmm_mxscale_minterleave_instance, 2
)
_register_bmm_emit("a8w8_mxscale_bmm_fused", gen_bmm_mxscale_fused_instance, 0)
_register_bmm_emit("a8w8_mxscale_bmm_pipeline", gen_bmm_mxscale_pipeline_instance, 0)
# The kid158 pipeline reading a preshuffled B. Same kernel, tile, wave grid, LDS
# and quadrant schedule as the plain tag -- only the traits alias differs -- so a
# diff against kid158 prices the preshuffle with nothing else moving.
_register_bmm_emit(
    "a8w8_mxscale_bmm_pipeline_bpreshuffle", gen_bmm_mxscale_pipeline_instance, 0
)
_register_bmm_emit("a8w8_mxscale_bmm_mouter", gen_bmm_mxscale_mouter_instance, 1)
_register_bmm_emit(
    "a8w8_mxscale_bmm_mouter_tunable", gen_bmm_mxscale_mouter_tunable_instance, 1
)
_register_bmm_emit("a8w8_mxscale_bmm_wave8n2", gen_bmm_mxscale_wave8n2_instance, 1)
_register_bmm_emit(
    "a8w8_mxscale_bmm_wave4m2_selfload", gen_bmm_mxscale_wave4m2_selfload_instance, 2
)

_register_bmm_emit(
    "a8w8_mxscale_bmm_bpreshuffle_compact", gen_bmm_mxscale_compact_instance, 0
)
_register_bmm_emit("a8w8_mxscale_bmm_compact", gen_bmm_mxscale_compact_instance, 0)
