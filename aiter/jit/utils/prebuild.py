# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Modules that setup.py prebuilds, and how it builds one of them.

``python -m jit.utils.prebuild <module>``, run from the aiter/ directory, builds
one module for GPU_ARCHS into AITER_JIT_DIR. The arch fallback uses it.
"""

import json
import os
import sys

from .. import core
from .mha_recipes import get_mha_varlen_prebuild_variants_by_names
from .moe_recipes import get_moe_ck2stages_prebuild_variants

_MHA_VARLEN_PREBUILD = [
    "mha_varlen_fwd_bf16_nlogits_nbias_mask_nlse_ndropout_nskip_nqscale",
    "mha_varlen_fwd_bf16_nlogits_nbias_nmask_lse_ndropout_nskip_nqscale",
    "mha_varlen_fwd_bf16_nlogits_nbias_mask_lse_ndropout_nskip_nqscale",
    "mha_varlen_fwd_bf16_nlogits_nbias_nmask_nlse_ndropout_nskip_nqscale",
]


# Modules a gfx1250 (gfx12) target cannot compile: their kernels are written for
# gfx9 and use MFMA/XDLOPS, DPP broadcasts, wave64, or gfx950-only builtins.
# A JIT run never reaches them -- it builds only the modules a call actually
# selects -- but a PREBUILD_KERNELS build compiles every module in
# optCompilerConfig.json, so each one fails the build. Verified for gfx1250 and
# gfx1250-strict with ROCm 10.3 (10.3.0a20261203); the comment is the first
# compiler error of each.
GFX1250_UNSUPPORTED_MODULES = (
    "module_chunk_gdr_fwd_h",  # '+wavefrontsize64' cannot be specified on this target
    "module_fused_moe_router",  # dpp_ctrl broadcast: not supported on GFX10+
    "module_fused_norm_rope_attn_rope_cast",  # incomplete type mfma_adaptor_swap_ab
    "module_gemm_a4w4_blockscale",  # CK xdlops pipeline: no operator[] in ck::Tuple<>
    "module_iq2r_moe",  # iq2r_gemm_gfx950.cu: no template named 'mfma' in opus
    "module_moe_ck2stages",  # CK xdlops b_preshuffle pipeline (also its variants)
    "module_moe_mxfp4_aux",  # dpp_ctrl broadcast: not supported on GFX10+
    "module_moe_opus",  # csrc/opus_moe/include/gfx950: static assert
    "module_moe_sorting_opus",  # dpp_ctrl broadcast: not supported on GFX10+
    "module_mqa_topk_bf16_opus",  # dpp_ctrl broadcast: not supported on GFX10+
    "module_topk_plain",  # wave32: static assert '0 >= 2 * opus::get_warp_size()'
    "module_vsa_sparse_attention",  # buffer_load_async_lds needs vmem-to-lds-load-insts
)

# gfx1250-strict (MI450 A0) is gfx1250 minus some WMMA: LLVM's
# FeatureISAVersion12_50_STRICT drops WMMAF4Insts and WMMA16x16x128FP8Insts
# (and Block16ConversionScaleInsts, FP8E5M3Insts). These modules build for
# gfx1250 and only fail for strict. The mha_varlen_fwd entries are not
# optCompilerConfig.json modules but the CK variants PREBUILD_KERNELS=1 adds
# back after _exclude_ops(); only the nskip ones reach the fp8 WMMA.
GFX1250_STRICT_UNSUPPORTED_MODULES = (
    "module_gemm_a8w8_bpreshuffle_cktile",  # wmma_f32_16x16x128_fp8_fp8
    "module_pa_mqa_logits_mxfp4_opus",  # wmma_scale_f32_32x16x128_f4: wmma-f4-insts
    "mha_varlen_fwd_bf16_nlogits_nbias_mask_nlse_ndropout_nskip_nqscale",  # same fp8 WMMA
    "mha_varlen_fwd_bf16_nlogits_nbias_mask_lse_ndropout_nskip_nqscale",  # same fp8 WMMA
    "mha_varlen_fwd_bf16_nlogits_nbias_nmask_lse_ndropout_nskip_nqscale",  # same fp8 WMMA
    "mha_varlen_fwd_bf16_nlogits_nbias_nmask_nlse_ndropout_nskip_nqscale",  # same fp8 WMMA
)


def _arch_exclude_ops():
    """Modules to leave out of a prebuild for the GPU_ARCHS being targeted.

    Only when every target is in the gfx1250 family: a mixed build such as
    GPU_ARCHS="gfx942;gfx1250" still needs these modules for its gfx9 targets,
    and dropping them there would quietly shrink a wheel that builds today.
    GPU_ARCHS, not the running GPU: a prebuild cross-compiles, and in a
    container image there is no device to ask.
    """
    archs = [
        a.strip().split(":")[0] for a in os.environ.get("GPU_ARCHS", "").split(";")
    ]
    archs = [a for a in archs if a]
    if not archs or not all(a in ("gfx1250", "gfx1250-strict") for a in archs):
        return []
    exclude_ops = list(GFX1250_UNSUPPORTED_MODULES)
    if "gfx1250-strict" in archs:
        exclude_ops.extend(GFX1250_STRICT_UNSUPPORTED_MODULES)
    return exclude_ops


def _exclude_ops(prebuild_kernels, enable_ck, all_archs):
    exclude_ops = [] if all_archs else _arch_exclude_ops()

    # When CK is disabled, exclude all CK-dependent modules
    if not enable_ck:
        return exclude_ops + sorted(core._get_ck_exclude_modules())

    with open(os.path.join(core.this_dir, "optCompilerConfig.json")) as f:
        all_modules = list(json.load(f))
    for module in all_modules:
        if prebuild_kernels == 1:
            # Exclude tune modules; for MHA keep only fmha_v3 fwd variants
            if "_tune" in module:
                exclude_ops.append(module)
            if "mha" in module and module not in [
                "module_fmha_v3_fwd",
                "module_fmha_v3_varlen_fwd",
            ]:
                exclude_ops.append(module)
        elif prebuild_kernels == 2:
            # Exclude _bwd and _tune
            if "_bwd" in module or "_tune" in module:
                exclude_ops.append(module)
        elif prebuild_kernels == 3:
            # Keep only module_fmha_v3*
            if not module.startswith("module_fmha_v3"):
                exclude_ops.append(module)
        else:
            # Default behavior: exclude tunes
            if "_tune" in module:
                exclude_ops.append(module)
    return exclude_ops


def _variant_args(base_args, variant):
    return {
        "md_name": variant["md_name"],
        "srcs": base_args["srcs"],
        "flags_extra_cc": base_args["flags_extra_cc"],
        "flags_extra_hip": base_args["flags_extra_hip"],
        "extra_include": base_args["extra_include"],
        "blob_gen_cmd": variant["blob_gen_cmd"],
        "third_party": base_args["third_party"],
    }


def get_prebuild_args(prebuild_kernels, enable_ck, ck_dir, all_archs=False):
    """Return the build arguments of every module to prebuild for GPU_ARCHS.

    ``all_archs`` also returns the modules that GPU_ARCHS would leave out.
    """
    exclude_ops = _exclude_ops(prebuild_kernels, enable_ck, all_archs)
    all_args, _ = core.get_args_of_build("all", exclude=exclude_ops)

    moe_base_args = None
    build_args = []
    for one_args in all_args:
        if one_args["md_name"] == "module_moe_ck2stages":
            moe_base_args = one_args
        else:
            build_args.append(one_args)

    if enable_ck and moe_base_args is not None:
        for variant in get_moe_ck2stages_prebuild_variants(core.AITER_CSRC_DIR):
            build_args.append(_variant_args(moe_base_args, variant))

    if prebuild_kernels == 1 and enable_ck:
        # These variants bypass _exclude_ops(); apply the arch exclusions here.
        names = [n for n in _MHA_VARLEN_PREBUILD if n not in exclude_ops]
        if all_archs or "gfx942" in core.get_gfx_list():
            names += [name + "_fixed_d128" for name in names]
        base_args = core.get_args_of_build("module_mha_varlen_fwd")
        if isinstance(base_args, dict) and base_args.get("srcs"):
            for variant in get_mha_varlen_prebuild_variants_by_names(names, ck_dir):
                build_args.append(_variant_args(base_args, variant))
    return build_args


def build_one_module(one_args, prebuild_kernels):
    define = [f"-DPREBUILD_KERNELS={prebuild_kernels}"]
    core.build_module(
        md_name=one_args["md_name"],
        srcs=one_args["srcs"],
        flags_extra_cc=list(one_args["flags_extra_cc"]) + define,
        flags_extra_hip=list(one_args["flags_extra_hip"]) + define,
        flags_extra_hip_per_source=one_args.get("flags_extra_hip_per_source", {}),
        blob_gen_cmd=one_args["blob_gen_cmd"],
        extra_include=one_args["extra_include"],
        extra_ldflags=one_args.get("extra_ldflags"),
        verbose=False,
        is_python_module=True,
        is_standalone=False,
        torch_exclude=one_args.get("torch_exclude", False),
        third_party=one_args["third_party"],
    )


def main(name):
    prebuild_kernels = int(os.environ["PREBUILD_KERNELS"])
    # The caller chose the module, so do not filter it by this process's archs.
    build_args = get_prebuild_args(
        prebuild_kernels,
        int(os.environ["ENABLE_CK"]),
        os.environ["CK_DIR"],
        all_archs=True,
    )
    one_args = next(a for a in build_args if a["md_name"] == name)
    build_one_module(one_args, prebuild_kernels)


if __name__ == "__main__":
    main(sys.argv[1])
