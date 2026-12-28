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


def _exclude_ops(prebuild_kernels, enable_ck):
    # When CK is disabled, exclude all CK-dependent modules
    if not enable_ck:
        return sorted(core._get_ck_exclude_modules())

    with open(os.path.join(core.this_dir, "optCompilerConfig.json")) as f:
        all_modules = list(json.load(f))
    exclude_ops = []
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


def get_prebuild_args(prebuild_kernels, enable_ck, ck_dir, fixed_d128=None):
    """Return the build arguments of every module to prebuild for GPU_ARCHS.

    ``fixed_d128`` selects the fixed-D128 FMHA modules, by default when
    GPU_ARCHS has gfx942.
    """
    all_args, _ = core.get_args_of_build(
        "all", exclude=_exclude_ops(prebuild_kernels, enable_ck)
    )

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
        names = list(_MHA_VARLEN_PREBUILD)
        if fixed_d128 is None:
            fixed_d128 = "gfx942" in core.get_gfx_list()
        if fixed_d128:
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
        fixed_d128=True,
    )
    one_args = next(a for a in build_args if a["md_name"] == name)
    build_one_module(one_args, prebuild_kernels)


if __name__ == "__main__":
    main(sys.argv[1])
