# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
import argparse
import glob
import json
import os
from pathlib import Path

import pandas as pd
from codegen import gen_instances_gfx942 as _gfx942  # noqa: F401

# Architecture modules register their code emitters at import time.
from codegen import gen_instances_gfx950 as _gfx950  # noqa: F401
from codegen import gen_instances_gfx1250 as _gfx1250  # noqa: F401
from codegen.common import (
    _A16W16_TAGS,
    _GFX942_A16W16_TAGS,
    _NOSPLIT,
    _SPLITK,
    add_aiter_utils_to_sys_path,
    get_arch_map,
    open_if_changed,
    prune_unwritten,
    reset_written_paths,
    write_if_changed,
)
from opus_gemm_a8w8_blockscale_grouped_common import (
    A8W8_BLOCKSCALE_GROUPED_CO_DIR,
    a8w8_blockscale_k_grouped_kids,
    a8w8_blockscale_m_grouped_kids,
)
from opus_gemm_common import (
    A4W4_BPRESHUFFLE_TAGS,
    A4W4_TAGS,
    A8W8_MXFP8_BPRESHUFFLE_TAGS,
    A8W8_MXFP8_TAGS,
    KERNEL_REGISTRY,
    KernelKey,
    OpusGemmInstance,
    a8w8_blockscale_mxfp8_kernels_list,
    a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list,
    a8w8_kernels_list,
    a8w8_scale_kernels_list,
    a16w16_co_kernels_list,
    a16w16_flatmm_kernels_list,
    a16w16_flatmm_splitk_kernels_list,
    a16w16_kernels_list,
    a16w16_mono_tile_kernels_list,
    base_gfx_arch,
    default_compiled_keys,
    get_registry,
    gfx942_a8w8_kernels_list,
    gfx942_nosplit_kernels_list,
    gfx942_splitk_kernels_list,
    gfx1250_4wave_co_kernels_list,
    gfx1250_clusterlaunch_kernels_list,
    gfx1250_kernels_list,
    gfx1250_splitk_fuse_kernels_list,
)
from opus_gemm_grouped_common import (
    A4W4_GROUPED_CO_DIR,
    A16W16_GROUPED_CO_DIR,
    a4w4_k_grouped_kids,
    a16w16_k_grouped_kids,
    a16w16_m_grouped_kids,
)


def _registry_arch(gfx: str) -> str:
    """Kernel-family name used for every target this script returns.

    gfx1250-strict (MI450 A0) shares the gfx1250 kernel family, as in
    chip_info._detect_native. The targets feed only the registry lookups, the
    route selection, KernelKey/compiled_kids and the OPUS_BUILD_HAS_* macros,
    which all key on the family; hipcc still gets --offload-arch=gfx1250-strict
    from GPU_ARCHS.
    """
    return base_gfx_arch(gfx)


def _gfx950_num_xcd(targets: list[tuple[str, int]], targets_from_cli: bool) -> int:
    """Choose one gfx950 XCD count for all kernels emitted by this generator."""
    if add_aiter_utils_to_sys_path() is None:
        return 8  # Standalone codegen without aiter.
    import build_targets

    if not targets_from_cli:
        # Automatic targets include extra registry CU counts. Resolve the build
        # target again to preserve CU_NUM overrides and native GPU detection.
        return build_targets.build_num_xcds("gfx950")

    target_cus = {cu for gfx, cu in targets if gfx == "gfx950"}

    # Prefer supported targets in table order, with the full GPU first.
    for cu in build_targets.GFX_CU_NUMS_MAP["gfx950"]:
        if cu in target_cus:
            return build_targets.target_num_xcds("gfx950", cu)

    # For unlisted targets use the largest CU count; without gfx950 use 256 CUs.
    cu = max(target_cus, default=256)
    return build_targets.target_num_xcds("gfx950", cu)


def _build_targets_standalone(explicit_targets=()):
    if explicit_targets:
        targets = []
        for value in explicit_targets:
            gfx, cu = value.split("/")
            targets.append(
                (_registry_arch(gfx.split(":", 1)[0].strip().lower()), int(cu))
            )
        return sorted(set(targets))
    explicit_arches = [
        _registry_arch(gfx.strip().lower())
        for gfx in os.getenv("GPU_ARCHS", "native").split(";")
        if gfx.strip() and gfx.strip().lower() != "native"
    ]
    if explicit_arches:
        return sorted(
            {
                (gfx, cu)
                for gfx in explicit_arches
                for arches in KERNEL_REGISTRY.values()
                for cu in arches.get(_registry_arch(gfx), {})
            }
        )
    import importlib.util

    utils_dir = add_aiter_utils_to_sys_path()
    if utils_dir is None:
        raise ImportError("aiter package not found")
    mod_spec = importlib.util.spec_from_file_location(
        "_opus_chip_info", os.path.join(utils_dir, "chip_info.py")
    )
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    targets = {(_registry_arch(gfx), cu) for gfx, cu in mod.get_build_targets()}
    for gfx, _cu in tuple(targets):
        targets.update(
            (gfx, cu)
            for arches in KERNEL_REGISTRY.values()
            for cu in arches.get(_registry_arch(gfx), {})
        )
    return sorted(targets)


# Merge the codegen maps registered by each architecture.
PIPELINE_HEADER_MAP = {
    **get_arch_map("gfx950", "pipeline_header"),
    **get_arch_map("gfx942", "pipeline_header"),
    **get_arch_map("gfx1250", "pipeline_header"),
}

TRAITS_HEADER_MAP = {
    **get_arch_map("gfx950", "traits_header"),
    **get_arch_map("gfx942", "traits_header"),
    **get_arch_map("gfx1250", "traits_header"),
}

KERNEL_FUNC_MAP = {
    **get_arch_map("gfx950", "kernel_func"),
    **get_arch_map("gfx942", "kernel_func"),
    **get_arch_map("gfx1250", "kernel_func"),
}

SPLITK_REDUCE_EXTRA_MAP = {
    "gfx950": get_arch_map("gfx950", "splitk_reduce_extra"),
    "gfx942": get_arch_map("gfx942", "splitk_reduce_extra"),
    "gfx1250": get_arch_map("gfx1250", "splitk_reduce_extra"),
}

SPLITK_REDUCE_ABI_MAP = {
    "gfx950": {
        "forward_decl_include": '#include "gfx950/opus_gemm_traits_a16w16_gfx950.cuh"\n',
        "kernel": "splitk_reduce_kernel",
        "ws_arg": "const void* ws_ptr",
        "ws_type": "const void*",
        "baseline_has_oob": (True, False),
    },
    "gfx942": {
        "forward_decl_include": '#include "gfx942/a16w16/opus_gemm_traits_a16w16.cuh"\n',
        "kernel": "splitk_reduce_kernel_fallback",
        "ws_arg": "const void* ws_ptr",
        "ws_type": "const void*",
        "baseline_has_oob": (True,),
    },
    "gfx1250": {
        # gfx1250 cluster/TDM split-K: exact-kid bf16/fp32 workspace + separate
        # compile-time-split reduce kernel. The shared generator emits both
        # workspace types; gen_instances_gfx1250.py adds mixed fp32-bias/bf16-Y.
        # Distinct kernel NAME (splitk_reduce_kernel_gfx1250) keeps it from
        # colliding with gfx950 in a multi-arch build.
        "forward_decl_include": '#include "gfx1250/opus_gemm_traits_a16w16_gfx1250.cuh"\n',
        "kernel": "splitk_reduce_kernel_gfx1250",
        "ws_arg": "const void* ws_ptr",
        "ws_type": "const void*",
        "baseline_has_oob": (True, False),
        "forward_decl_extra_template_params": ", int SPLIT_K_, typename D_WS_",
    },
}

SPLITK_REDUCE_ARCHES = tuple(SPLITK_REDUCE_ABI_MAP)
LEGACY_OPUS_ARCH = "gfx950"


def _kid_name_arch(kid_name):
    """Resolve a generated symbol's owning architecture."""
    for arch_prefix in SPLITK_REDUCE_ARCHES:
        if kid_name.startswith(f"opus_gemm_{arch_prefix}_"):
            return arch_prefix
    return LEGACY_OPUS_ARCH


def _own_arch_device_pass_guard(arch):
    """Admit the host pass and only this kid's owning device pass."""
    return (
        f"#if !defined(__HIP_DEVICE_COMPILE__) || defined(__{arch}__)\n",
        f"#endif // host pass or {arch} device pass\n",
    )


def _splitk_reduce_baseline_instantiations(
    reduce_kernel,
    ws_ptr_type,
    has_oob,
    vec=16,
    block=64,
    split_ks=(None,),
    workspace_types=(None,),
):
    has_oob_str = "true" if has_oob else "false"
    configs = (
        ("__bf16", "true", "__bf16"),
        ("__bf16", "false", "__bf16"),
        ("float", "true", "float"),
        ("float", "false", "float"),
    )
    out = f"// HAS_OOB={has_oob_str} variants\n"
    for split_k in split_ks:
        for workspace_type in workspace_types:
            tail = "" if split_k is None else f", {split_k}, {workspace_type}"
            for out_type, has_bias, bias_type in configs:
                out += (
                    f"template __global__ void {reduce_kernel}<"
                    f"{vec}, {block}, {out_type}, {has_bias}, {bias_type}, "
                    f"{has_oob_str}{tail}>(\n"
                    f"    {ws_ptr_type}, {out_type}*, int, int, int, int, int, int,\n"
                    f"    const {bias_type}*, int);\n"
                )
    return out


# Arches that own an opus_gemm_arch_*.cuh dispatch header, i.e. one set of
# lookup tables each. Every generated lookup macro is emitted once per arch and
# expanded by that arch's header only: the arches disagree on the a16w16
# launcher signature (gfx1250 takes an extra workspace tensor), so one shared
# macro cannot type-check in a mixed-arch build -- gfx950's table would hold
# gfx1250 function pointers and vice versa. Filtering |S| by GPU_ARCHS hid this
# for single-arch builds only.
# A per-arch macro is legitimately empty (an arch whose kids all missed |S|, or
# which has no tuned row for the host's cu_num), which expands to a zero-length
# table -- accepted as a clang extension, and already the case before the split
# for e.g. the gfx1250 fp32 (M,N,K) table in a gfx1250-only build.
LOOKUP_MACRO_ARCHES = ("gfx950", "gfx942", "gfx1250")


def _pipeline_header_for(k):
    if getattr(k, "is_4g_safe", False):
        # 4g_safe is gfx950-only (no gfx942 sibling pipeline exists).
        from codegen.gen_instances_gfx950 import PIPELINE_HEADER_MAP_4G_SAFE

        return PIPELINE_HEADER_MAP_4G_SAFE[k.kernel_tag]
    return PIPELINE_HEADER_MAP[k.kernel_tag]


def _kernel_func_for(k):
    if getattr(k, "is_4g_safe", False):
        from codegen.gen_instances_gfx950 import KERNEL_FUNC_MAP_4G_SAFE

        return KERNEL_FUNC_MAP_4G_SAFE[k.kernel_tag]
    return KERNEL_FUNC_MAP[k.kernel_tag]


INPUT_DTYPE_MAP = {
    "a8w8_mxscale_bmm_bpreshuffle_compact": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_compact": ("fp8_t", "fp8_t"),
    "a8w8_scale": ("fp8_t", "fp8_t"),
    "a8w8_mxscale": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_flatmm_splitk": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_bcast": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_bdirect": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_blds": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_allwave": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_sfmpack": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_wave8n4": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_bpreshuffle_wave1": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_fused": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_minterleave": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_mouter": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_mouter_tunable": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_pipeline": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_pipeline_bpreshuffle": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_wave8n2": ("fp8_t", "fp8_t"),
    "a8w8_mxscale_bmm_wave4m2_selfload": ("fp8_t", "fp8_t"),
    "a8w8": ("fp8_t", "fp8_t"),
    "a8w8_blockscale_bpreshuffle_singlebuf": ("fp8_t", "fp8_t"),
    "a4w4_mxfp4_nt_bpreshuffle_co": ("fp4_t", "fp4_t"),
    "a4w4_mxfp4_nt_bpreshuffle_small": ("fp4_t", "fp4_t"),
    "a4w4_mxfp4_nt_co": ("fp4_t", "fp4_t"),
    "a4w4_mxfp4_nt_small": ("fp4_t", "fp4_t"),
    "a8w8_blockscale_mxscale_gemm_bpreshuffle": ("fp8_t", "fp8_t"),
    "a8w8_blockscale_mxfp8": ("fp8_t", "fp8_t"),
    **{
        tag: ("fp8_t", "fp8_t") for tag in A8W8_MXFP8_TAGS | A8W8_MXFP8_BPRESHUFFLE_TAGS
    },
    **{tag: ("bf16_t", "bf16_t") for tag in _A16W16_TAGS},
}

# A16W16 uses separate direct-output and workspace launcher tables.
A16W16_KID_DISPATCH_TAGS = set(_A16W16_TAGS)
A8W8_BPRESHUFFLE_TAGS = {
    "a8w8_blockscale_bpreshuffle_singlebuf",
    "a8w8_blockscale_mxscale_gemm_bpreshuffle",
}


def _is_bpreshuffle_workspace_instance(k):
    return (
        k.arch_prefix == "gfx950"
        and k.kernel_tag in A8W8_BPRESHUFFLE_TAGS
        and k.bpreshuffle_entry is not None
        and k.splitk_workspace_dtype is not None
        and not k.direct_only
    )


# Three-tensor launchers: A16W16 and A8W8 no-scale.
NOSCALE_TAGS = A16W16_KID_DISPATCH_TAGS | {"a8w8"}

# Split-K tags live in the workspace dispatch table and use their existing
# <fp32_t> host specialization; each instance's traits pick the actual
# workspace dtype. Fused kids write Y in-kernel; the other tags launch a
# standalone reducer.
SPLITK_TAGS = {
    "a16w16_flatmm_splitk",
    "a16w16_cluster_tdm_splitk_ws",
    "a16w16_clusterlaunch_tdm_splitk_ws",
    "a16w16_clusterlaunch_tdm_splitk_fuse",
    "a16w16_em3en4_lds1_pgr2_sk",
    # gfx950 4-wave: pre-built fp32 split-K image + the shared gfx950 reduce.
    "a16w16_4wave_ws",
    *_SPLITK,
}

TRAITS_NAME_MAP = {
    **get_arch_map("gfx950", "traits_name"),
    **get_arch_map("gfx942", "traits_name"),
    **get_arch_map("gfx1250", "traits_name"),
}

KARGS_NAME_MAP = {
    **get_arch_map("gfx950", "kargs_name"),
    **get_arch_map("gfx942", "kargs_name"),
    **get_arch_map("gfx1250", "kargs_name"),
}


def _kargs_template_vars(kernel_tag, kargs_name):
    # a8w8_mxscale BMM flatmm splitK kernel has two extra compile-time booleans
    # (DIRECT_ONLY, PREFETCH_SCALE) plus a non-void D_OUT after Traits. The fused
    # host TU must forward-declare all four template params so the launcher body
    # (which launches gemm_a8w8_mxscale_flatmm_splitk_kernel<Traits, D_OUT, dir,
    # pfk>) compiles without pulling in the device pipeline header.
    # The tags sharing gemm_a8w8_mxscale_flatmm_splitk_kernel carry a 6th and 7th
    # parameter, SHUFFLE_SCALE and SF_SHUF_IN_LDS, which the others' kernels do not
    # declare -- so this list tracks the KERNEL_FUNC_MAP grouping and not the
    # parameter count. No defaults, deliberately: a missing site must be a
    # compile error rather than a silent link against the non-panel kernel.
    if kernel_tag in (
        "a8w8_mxscale_bmm_flatmm_splitk",
        "a8w8_mxscale_bmm_fused",
        "a8w8_mxscale_bmm_bpreshuffle_bdirect",
        "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen",
        "a8w8_mxscale_bmm_bpreshuffle_blds",
        "a8w8_mxscale_bmm_bpreshuffle_allwave",
    ):
        return (
            "",
            (
                ", typename D_OUT, bool DIRECT_ONLY, bool PREFETCH_SCALE,"
                " bool PRELOAD_SF_LDS, bool SHUFFLE_SCALE, bool SF_SHUF_IN_LDS"
            ),
            kargs_name,
        )
    if kernel_tag in (
        "a8w8_mxscale_bmm_bpreshuffle",
        "a8w8_mxscale_bmm_bpreshuffle_bcast",
        "a8w8_mxscale_bmm_bpreshuffle_sfmpack",
        "a8w8_mxscale_bmm_bpreshuffle_wave1",
    ):
        return (
            "",
            ", typename D_OUT, bool DIRECT_ONLY, bool PREFETCH_SCALE, bool PRELOAD_SF_LDS",
            kargs_name,
        )
    # The wave8 family shares one kernel that carries a 6th through 9th
    # parameter: SFA_MPACK_GLOBAL, XCD_WGM, SHUFFLE_SCALE and SF_SHUF_IN_LDS. No
    # defaults here either -- the fused host TU pulls in one decl per kid and a
    # default argument may appear only once per TU. The launchers pass all four.
    if kernel_tag in (
        "a8w8_mxscale_bmm_bpreshuffle_wave8n4",
        "a8w8_mxscale_bmm_bpreshuffle_wavetm1",
        "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds",
    ):
        return (
            "",
            (
                ", typename D_OUT, bool DIRECT_ONLY, bool PREFETCH_SCALE,"
                " bool PRELOAD_SF_LDS, bool SFA_MPACK_GLOBAL, int XCD_WGM,"
                " bool SHUFFLE_SCALE, bool SF_SHUF_IN_LDS"
            ),
            kargs_name,
        )
    # BMM M-tile-interleaved kernel: <Traits, D_OUT, bool SKIP_SCALE_WAIT>. The
    # fused host TU must forward-declare all three template params so the launcher
    # body's gemm_a8w8_mxscale_flatmm_minterleave_kernel<Traits, D_OUT, skip>
    # <<<...>>> call compiles without the device pipeline header.
    if kernel_tag == "a8w8_mxscale_bmm_minterleave":
        return "", ", typename D_OUT, bool SKIP_SCALE_WAIT", kargs_name
    # BMM specialized pipelines: forward-declare the exact kernel template params
    # so the fused host TU's <<<...>>> call compiles against only the traits header.
    if kernel_tag in (
        "a8w8_mxscale_bmm_pipeline",
        "a8w8_mxscale_bmm_pipeline_bpreshuffle",
    ):
        # scale-pipeline kernels are templated on a single Traits (output dtype is
        # baked into the traits tuple) -> no extra template params.
        return "", "", kargs_name
    if kernel_tag in (
        "a8w8_mxscale_bmm_mouter",
        "a8w8_mxscale_bmm_mouter_tunable",
    ):
        return "", ", typename D_OUT, bool SKIP_SCALE_WAIT", kargs_name
    if kernel_tag in (
        "a8w8_mxscale_bmm_wave8n2",
        "a8w8_mxscale_bmm_bpreshuffle_compact",
        "a8w8_mxscale_bmm_compact",
    ):
        return "", ", typename D_OUT", kargs_name
    if kernel_tag == "a8w8_mxscale_bmm_wave4m2_selfload":
        return (
            "",
            ", typename D_OUT, bool SKIP_SCALE_WAIT, bool PACK_SCALE_ON_DEMAND",
            kargs_name,
        )
    # Paired W3 kernels: fn arg 'Kargs' so deduction keeps host/device mangling.
    if kernel_tag in _NOSPLIT or kernel_tag in _SPLITK:
        return f", {kargs_name}", ", typename Kargs", "Kargs"
    return "", "", kargs_name


# INSTANCE_IMPL building blocks. Host pass needs torch/optional; RTC/device passes skip them.
_INSTANCE_IMPL_PREAMBLE_TEMPLATE = """// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC_RTC__)
#include "aiter_tensor.h"
#include "aiter_stream.h"{extra_host_includes}
#include <optional>
#endif"""


def instance_impl_preamble(extra_host_includes=""):
    return _INSTANCE_IMPL_PREAMBLE_TEMPLATE.format(
        extra_host_includes=extra_host_includes
    )


# Fused host TU sees only traits header + fwd decl; avoids layout-helper ODR clash.
_INSTANCE_IMPL_HOST_TU_SPLIT_TEMPLATE = """#ifdef OPUS_FUSED_HOST_TU
#include "{traits_header}"
template<typename Traits{fwd_decl_kargs_tpl}>
__global__ void {kernel_func}({fwd_decl_kargs_fnarg} kargs);
{extra_forward_decls}#else
{pipeline_includes}
#endif"""


def instance_impl_host_tu_split(
    traits_header,
    pipeline_header,
    fwd_decl_kargs_tpl,
    kernel_func,
    fwd_decl_kargs_fnarg,
    extra_forward_decls="",
):
    headers = (
        (pipeline_header,) if isinstance(pipeline_header, str) else pipeline_header
    )
    return _INSTANCE_IMPL_HOST_TU_SPLIT_TEMPLATE.format(
        traits_header=traits_header,
        pipeline_includes="\n".join(f'#include "{header}"' for header in headers),
        fwd_decl_kargs_tpl=fwd_decl_kargs_tpl,
        kernel_func=kernel_func,
        fwd_decl_kargs_fnarg=fwd_decl_kargs_fnarg,
        extra_forward_decls=extra_forward_decls + "\n" if extra_forward_decls else "",
    )


# Extra parameters appended to each generated launcher signature.
A16W16_LAUNCH_HOST_EXTRA = ",\n    std::optional<aiter_tensor_t>,\n    int"
A16W16_WORKSPACE_LAUNCH_HOST_EXTRA = (
    ",\n    aiter_tensor_t &workspace,\n    std::optional<aiter_tensor_t>,\n    int"
)
A8W8_BLOCKSCALE_HOST_EXTRA = (
    ",\n    aiter_tensor_t &x_scale,\n    aiter_tensor_t &w_scale"
)


def _make_host_decl(kid_name, dtype, host_extra_params):
    return (
        f"template void\n"
        f"{kid_name}<{dtype}>(\n"
        f"    aiter_tensor_t &XQ,\n"
        f"    aiter_tensor_t &WQ,\n"
        f"    aiter_tensor_t &Y{host_extra_params});\n"
    )


def _make_a8w8_bpreshuffle_host_decl(kid_name, dtype, host_extra_params):
    """Emit the bpreshuffle host declaration with an optional workspace tail."""
    # gfx942 already includes the scale tensors below.
    if host_extra_params == A8W8_BLOCKSCALE_HOST_EXTRA:
        host_extra_params = ""
    return (
        f"template void\n"
        f"{kid_name}<{dtype}>(\n"
        f"    aiter_tensor_t &XQ,\n"
        f"    aiter_tensor_t &WQ,\n"
        f"    aiter_tensor_t &x_scale,\n"
        f"    aiter_tensor_t &w_scale,\n"
        f"    aiter_tensor_t &Y{host_extra_params});\n"
    )


def _make_device_decl(
    kid_name, dtype, kernel_func, kargs_name, kargs_explicit_param=""
):
    return (
        f"template __global__ void {kernel_func}<\n"
        f"    {kid_name}_Traits<{dtype}>{kargs_explicit_param}>({kargs_name});\n"
    )


def _record_one_instantiation(
    self_obj,
    k,
    kernel_func,
    kargs_name,
    host_extra,
    kargs_explicit_param="",
    host_decl_factory=_make_host_decl,
):
    """Record (host_decl, device_decl) for every (kid, dtype) in k.output_dtypes."""
    for CDtype in k.output_dtypes:
        self_obj._host_instantiations.append(
            {
                "kid_name": k.name,
                "dtype": CDtype,
                "host_decl": host_decl_factory(k.name, CDtype, host_extra),
            }
        )
        self_obj._device_instantiations.append(
            {
                "kid_name": k.name,
                "dtype": CDtype,
                "device_decl": _make_device_decl(
                    k.name, CDtype, kernel_func, kargs_name, kargs_explicit_param
                ),
            }
        )


class opus_gemm_codegen:
    def __init__(self, working_path, istune=False, *, num_xcd):
        self.working_path = working_path
        self.num_xcd = num_xcd
        self.impl_path = os.path.join(working_path, "impl")
        self.instances_path = os.path.join(working_path, "instances")
        self.istune = istune
        # Compile-time split: Build layout: * One fused HOST TU per arch
        # (instances/all_instances_host_<arch>.cu)
        # instantiates every launcher's `template...
        self._host_instantiations = []
        self._device_instantiations = []
        self._kid_records = []
        # Pipeline headers for each kernel_tag (used by the per-kid
        # device TU only).
        self._kid_pipeline_header = {}

    # -- Instance generation --

    def gen_instance(self, k: OpusGemmInstance):
        from codegen.gen_instances_gfx942 import (
            _validate_a16w16_em3en4_gfx942,
            _validate_a16w16_gfx942,
            _validate_a16w16_quad_mfma32_gfx942,
            _validate_a16w16_wave_k_coop_gfx942,
        )
        from codegen.gen_instances_gfx950 import (
            _validate_a16w16,
            _validate_a16w16_flatmm,
            _validate_a16w16_flatmm_splitk,
            _validate_a16w16_mono_tile,
            _validate_a16w16_persistent,
        )

        # gfx950 split-barrier (only "a16w16" tag uses this validator).
        if k.kernel_tag == "a16w16":
            info = _validate_a16w16(k)
            print(
                f"  {k.name}: E=({info['E_M']},{info['E_N']},{info['E_K']})"
                f"  VGPR~{info['vgpr_est']}  AGPR={info['agprs']}"
                f"  LDS={info['lds_bytes'] // 1024}KiB"
                f"  K>={info['min_k']}"
            )
        # gfx942 a16w16 family; specialized tags override only the validator.
        elif k.kernel_tag in _GFX942_A16W16_TAGS:
            if k.kernel_tag == "a16w16_em3en4_lds1_pgr2_sk":
                info = _validate_a16w16_em3en4_gfx942(k)
            elif k.kernel_tag in (
                "a16w16_quad_mfma32_kbuf1",
                "a16w16_quad_mfma32_kbuf1_sk",
            ):
                info = _validate_a16w16_quad_mfma32_gfx942(k)
            elif k.kernel_tag in ("a16w16_wave_k_coop", "a16w16_wave_k_coop_accum"):
                info = _validate_a16w16_wave_k_coop_gfx942(k)
            else:
                info = _validate_a16w16_gfx942(k)
            print(
                f"  {k.name}: E=({info['E_M']},{info['E_N']},{info['E_K']})"
                f"  VGPR~{info['vgpr_est']}  AGPR={info['agprs']}"
                f"  LDS={info['lds_bytes'] // 1024}KiB"
                f"  K>={info['min_k']}"
            )
        elif k.kernel_tag == "a16w16_persistent":
            info = _validate_a16w16_persistent(k)
            print(
                f"  {k.name}: E=({info['E_M']},{info['E_N']},{info['E_K']})"
                f"  VGPR~{info['vgpr_est']}  AGPR={info['agprs']}"
                f"  LDS={info['lds_bytes'] // 1024}KiB"
                f"  K>={info['min_k']}"
            )
        elif k.kernel_tag == "a16w16_mono_tile":
            info = _validate_a16w16_mono_tile(k)
            print(
                f"  {k.name}: E=({info['E_M']},{info['E_N']},{info['E_K']})"
                f"  LDS={info['lds_bytes'] // 1024}KiB"
                f"  K>={info['min_k']}"
            )
        elif k.kernel_tag == "a16w16_flatmm":
            info = _validate_a16w16_flatmm(k)
            print(
                f"  {k.name}: pfk={info['pfk']} "
                f"slots={info['slots']} "
                f"groups=({info['groups_bm']},{info['groups_bn']},{info['groups_bk']}) "
                f"LDS={info['lds_bytes'] // 1024}KiB K>={info['min_k']}"
            )
        elif k.kernel_tag == "a16w16_flatmm_splitk":
            info = _validate_a16w16_flatmm_splitk(k)
            print(
                f"  {k.name}: pfk={info['pfk']} "
                f"slots={info['slots']} "
                f"comrep=({info['com_rep_m']},{info['com_rep_n']}) "
                f"LDS={info['lds_bytes'] // 1024}KiB K>={info['min_k']} WG={k.WG_PER_CU}"
            )

        pipeline_header = _pipeline_header_for(k)
        traits_header = TRAITS_HEADER_MAP[k.kernel_tag]
        kernel_func = _kernel_func_for(k)
        da, db = INPUT_DTYPE_MAP[k.kernel_tag]
        traits_name = TRAITS_NAME_MAP[k.kernel_tag]
        kargs_name = KARGS_NAME_MAP[k.kernel_tag]

        # Track per-kid pipeline header so the per-kid device.cu can include
        # exactly the right one without re-running the full logic.
        self._kid_pipeline_header[k.name] = pipeline_header

        # Dispatch via registry (codegen/common.py EMIT_REGISTRY). Each arch
        # module under codegen/ self-registers (arch, kernel_tag) -> emit fn.
        # Adding a new arch (e.g. gfx1250) = create codegen/gen_instances_gfx1250.py
        # with register_emit("gfx1250", ...) calls + one import in this file.
        from codegen.common import dispatch_emit

        emit_kwargs = {
            "pipeline_header": pipeline_header,
            "traits_header": traits_header,
            "kernel_func": kernel_func,
            "da": da,
            "db": db,
            "traits_name": traits_name,
            "kargs_name": kargs_name,
            "kargs_template_vars": _kargs_template_vars,
            "instance_impl_preamble": instance_impl_preamble,
            "instance_impl_host_tu_split": instance_impl_host_tu_split,
            "record_one_instantiation": _record_one_instantiation,
            "make_host_decl": _make_host_decl,
            "make_device_decl": _make_device_decl,
            "A16W16_LAUNCH_HOST_EXTRA": A16W16_LAUNCH_HOST_EXTRA,
            "A16W16_WORKSPACE_LAUNCH_HOST_EXTRA": (A16W16_WORKSPACE_LAUNCH_HOST_EXTRA),
            "A8W8_BLOCKSCALE_HOST_EXTRA": A8W8_BLOCKSCALE_HOST_EXTRA,
            "make_a8w8_bpreshuffle_host_decl": (_make_a8w8_bpreshuffle_host_decl),
            "A16W16_KID_DISPATCH_TAGS": A16W16_KID_DISPATCH_TAGS,
            "BIAS_HOST_VALIDATE": self.BIAS_HOST_VALIDATE,
        }
        dispatch_emit(self, k, **emit_kwargs)

    # Shared host-side bias validation + kargs population. Consumed by gfx950
    # noscale + gfx950 flatmm_splitk + gfx942 splitk emit modules.
    BIAS_HOST_VALIDATE = """
    const void* ptr_bias_ = nullptr;
    int stride_bias_batch_ = 0;
    if (bias.has_value()) {{
        const auto& bt = bias.value();
        AITER_CHECK(bt.is_contiguous(),
            "bias must be contiguous (got non-contiguous tensor)");
        AITER_CHECK(bt.dtype() == Y.dtype(),
            "bias dtype must match Y dtype (got bias=",
            AiterDtype_to_str(bt.dtype()),
            " Y=", AiterDtype_to_str(Y.dtype()), ")");
        if (bt.dim() == 1) {{
            AITER_CHECK(bt.size(0) == N,
                "bias 1D length must equal N (got bias.size(0)=", bt.size(0),
                " N=", N, ")");
            stride_bias_batch_ = 0;
        }} else if (bt.dim() == 2) {{
            AITER_CHECK(bt.size(0) == batch && bt.size(1) == N,
                "bias 2D shape must equal [batch, N] (got [", bt.size(0), ", ",
                bt.size(1), "] vs batch=", batch, " N=", N, ")");
            stride_bias_batch_ = N;
        }} else {{
            AITER_CHECK(false, "bias must be 1D [N] or 2D [batch, N]; got dim=",
                bt.dim());
        }}
        ptr_bias_ = bt.data_ptr();
    }}
"""

    def gen_a16w16_kid_dispatch(self, kernels_dict):
        """Emit per-arch A16W16 direct and workspace launcher tables."""
        HEADER = """#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated. Do not edit. See gen_instances.py:gen_a16w16_kid_dispatch.
//
// Per-arch sorted flat arrays for strict kid dispatch.  Non-workspace tables
// contain five-argument OpusA16W16Kernel pointers.  Workspace tables contain
// six-argument OpusA16W16WorkspaceKernel pointers. Never combine them with
// the five-argument table.
"""
        NON_WORKSPACE_ENTRY = """\
    {{ {kid}, &{kernel_name}<CTYPE> }},  \\
"""
        WORKSPACE_ENTRY = """\
    {{ {kid}, &{kernel_name}<fp32_t> }},  \\
"""

        def _write_rows(f, macro_name, rows, entry, function_like=False):
            f.write(f"#define {macro_name}_SIZE {len(rows)}\n")
            macro_suffix = "(CTYPE)" if function_like else ""
            if not rows:
                f.write(f"#define {macro_name}{macro_suffix}\n\n")
                return
            f.write(f"#define {macro_name}{macro_suffix} \\\n")
            for index, (kid, name) in enumerate(rows):
                line = entry.format(
                    kid=f"{{ {kid.cu_num}, {kid.kid} }}", kernel_name=name
                )
                if index == len(rows) - 1:
                    line = line.rstrip().rstrip("\\").rstrip() + "\n"
                f.write(line)
            f.write("\n")

        def _emit_non_workspace_map(f, arch, ctype):
            rows = []
            for kid, k in kernels_dict.items():
                if not (
                    isinstance(kid, KernelKey)
                    and k.kernel_tag in A16W16_KID_DISPATCH_TAGS
                ):
                    continue
                if kid.gfx != arch or k.kernel_tag in SPLITK_TAGS:
                    continue
                if ctype not in k.output_dtypes:
                    continue
                if kid.gfx != arch:
                    continue
                rows.append((kid, k.name))
            rows.sort(key=lambda r: r[0])
            dtype_suffix = "BF16" if ctype == "bf16_t" else "FP32"
            macro_name = (
                "GENERATE_A16W16_NONWORKSPACE_KID_DISPATCH_"
                f"{arch.upper()}_{dtype_suffix}"
            )
            _write_rows(f, macro_name, rows, NON_WORKSPACE_ENTRY, function_like=True)

        def _emit_workspace_map(f, arch):
            rows = []
            for kid, k in kernels_dict.items():
                if not (
                    isinstance(kid, KernelKey)
                    and k.kernel_tag in A16W16_KID_DISPATCH_TAGS
                ):
                    continue
                if kid.gfx != arch or k.kernel_tag not in SPLITK_TAGS:
                    continue
                if "fp32_t" not in k.output_dtypes:
                    raise ValueError(
                        f"workspace kid {kid} ({k.name}) has no fp32_t host "
                        "specialization"
                    )
                rows.append((kid, k.name))
            rows.sort(key=lambda r: r[0])
            macro_name = f"GENERATE_A16W16_WORKSPACE_KID_DISPATCH_{arch.upper()}"
            _write_rows(f, macro_name, rows, WORKSPACE_ENTRY)

        with open_if_changed(
            os.path.join(self.working_path, "opus_gemm_a16w16_kid_dispatch.h")
        ) as f:
            f.write(HEADER)
            for arch in SPLITK_REDUCE_ARCHES:
                _emit_non_workspace_map(f, arch, "bf16_t")
                _emit_non_workspace_map(f, arch, "fp32_t")
                _emit_workspace_map(f, arch)

    def gen_a16w16_grouped_kid_table(self):
        """Emit the gfx950 grouped kid tables {kid, B_M, B_N, image name stem} of the kids whose
        images are present (opus_gemm_grouped_common.py), for opus_gemm_grouped.cu."""

        def table(macro, kids):
            rows = [
                f'    {{ {kid}, {k.B_M}, {k.B_N}, "{k.name}" }},'
                for kid, k in sorted(kids.items())
            ]
            return f"#define {macro} \\\n" + " \\\n".join(rows) + "\n"

        with open_if_changed(
            os.path.join(self.working_path, "opus_gemm_a16w16_grouped_kid_table.h")
        ) as f:
            f.write(
                "#pragma once\n"
                "// SPDX-License-Identifier: MIT\n"
                "// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.\n"
                "//\n"
                "// Auto-generated. Do not edit. See gen_instances.py:gen_a16w16_grouped_kid_table.\n"
                "// gfx950 M-grouped kids (images <name>_<nt|nn>.co) and K-grouped kids (images\n"
                "// <name>_<tn|tn_f32>.co) present: { kid, B_M, B_N, name }.\n"
                f'#define OPUS_A16W16_GROUPED_CO_DIR "{A16W16_GROUPED_CO_DIR}"\n'
                + table("OPUS_A16W16_M_GROUPED_KID_TABLE", a16w16_m_grouped_kids)
                + table("OPUS_A16W16_K_GROUPED_KID_TABLE", a16w16_k_grouped_kids)
            )

    def gen_a4w4_grouped_kid_table(self):
        """Emit the gfx950 MXFP4 K-grouped kid table {kid, B_M, B_N, image name stem} of the kids whose images
        are present (opus_gemm_grouped_common.py), for opus_gemm_grouped.cu.
        """
        rows = [
            f'    {{ {kid}, {k.B_M}, {k.B_N}, "{k.name}" }},'
            for kid, k in sorted(a4w4_k_grouped_kids.items())
        ]
        header = "opus_gemm_a4w4_grouped_kid_table.h"
        with open_if_changed(os.path.join(self.working_path, header)) as f:
            f.write(
                "#pragma once\n"
                "// SPDX-License-Identifier: MIT\n"
                "// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.\n"
                "//\n"
                "// Auto-generated. Do not edit. See gen_instances.py:gen_a4w4_grouped_kid_table.\n"
                "// gfx950 MXFP4 K-grouped kids (images <name>_tn_f32.co) present: { kid, B_M, B_N, name }.\n"
                f'#define OPUS_A4W4_GROUPED_CO_DIR "{A4W4_GROUPED_CO_DIR}"\n'
                "#define OPUS_A4W4_K_GROUPED_KID_TABLE \\\n" + " \\\n".join(rows) + "\n"
            )

    def gen_a8w8_blockscale_grouped_kid_table(self):
        """Emit the gfx950 FP8 blockscale grouped kid table {kid, B_M, B_N, image name stem} of the kids whose
        images are present (opus_gemm_a8w8_blockscale_grouped_common.py), for opus_gemm.cu.
        """

        def table(macro, kids):
            rows = [
                f'    {{ {kid}, {k.B_M}, {k.B_N}, "{k.name}" }},'
                for kid, k in sorted(kids.items())
            ]
            return f"#define {macro} \\\n" + " \\\n".join(rows) + "\n"

        header = "opus_gemm_a8w8_blockscale_grouped_kid_table.h"
        with open_if_changed(os.path.join(self.working_path, header)) as f:
            f.write(
                "#pragma once\n"
                "// SPDX-License-Identifier: MIT\n"
                "// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.\n"
                "//\n"
                "// Auto-generated. Do not edit. See gen_instances.py:gen_a8w8_blockscale_grouped_kid_table.\n"
                "// gfx950 M-grouped kids (images <name>_<nt|nn>.co) and K-grouped kids (images\n"
                "// <name>_<tn|tn_f32>.co) present: { kid, B_M, B_N, name }.\n"
                f'#define OPUS_A8W8_BLOCKSCALE_GROUPED_CO_DIR "{A8W8_BLOCKSCALE_GROUPED_CO_DIR}"\n'
                + table(
                    "OPUS_A8W8_BLOCKSCALE_M_GROUPED_KID_TABLE",
                    a8w8_blockscale_m_grouped_kids,
                )
                + table(
                    "OPUS_A8W8_BLOCKSCALE_K_GROUPED_KID_TABLE",
                    a8w8_blockscale_k_grouped_kids,
                )
            )

    def gen_a8w8_kid_dispatch(self, kernels_dict):
        """Emit sorted A8W8 launcher tables for each interface."""
        header = """#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated. Do not edit. See gen_instances.py:gen_a8w8_kid_dispatch.
//
// Interfaces remain separate even when argument counts match. Missing kernels
// use a size-0 table.
"""
        entry = """\
    {{ {kid}, &{kernel_name}<{ctype}> }},  \\
"""

        def _rows(arch, tags, ctype, workspace=None):
            rows = []
            for kid, k in kernels_dict.items():
                if not isinstance(kid, KernelKey) or k.kernel_tag not in tags:
                    continue
                if kid.gfx != arch or ctype not in k.output_dtypes:
                    continue
                if workspace is not None and (
                    kid.family != "a8w8_blockscale_bpreshuffle"
                    or _is_bpreshuffle_workspace_instance(k) != workspace
                ):
                    continue
                rows.append((kid, k.name))
            rows.sort(key=lambda row: row[0])
            return rows

        def _emit_map(f, macro_name, rows, ctype):
            f.write(f"#define {macro_name}_SIZE {len(rows)}\n")
            if not rows:
                f.write(f"#define {macro_name}\n\n")
                return
            f.write(f"#define {macro_name} \\\n")
            for index, (kid, name) in enumerate(rows):
                line = entry.format(
                    kid=f"{{ {kid.cu_num}, {kid.kid} }}", kernel_name=name, ctype=ctype
                )
                if index == len(rows) - 1:
                    line = line.rstrip().rstrip("\\").rstrip() + "\n"
                f.write(line)
            f.write("\n")

        with open_if_changed(
            os.path.join(self.working_path, "opus_gemm_a8w8_kid_dispatch.h")
        ) as f:
            f.write(header)
            _emit_map(
                f,
                "GENERATE_A8W8_NOSCALE_KID_DISPATCH_GFX950",
                _rows("gfx950", {"a8w8"}, "fp32_t"),
                "fp32_t",
            )
            _emit_map(
                f,
                "GENERATE_A8W8_BLOCKSCALE_KID_DISPATCH_GFX950",
                _rows("gfx950", {"a8w8_scale"}, "fp32_t"),
                "fp32_t",
            )
            _emit_map(
                f,
                "GENERATE_A8W8_MXFP8_KID_DISPATCH_GFX950",
                _rows("gfx950", A8W8_MXFP8_TAGS, "bf16_t"),
                "bf16_t",
            )
            _emit_map(
                f,
                "GENERATE_A8W8_MXFP8_BPRESHUFFLE_KID_DISPATCH_GFX950",
                _rows("gfx950", A8W8_MXFP8_BPRESHUFFLE_TAGS, "bf16_t"),
                "bf16_t",
            )
            for arch in SPLITK_REDUCE_ARCHES:
                for ctype, dtype_suffix in (
                    ("bf16_t", "BF16"),
                    ("fp32_t", "FP32"),
                ):
                    macro_name = (
                        "GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_KID_DISPATCH_"
                        f"{arch.upper()}_{dtype_suffix}"
                    )
                    _emit_map(
                        f,
                        macro_name,
                        _rows(
                            arch,
                            A8W8_BPRESHUFFLE_TAGS,
                            ctype,
                            workspace=False if arch == "gfx950" else None,
                        ),
                        ctype,
                    )
            _emit_map(
                f,
                "GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_WORKSPACE_KID_DISPATCH_GFX950_BF16",
                _rows("gfx950", A8W8_BPRESHUFFLE_TAGS, "bf16_t", workspace=True),
                "bf16_t",
            )
            _emit_map(
                f,
                "GENERATE_A8W8_BLOCKSCALE_MXFP8_KID_DISPATCH_GFX950",
                _rows("gfx950", {"a8w8_blockscale_mxfp8"}, "bf16_t"),
                "bf16_t",
            )

    def gen_a4w4_kid_dispatch(self, kernels_dict):
        """Emit the sorted (CU, local kid) launcher tables of the gfx950 A4W4 family.

        One table per layout, so that each launch entry (opus_gemm_a4w4_launch,
        opus_gemm_a4w4_bpreshuffle_launch) only reaches the kids of its layout;
        layout="bpreshuffle" has one more for fp16 output.
        """
        lines = [
            "#pragma once",
            "// SPDX-License-Identifier: MIT",
            "// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.",
            "// Auto-generated. Do not edit. See gen_instances.py:gen_a4w4_kid_dispatch.",
        ]
        bp_tags = A4W4_BPRESHUFFLE_TAGS
        for macro, tags, ctype in (
            ("GENERATE_A4W4_KID_DISPATCH_GFX950", A4W4_TAGS, "bf16_t"),
            ("GENERATE_A4W4_BPRESHUFFLE_KID_DISPATCH_GFX950", bp_tags, "bf16_t"),
            ("GENERATE_A4W4_BPRESHUFFLE_FP16_KID_DISPATCH_GFX950", bp_tags, "fp16_t"),
        ):
            rows = sorted(
                (kid, k.name)
                for kid, k in kernels_dict.items()
                if isinstance(kid, KernelKey)
                and kid.family == "a4w4"
                and kid.gfx == "gfx950"
                and k.kernel_tag in tags
                and ctype in k.output_dtypes
            )
            lines += [
                f"#define {macro}_SIZE {len(rows)}",
                f"#define {macro}" + (" \\" if rows else ""),
            ]
            lines += [
                f"    {{ {{ {kid.cu_num}, {kid.kid} }}, &{name}<{ctype}> }},"
                + (" \\" if index + 1 < len(rows) else "")
                for index, (kid, name) in enumerate(rows)
            ]
        write_if_changed(
            os.path.join(self.working_path, "opus_gemm_a4w4_kid_dispatch.h"),
            "\n".join(lines) + "\n",
        )

    def gen_bmm_mxscale_kid_dispatch(self, kernels_dict):
        """Emit exact (CU, local kid) routes for gfx950 MXFP8 BMM launchers."""
        header = """#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
// Auto-generated. Do not edit.
"""
        entry = """\
    {{ {kid}, &{kernel_name}<CTYPE> }},  \\
"""

        # The scale-shape check runs before the kid is dispatched, and what shape
        # is correct depends on the kid: GROUP_N and GROUP_K are 128 or 32. So
        # the table below travels with the dispatch table rather than the check
        # hardcoding 128, which is what rejected the first GROUP_K=32 launch.
        #
        # It carries the kid's tile alignment for the same reason. The scale
        # blocks say nothing about the tiles -- a GROUP_K=32 kid can have
        # B_K=128, 256 or 512 -- and a kid handed a K that its B_K does not
        # divide does not fail. The K loop is ceil_div(k, B_K), so the partial
        # tail tile is iterated as a whole one, and A/B carry unbounded buffer
        # descriptors, so that tail reads the next row's bytes and accumulates
        # them: a plausible wrong answer. The preload-SF kids instead return
        # without writing Y at all. Python's launch plan rejects both, but the
        # split_k <= 1 path enters this C++ entry directly without building one,
        # so the constraint has to live here too.
        group_entry = """\
    {{ {kid}, {{ {group_n}, {group_k}, {m_align}, {n_align}, {k_align} }} }},  \\
"""

        def _n_align(instance):
            # Mirrors _build_a8w8_mxscale_bmm_plan: wave8n2 spans two B_N tiles.
            doubled = instance.kernel_tag == "a8w8_mxscale_bmm_wave8n2"
            return instance.B_N * (2 if doubled else 1)

        rows = sorted(
            (
                kid,
                instance.name,
                instance.GROUP_N,
                instance.GROUP_K,
                instance.m_align,
                _n_align(instance),
                instance.B_K,
            )
            for kid, instance in kernels_dict.items()
            if kid.family == "a8w8_mxscale_bmm" and "fp32_t" in instance.output_dtypes
        )

        def emit(f, macro, fmt, fields):
            f.write(f"#define {macro} \\\n")
            for index, row in enumerate(rows):
                line = fmt.format(**fields(row))
                if index == len(rows) - 1:
                    line = line.rstrip().rstrip("\\").rstrip() + "\n"
                f.write(line)
            f.write("\n")

        with open_if_changed(
            os.path.join(self.working_path, "opus_bmm_mxscale_kid_dispatch.h")
        ) as f:
            f.write(header)
            f.write(f"#define GENERATE_BMM_MXSCALE_KID_DISPATCH_SIZE {len(rows)}\n")
            emit(
                f,
                "GENERATE_BMM_MXSCALE_KID_DISPATCH(CTYPE)",
                entry,
                lambda r: {
                    "kid": f"{{ {r[0].cu_num}, {r[0].kid} }}",
                    "kernel_name": r[1],
                },
            )
            emit(
                f,
                "GENERATE_BMM_MXSCALE_KID_GROUPS",
                group_entry,
                lambda r: {
                    "kid": f"{{ {r[0].cu_num}, {r[0].kid} }}",
                    "group_n": r[2],
                    "group_k": r[3],
                    "m_align": r[4],
                    "n_align": r[5],
                    "k_align": r[6],
                },
            )

    def gen_manifest_head(self, kernels_dict):
        # Forward declarations for every launcher symbol the dispatcher references.
        MANIFEST_HEAD = """#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"
#include <cstdlib>
#include <optional>
"""
        MANIFEST_BLOCKSCALE = """
template <typename D_C>
void
{kernel_name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale);
"""
        MANIFEST_BLOCKSCALE_BPRESHUFFLE = """
template <typename D_C>
void
{kernel_name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    aiter_tensor_t &Y{workspace_param});
"""
        # a8w8 noscale (3 args, no splitK) has its own exact-kid table.
        MANIFEST_NOSCALE_3ARG = """
template <typename D_C>
void
{kernel_name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y);
"""
        # Non-workspace a16w16 launchers keep the existing five-argument ABI.
        MANIFEST_A16W16 = """
template <typename D_C>
void
{kernel_name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    std::optional<aiter_tensor_t> bias,
    int splitK);
"""
        # External-workspace launchers receive a caller-owned typed tensor.
        # This covers both two-stage reducers and gfx1250 fused in-cluster
        # reduction.
        MANIFEST_A16W16_WORKSPACE = """
template <typename D_C>
void
{kernel_name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &workspace,
    std::optional<aiter_tensor_t> bias,
    int splitK);
"""
        MANIFEST_BMM_MXSCALE = """
template <typename D_C>
void
{kernel_name}(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int splitK);
"""
        parts = [MANIFEST_HEAD]
        for k in kernels_dict.values():
            # A8W8 MXFP8 and A4W4 launchers take the same arguments as the MXFP8 BMM ones.
            if (
                k.kernel_tag.startswith("a8w8_mxscale_bmm_")
                or k.kernel_tag in A8W8_MXFP8_TAGS
                or k.kernel_tag in A8W8_MXFP8_BPRESHUFFLE_TAGS
                or k.kernel_tag in A4W4_BPRESHUFFLE_TAGS
                or k.kernel_tag in A4W4_TAGS
            ):
                parts.append(MANIFEST_BMM_MXSCALE.format(kernel_name=k.name))
            elif k.kernel_tag in SPLITK_TAGS:
                parts.append(MANIFEST_A16W16_WORKSPACE.format(kernel_name=k.name))
            elif k.kernel_tag in A16W16_KID_DISPATCH_TAGS:
                parts.append(MANIFEST_A16W16.format(kernel_name=k.name))
            elif k.kernel_tag == "a8w8":
                parts.append(MANIFEST_NOSCALE_3ARG.format(kernel_name=k.name))
            elif k.kernel_tag == "a8w8_scale":
                parts.append(MANIFEST_BLOCKSCALE.format(kernel_name=k.name))
            elif k.kernel_tag == "a8w8_blockscale_mxfp8":
                parts.append(
                    MANIFEST_BLOCKSCALE_BPRESHUFFLE.format(
                        kernel_name=k.name, workspace_param=""
                    )
                )
            elif k.kernel_tag in A8W8_BPRESHUFFLE_TAGS:
                workspace_param = (
                    ",\n    aiter_tensor_t &workspace"
                    if _is_bpreshuffle_workspace_instance(k)
                    else ""
                )
                parts.append(
                    MANIFEST_BLOCKSCALE_BPRESHUFFLE.format(
                        kernel_name=k.name, workspace_param=workspace_param
                    )
                )
            else:
                raise ValueError(f"no manifest ABI for kernel tag {k.kernel_tag!r}")
        # Every TU includes this header, so rewriting it unconditionally would
        # invalidate the whole build even when the manifest is identical.
        write_if_changed(
            os.path.join(self.working_path, "opus_gemm_manifest.h"), "".join(parts)
        )

    # -- Per-pass TU emission -- Replaces the old "one .cpp per (kid, dtype)" scheme.

    def _emit_fused_host_tu(self):
        """Emit per-arch HOST translation units (one .cu per arch).

        Splitting by arch lets each TU's reduce-kernel forward decl match
        its arch's launcher emit signature.
        In mixed-arch builds (GPU_ARCHS=gfx942;gfx950) a single host TU
        would force one signature for both arches -> no matching function
        for the other arch's launcher -> link / compile fail.

        Per-arch buckets also keep impl-include sets disjoint: gfx950 TU
        only #includes gfx950 kid impl .cuh, etc. ODR clashes between
        same-named layout helpers in different pipeline headers are
        naturally avoided.

        This TU needs no arch guard: it is host-pass only, so a mixed
        build's device passes already see nothing here.
        """

        host_by_arch = {}
        for row in self._host_instantiations:
            arch = _kid_name_arch(row["kid_name"])
            host_by_arch.setdefault(arch, []).append(row)

        for arch, rows in host_by_arch.items():
            impl_includes = sorted({row["kid_name"] for row in rows})
            host_body = "".join(row["host_decl"] for row in rows)
            reduce_abi = SPLITK_REDUCE_ABI_MAP[arch]
            extra_reduce = SPLITK_REDUCE_EXTRA_MAP.get(arch, {})
            extra_forward_decls = extra_reduce.get("forward_decls", lambda: "")()
            extra_template_params = reduce_abi.get(
                "forward_decl_extra_template_params", ""
            )
            forward_decls = (
                "// Forward declaration only. Specialisations live in per-arch device TUs.\n"
                f"{reduce_abi['forward_decl_include']}"
                "template<int VEC_, int BLOCK_, typename D_OUT,\n"
                "         bool HAS_BIAS_, typename D_BIAS_,\n"
                f"         bool HAS_OOB_{extra_template_params}>\n"
                f"__global__ void {reduce_abi['kernel']}(\n"
                f"    {reduce_abi['ws_arg']}, D_OUT* c_out,\n"
                "    int split_k, int M, int N, int batch,\n"
                "    int padded_M, int padded_N,\n"
                "    const D_BIAS_* bias, int stride_bias_batch);\n"
                f"{extra_forward_decls}"
            )
            contents = (
                "// SPDX-License-Identifier: MIT\n"
                "// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.\n"
                "//\n"
                f"// Auto-generated per-arch host TU ({arch}). See gen_instances.py:_emit_fused_host_tu.\n"
                "#ifndef __HIP_DEVICE_COMPILE__\n"
                "#define OPUS_FUSED_HOST_TU 1\n"
                '#include "aiter_tensor.h"\n'
                '#include "aiter_stream.h"\n'
                "#include <optional>\n"
                + forward_decls
                + "".join(f'#include "impl/{name}.cuh"\n' for name in impl_includes)
                + host_body
                + "#endif // host pass only\n"
            )
            write_if_changed(
                os.path.join(self.instances_path, f"all_instances_host_{arch}.cu"),
                contents,
            )

    def _emit_device_tus(self):
        """Emit one device-only .device.cu per (kid, dtype).

        Each .cu includes the kid's pipeline header (so the kernel
        template body is visible) and explicitly instantiates the
        kernel template. The companion fused host TU's <<<...>>> calls
        end up referencing host stubs that the linker resolves to the
        instantiations here.

        This TU does not include torch -- it doesn't need to, because
        the host pass only sees `template __global__ void k<...>(...)`
        which doesn't depend on any libtorch type. Skipping the torch
        parse on host pass drops each device TU's compile to ~1.5s
        (down from ~13s when torch was forced in).

        Both the #include and the instantiations sit behind the kid's own
        arch guard, so a mixed build's other device passes see an empty TU
        (see _own_arch_device_pass_guard).
        """
        for row in self._device_instantiations:
            name = row["kid_name"]
            dtype = row["dtype"]
            guard_open, guard_close = _own_arch_device_pass_guard(_kid_name_arch(name))
            # Include the kid's .cuh -- it transitively pulls in the full pipeline header (because
            # OPUS_FUSED_HOST_TU is NOT defined here) an...
            contents = (
                "// SPDX-License-Identifier: MIT\n"
                "// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.\n"
                "//\n"
                "// Auto-generated. Do not edit. See gen_instances.py:_emit_device_tus.\n"
                "//\n"
                "// Device-only translation unit for one (kid, dtype) pair.\n"
                "// Keep both JIT and prebuild host passes on the minimal branch --\n"
                "// no torch and no full HIP runtime.\n"
                "#ifndef __HIPCC_RTC__\n"
                "#define __HIPCC_RTC__ 1\n"
                "#endif\n"
                + guard_open
                + f'#include "impl/{name}.cuh"\n'
                + row["device_decl"]
                + guard_close
            )
            write_if_changed(
                os.path.join(self.instances_path, f"{name}_C{dtype}.device.cu"),
                contents,
            )

    def _emit_splitk_reduce_tu(self):
        """Emit a single splitk_reduce.device.cu carrying the 4 reduce
        kernel specialisations (D_OUT bf16/fp32 x HAS_BIAS true/false).

        Why a dedicated TU: each splitk kid's fused-host launcher body
        does <<<...>>> on all 4 reduce specialisations to handle every
        Y dtype / bias combination at runtime. That used to inline the
        4 `template __global__` instantiations into every splitk kid's
        device.cu (see _gen_flatmm_splitk_instance comment). The linker
        deduped the resulting weak symbols, but each splitk TU still
        paid the full RA + ISA-emit cost on its own compile -- ~0.4s
        wall per TU x 23 splitk TUs = ~9s of duplicated CPU work that
        also lengthened each TU's individual wall and tightened the
        ninja schedule on the slowest splitk kid.

        Centralising them here means:
          * each splitk device.cu only carries its own main-kernel
            instantiation (~50% smaller .o, ~0.3-0.5s less wall each),
          * one new tiny TU compiles the 4 reduces in ~1s wall total,
          * link still works because the reduce symbols are __global__
            (the host stubs the fused TU emits are linked against this
            single TU's GPU code, not against per-splitk-TU copies).

        The reduce kernel template lives in splitk_reduce_{arch}.cuh,
        with one header per arch. gfx950 keeps the legacy
        `splitk_reduce_kernel` name; gfx942 names its baseline path
        `splitk_reduce_kernel_fallback` because exact-N row-block reduce
        is the preferred fast path when its constraints hold.
        """
        # Bucket present archs from splitk kids.
        present_archs = {
            row["splitk_reduce_arch"]
            for row in self._device_instantiations
            if row.get("splitk_reduce_arch") in SPLITK_REDUCE_ARCHES
        }
        present_archs.update(
            _kid_name_arch(row["kid_name"])
            for row in self._host_instantiations
            if row.get("uses_splitk_reduce", False)
        )
        for row in self._device_instantiations:
            name = row["kid_name"]
            if row.get("uses_splitk_reduce", False):
                present_archs.add(_kid_name_arch(name))
                continue
            for arch_prefix in SPLITK_REDUCE_ARCHES:
                if f"opus_gemm_{arch_prefix}_splitk_" in name:
                    present_archs.add(arch_prefix)
                    break
            else:
                if "splitk" in name:
                    present_archs.add(LEGACY_OPUS_ARCH)

        # Emit one reduce device TU per arch.
        for reduce_arch in sorted(present_archs):
            reduce_header = (
                "gfx942/a16w16/splitk_reduce_gfx942.cuh"
                if reduce_arch == "gfx942"
                else f"{reduce_arch}/splitk_reduce_{reduce_arch}.cuh"
            )
            reduce_abi = SPLITK_REDUCE_ABI_MAP[reduce_arch]
            ws_ptr_type = reduce_abi["ws_type"]
            reduce_kernel = reduce_abi["kernel"]
            if reduce_arch == "gfx1250":
                reduce_vec, reduce_block = 8, 128
                reduce_split_ks = tuple(range(17))
                reduce_workspace_types = ("__bf16", "float")
            else:
                reduce_vec, reduce_block = 16, 64
                reduce_split_ks = (None,)
                reduce_workspace_types = (None,)
            guard_open, guard_close = _own_arch_device_pass_guard(reduce_arch)
            contents = (
                "// SPDX-License-Identifier: MIT\n"
                "// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.\n"
                "//\n"
                f"// Auto-generated per-arch reduce TU ({reduce_arch}). See gen_instances.py:_emit_splitk_reduce_tu.\n"
                "#ifndef __HIPCC_RTC__\n"
                "#define __HIPCC_RTC__ 1\n"
                "#endif\n"
                + guard_open
                + f'#include "{reduce_header}"\n'
                + "".join(
                    _splitk_reduce_baseline_instantiations(
                        reduce_kernel,
                        ws_ptr_type,
                        has_oob,
                        reduce_vec,
                        reduce_block,
                        reduce_split_ks,
                        reduce_workspace_types,
                    )
                    for has_oob in reduce_abi["baseline_has_oob"]
                )
            )
            extra_reduce = SPLITK_REDUCE_EXTRA_MAP.get(reduce_arch, {})
            contents += extra_reduce.get("device_instantiations", lambda: "")()
            contents += guard_close
            write_if_changed(
                os.path.join(
                    self.instances_path, f"splitk_reduce_{reduce_arch}.device.cu"
                ),
                contents,
            )

    def gen_instances(self, kernels_dict):
        """Regenerate launchers, manifests and exact-kid tables."""
        by_symbol = {}
        for instance in kernels_dict.values():
            previous = by_symbol.setdefault(instance.name, instance)
            if previous != instance:
                raise ValueError(
                    f"different configurations share launcher symbol {instance.name}"
                )
        # A rerun in an existing blob directory must not leave removed or
        # renamed generated policy headers behind.
        for legacy_header in (
            "opus_gemm_lookup.h",
            "opus_gemm_a16w16_tune_lookup.h",
            "opus_gemm_a8w8_tune_lookup.h",
            "opus_bmm_mxscale_tune_lookup.h",
        ):
            Path(self.working_path, legacy_header).unlink(missing_ok=True)

        # Generate in place and prune afterwards instead of wiping these two
        # trees: an rmtree hands every surviving file a fresh mtime, which made
        # ninja recompile all ~670 opus TUs on every rebuild even when the
        # generated text was byte-identical.
        reset_written_paths()
        os.makedirs(self.impl_path, exist_ok=True)
        os.makedirs(self.instances_path, exist_ok=True)

        # Reset the instantiation accumulators so reruns under the same
        # codegen object don't double-emit.
        self._host_instantiations = []
        self._device_instantiations = []

        for k in by_symbol.values():
            self.gen_instance(k)

        # Emit one fused HOST TU + N device TUs (one per kid, dtype) + one dedicated splitk_reduce.device.cu.
        self._emit_fused_host_tu()
        self._emit_device_tus()
        # Only emit the standalone reduce TU if the build actually has a splitk kid (otherwise the fused
        # host TU will never reference any...
        needs_reduce_tu = any(
            row.get("splitk_reduce_arch") in SPLITK_REDUCE_ARCHES
            or ("flatmm_splitk" in row["kid_name"])
            or ("_splitk_" in row["kid_name"])
            or row.get("uses_splitk_reduce", False)
            for row in self._device_instantiations
        ) or any(
            row.get("uses_splitk_reduce", False) for row in self._host_instantiations
        )
        if needs_reduce_tu:
            self._emit_splitk_reduce_tu()

        self.gen_manifest_head(by_symbol)
        self.gen_a16w16_kid_dispatch(kernels_dict)
        self.gen_a16w16_grouped_kid_table()
        self.gen_a4w4_grouped_kid_table()
        self.gen_a8w8_blockscale_grouped_kid_table()
        self.gen_a8w8_kid_dispatch(kernels_dict)
        self.gen_a4w4_kid_dispatch(kernels_dict)
        self.gen_bmm_mxscale_kid_dispatch(kernels_dict)

        # Kids that left the compile set must not leave a source behind.
        prune_unwritten(self.impl_path)
        prune_unwritten(self.instances_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="generate",
        description="gen API for opus GEMM kernel instances",
    )

    parser.add_argument(
        "-w",
        "--working_path",
        default="./",
        required=False,
        help="the path where all the blobs are going to be generated",
    )

    parser.add_argument(
        "--tune",
        action="store_true",
        default=False,
        help="generate all kernel instances for tuning (exact-kid dispatch)",
    )

    parser.add_argument(
        "--kernel_tag",
        default=None,
        required=False,
        help="filter kernels by tag (e.g. a16w16, a16w16_flatmm, a16w16_flatmm_splitk, a8w8, a8w8_scale)",
    )

    parser.add_argument(
        "--tune_files",
        default=None,
        required=False,
        help=(
            "Colon-separated paths or glob patterns for tuned GEMM CSVs, "
            "including BF16 and MXFP8 bpreshuffle tables. Explicit files "
            "must exist; unmatched model glob patterns are optional. Each "
            "file is filtered by `libtype == 'opus'`; surviving rows "
            "contribute their `solidx`/`kernelId` only to the subset-compile "
            "set S. Runtime callers provide the final kid explicitly. "
            "Without this flag the module is generated from the sidecar, "
            "per-arch default compile floor, and mandatory family kids."
        ),
    )

    parser.add_argument(
        "--compiled_kids_sidecar",
        default=None,
        required=False,
        help=(
            "Path to the subset-compile sidecar (JSON list of family/gfx/CU/local-kid strings). "
            "Defaults to {working_path}/compiled_kids.json. The sidecar "
            "captures the union of CSV opus rows + previous sidecar "
            "contents + extra kids + DEFAULT_COMPILED_KIDS and mandatory "
            "family kids. JIT supplies a "
            "staged copy and publishes it after successful compilation. "
            "Tuners pass new candidates with --extra_kernel_keys."
        ),
    )

    parser.add_argument(
        "--extra_kernel_keys",
        nargs="*",
        action="extend",
        default=[],
        help="Additional family/gfx/CU/local-kid identities to compile.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=[],
        help="Explicit gfx/CU build targets, e.g. gfx950/128 gfx950/256.",
    )

    # Legacy --tune_file alias kept for backward compat with any existing
    # invocations / scripts. Treated as `--tune_files <path>`.
    parser.add_argument(
        "--tune_file",
        default=None,
        required=False,
        help="[DEPRECATED] alias for --tune_files (single path). Use --tune_files instead.",
    )

    args = parser.parse_args()
    targets = _build_targets_standalone(args.targets)
    requested_keys = {KernelKey.decode(value) for value in args.extra_kernel_keys}
    if args.tune_files is None and args.tune_file is not None:
        args.tune_files = args.tune_file

    TAG_TO_LIST = {
        "a8w8_blockscale_mxscale_gemm_bpreshuffle": a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list,
        "a8w8_blockscale_mxfp8": a8w8_blockscale_mxfp8_kernels_list,
        "a8w8_scale": a8w8_scale_kernels_list,
        "a8w8": a8w8_kernels_list,
        "a16w16": a16w16_kernels_list,
        "a16w16_flatmm": a16w16_flatmm_kernels_list,
        "a16w16_flatmm_splitk": a16w16_flatmm_splitk_kernels_list,
        "a16w16_mono_tile": a16w16_mono_tile_kernels_list,
        "gfx942_nosplit": gfx942_nosplit_kernels_list,
        "gfx942_splitk": gfx942_splitk_kernels_list,
        "gfx942_a8w8": gfx942_a8w8_kernels_list,
        "a16w16_cluster_tdm_splitk_ws": gfx1250_kernels_list,
        "a16w16_clusterlaunch_tdm_splitk_ws": gfx1250_clusterlaunch_kernels_list,
        "a16w16_clusterlaunch_tdm_splitk_fuse": gfx1250_splitk_fuse_kernels_list,
        "a16w16_4wave": {
            kid: instance
            for kid, instance in a16w16_co_kernels_list.items()
            if instance.kernel_tag == "a16w16_4wave"
        },
        "a16w16_4wave_ws": {
            kid: instance
            for kid, instance in a16w16_co_kernels_list.items()
            if instance.kernel_tag == "a16w16_4wave_ws"
        },
        "a16w16_4wave_co": {
            kid: instance
            for kid, instance in gfx1250_4wave_co_kernels_list.items()
            if instance.kernel_tag == "a16w16_4wave_co"
        },
        "a16w16_4wave_wl_co": {
            kid: instance
            for kid, instance in gfx1250_4wave_co_kernels_list.items()
            if instance.kernel_tag == "a16w16_4wave_wl_co"
        },
        "a16w16_4wave_wlr_co": {
            kid: instance
            for kid, instance in gfx1250_4wave_co_kernels_list.items()
            if instance.kernel_tag == "a16w16_4wave_wlr_co"
        },
    }

    def _expand_tune_paths(spec):
        out = []
        seen = set()
        if not spec:
            return out
        for pat in str(spec).split(os.pathsep):
            pat = pat.strip()
            if not pat:
                continue
            matches = sorted(glob.glob(pat))
            if not matches and not glob.has_magic(pat):
                parser.error(f"tuned file not found: {pat}")
            for path in matches:
                if path in seen:
                    continue
                seen.add(path)
                out.append(path)
        return out

    # Only the kernels enabled on the target's CU count are emitted for it.
    available = {
        KernelKey(family, gfx, cu, kid): instance
        for gfx, cu in targets
        for family, arches in KERNEL_REGISTRY.items()
        if _registry_arch(gfx) in arches
        for kid, instance in get_registry(family, gfx, cu, enabled_only=True).items()
    }
    csv_keys = set()
    for path in _expand_tune_paths(args.tune_files):
        try:
            df = pd.read_csv(path)
        except (pd.errors.EmptyDataError, FileNotFoundError):
            continue
        if "libtype" not in df:
            continue
        for row in df[df["libtype"].eq("opus")].to_dict("records"):
            try:
                value = pd.to_numeric(row.get("solidx"), errors="coerce")
                if pd.notna(value):
                    family = "a16w16"
                else:
                    value = pd.to_numeric(row.get("kernelId"), errors="coerce")
                    if pd.notna(row.get("b")):
                        family = "a8w8_mxscale_bmm"
                    elif pd.notna(row.get("scaleAB")):
                        scale_ab = str(row["scaleAB"]).strip().lower() in ("true", "1")
                        family = "a8w8_blockscale" if scale_ab else "a8w8"
                    else:
                        family = "a8w8_blockscale_bpreshuffle"
                key = KernelKey(family, str(row["gfx"]), int(row["cu_num"]), int(value))
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
            if (key.gfx, key.cu_num) not in targets:
                continue
            instance = available.get(key)
            name = str(row.get("kernelName", ""))
            if instance is None or (
                name not in ("", "nan", "None") and name != instance.name
            ):
                continue
            csv_keys.add(key)
    sidecar_path = args.compiled_kids_sidecar or os.path.join(
        args.working_path, "compiled_kids.json"
    )
    sidecar_keys = set()
    try:
        document = json.loads(Path(sidecar_path).read_text())
        if isinstance(document, list) and all(
            isinstance(value, str) for value in document
        ):
            sidecar_keys = {KernelKey.decode(value) for value in document}
    except (OSError, ValueError, TypeError, KeyError):
        pass
    defaults = {
        key for gfx, cu in targets for key in default_compiled_keys(gfx, cu)
    } & available.keys()
    # Select the gfx950 MXFP8 sweep from tuned rows, successful sidecars and
    # explicit requests. Full sweep generation remains available via --tune.
    mandatory = {
        key
        for key in available
        if key.family != "a16w16"
        and not (key.gfx == "gfx950" and key.family == "a8w8_blockscale_bpreshuffle")
    }
    selected = (
        csv_keys | sidecar_keys | requested_keys | defaults | mandatory
    ) & available.keys()
    if args.tune:
        selected = set(available)
    if args.kernel_tag:
        tag_list = TAG_TO_LIST.get(args.kernel_tag, {})
        tag_keys = {
            key
            for key, instance in available.items()
            if key.kid in tag_list and instance.name == tag_list[key.kid].name
        }
        if tag_keys:
            selected = (selected & tag_keys) | defaults | mandatory
    missing = requested_keys - selected
    if missing:
        parser.error(
            f"requested local kernels are unavailable: {sorted(key.encode() for key in missing)}"
        )
    # OPUS_BUILD_HAS_* tells C which kernel family is compiled; A0 compiles
    # the gfx1250 family, so emit GFX1250 (not an invalid hyphenated STRICT name).
    target_arches = {_registry_arch(gfx) for gfx, cu in targets}
    Path(args.working_path).mkdir(parents=True, exist_ok=True)
    write_if_changed(
        os.path.join(args.working_path, "opus_build_archs.h"),
        "// SPDX-License-Identifier: MIT\n"
        "// Auto-generated. See gen_instances.py.\n"
        "#pragma once\n"
        + "".join(
            f"#define OPUS_BUILD_HAS_{gfx.upper()} 1\n" for gfx in sorted(target_arches)
        ),
    )
    print(
        f"[opus gen_instances] targets={targets}, routes={len(selected)}, "
        f"symbols={len({available[key].name for key in selected})}"
    )
    codegen = opus_gemm_codegen(
        args.working_path,
        args.tune,
        num_xcd=_gfx950_num_xcd(targets, targets_from_cli=bool(args.targets)),
    )
    codegen.gen_instances({key: available[key] for key in sorted(selected)})
    Path(sidecar_path).parent.mkdir(parents=True, exist_ok=True)
    Path(sidecar_path).write_text(
        json.dumps(sorted(key.encode() for key in selected)) + "\n"
    )
