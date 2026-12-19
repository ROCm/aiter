# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The old import paths of FlyDSL modules that moved into packages.

The MoE launch wrappers moved from ``aiter/ops/flydsl/`` into
``aiter/ops/flydsl/moe/``, and the MoE kernels from ``aiter/ops/flydsl/kernels/``
into ``aiter/ops/flydsl/kernels/moe/``. aiter imports the new paths; code
outside it (ATOM, the vLLM and SGLang plugins, scripts) may still import the
old ones.

An import of an old name, or of a module below an old package, gives the
module loaded at its new name (as ``aiter.ops.triton`` does for its moved
modules). The module runs once: its state (compiled-kernel and AOT caches,
registered entries, ``_run_compiled`` handles) is not duplicated, and a
monkeypatch through either name reaches the one module.

``aiter/ops/flydsl/__init__.py`` installs the finder before it imports any
kernel, ahead of ``source_snapshot``'s, which would otherwise load the file
again under the old name.
"""

import importlib
import importlib.abc
import importlib.util
import sys

_PACKAGE = "aiter.ops.flydsl"

# Old name -> new name, both relative to aiter.ops.flydsl: a module, or a
# package whose modules moved with it.
MOVED = {
    # MoE launch wrappers and entry points
    "comm_fused_moe_host": "moe.comm_fused_moe_host",
    "fhmoe": "moe.fhmoe",
    "fused_moe_fp8_blockscale_gfx942": "moe.fused_moe_fp8_blockscale_gfx942",
    "fused_moe_gfx942": "moe.fused_moe_gfx942",
    "grouped_moe_gfx1250": "moe.grouped_moe_gfx1250",
    "mega_moe_tp": "moe.mega_moe_tp",
    "moe_a16w4_policy": "moe.moe_a16w4_policy",
    "moe_common": "moe.moe_common",
    "moe_kernels": "moe.moe_kernels",
    "moe_sorting": "moe.moe_sorting",
    "mxfp4_gemm1_kernels": "moe.mxfp4_gemm1_kernels",
    "mxfp4_gemm2_kernels": "moe.mxfp4_gemm2_kernels",
    "mxfp4_kname": "moe.mxfp4_kname",
    "mxfp6_moe": "moe.mxfp6_moe",
    # MoE kernel packages
    "kernels.comm_fused_moe": "kernels.moe.comm_fused_moe",
    "kernels.mega_moe": "kernels.moe.mega_moe",
    "kernels.mega_moe_gfx1250": "kernels.moe.mega_moe_gfx1250",
    "kernels.mega_moe_gfx942": "kernels.moe.mega_moe_gfx942",
    "kernels.mega_moe_internode": "kernels.moe.mega_moe_internode",
    "kernels.mega_moe_tp": "kernels.moe.mega_moe_tp",
    "kernels.minimax_m3_moe_prefill": "kernels.moe.minimax_m3_moe_prefill",
    "kernels.moe_2stage_a16wmix": "kernels.moe.moe_2stage_a16wmix",
    "kernels.moe_a8w8_blockscale_gfx942": "kernels.moe.moe_a8w8_blockscale_gfx942",
    "kernels.moe_gemm_2stage": "kernels.moe.moe_gemm_2stage",
    "kernels.mxfp6_moe": "kernels.moe.mxfp6_moe",
    # MoE kernel modules
    "kernels.fhmoe": "kernels.moe.fhmoe",
    "kernels.flydsl_dispatch_combine_intranode_kernel": (
        "kernels.moe.flydsl_dispatch_combine_intranode_kernel"
    ),
    "kernels.flydsl_dispatch_combine_intranode_op": (
        "kernels.moe.flydsl_dispatch_combine_intranode_op"
    ),
    "kernels.mixed_moe_gemm_2stage": "kernels.moe.mixed_moe_gemm_2stage",
    "kernels.mixed_moe_gemm_2stage_common": "kernels.moe.mixed_moe_gemm_2stage_common",
    "kernels.mxfp4_gemm1": "kernels.moe.mxfp4_gemm1",
    "kernels.mxfp4_gemm2": "kernels.moe.mxfp4_gemm2",
    "kernels.mxmoe_dispatcher": "kernels.moe.mxmoe_dispatcher",
    "kernels.mxmoe_gemm_v2": "kernels.moe.mxmoe_gemm_v2",
    "kernels.silu_and_mul_fq": "kernels.moe.silu_and_mul_fq",
    "kernels.swiglu_and_mul": "kernels.moe.swiglu_and_mul",
    "kernels.moe_sorting_herd": "kernels.moe.sorting.moe_sorting_herd",
    "kernels.moe_sorting_kernel": "kernels.moe.sorting.moe_sorting_kernel",
    "kernels.moe_sorting_onewg": "kernels.moe.sorting.moe_sorting_onewg",
    "kernels.moe_apreshuffled_quant_scatter": (
        "kernels.moe.routing.moe_apreshuffled_quant_scatter"
    ),
    "kernels.moe_contiguous_psum": "kernels.moe.routing.moe_contiguous_psum",
    "kernels.moe_fused_route_quant_scatter": (
        "kernels.moe.routing.moe_fused_route_quant_scatter"
    ),
    "kernels.moe_g2l_lut": "kernels.moe.routing.moe_g2l_lut",
    "kernels.moe_herd_route_psum": "kernels.moe.routing.moe_herd_route_psum",
    "kernels.moe_route_maps": "kernels.moe.routing.moe_route_maps",
    "kernels.moe_scatter_copy_preshuffle_scale": (
        "kernels.moe.routing.moe_scatter_copy_preshuffle_scale"
    ),
    "kernels.moe_scatter_copy_token": "kernels.moe.routing.moe_scatter_copy_token",
    "kernels.moe_gather_reduce": "kernels.moe.reduce.moe_gather_reduce",
    "kernels.moe_reduce": "kernels.moe.reduce.moe_reduce",
    "kernels.moe_slots_shared_reduce": "kernels.moe.reduce.moe_slots_shared_reduce",
}


def new_name(fullname: str):
    """The new name of ``fullname`` if it is an old one (a moved module or a
    module below a moved package), else None."""
    if not fullname.startswith(_PACKAGE + "."):
        return None
    parts = fullname[len(_PACKAGE) + 1 :].split(".")
    # A moved package is at most two levels below aiter.ops.flydsl.
    for n in (1, 2):
        new = MOVED.get(".".join(parts[:n]))
        if new is not None:
            return ".".join((_PACKAGE, new, *parts[n:]))
    return None


def moved_attribute(package: str, name: str):
    """A moved module as an attribute of the package it was in (``__getattr__``
    of ``aiter.ops.flydsl`` and ``aiter.ops.flydsl.kernels``), or None."""
    old = f"{package}.{name}"
    if new_name(old) is None or "." in name:
        return None
    return importlib.import_module(old)


class _AliasLoader(importlib.abc.Loader):
    """Gives an old name the module loaded at its new name."""

    def __init__(self, target: str):
        self._target = target
        self._spec = None

    def create_module(self, spec):
        module = importlib.import_module(self._target)
        self._spec = module.__spec__
        return module

    def exec_module(self, module):
        # The import system set the alias spec on the module after
        # create_module: give it back its own, so that importlib.reload and
        # find_spec of the new name still find its file.
        module.__spec__ = self._spec


class _MovedFinder(importlib.abc.MetaPathFinder):
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        new = new_name(fullname)
        if new is None:
            return None
        spec = importlib.util.find_spec(new)
        if spec is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            _AliasLoader(new),
            is_package=spec.submodule_search_locations is not None,
        )


def install() -> None:
    """Put the finder first on ``sys.meta_path`` (once)."""
    if not any(isinstance(f, _MovedFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _MovedFinder())
