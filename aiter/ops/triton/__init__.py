# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib.abc
import importlib.util
import sys
import warnings
from types import SimpleNamespace

# Try to import quant module
try:
    from aiter.ops.triton import quant
except (ImportError, AttributeError):
    quant = None

# Import the comms package. Its Iris-based primitives exist only when Iris is installed.
try:
    from aiter.ops.triton import comms
except ImportError:
    comms = None

IRIS_COMM_AVAILABLE = comms is not None and comms.IRIS_COMM_AVAILABLE
if IRIS_COMM_AVAILABLE:
    # Re-export communication primitives at this level for convenience
    from aiter.ops.triton.comms import (  # noqa: F401  deliberate re-export for convenience
        IrisCommContext,
        all_gather,
        reduce_scatter,
        reduce_scatter_rmsnorm_quant_all_gather,
    )

__all__ = []
if quant is not None:
    __all__.append("quant")

if IRIS_COMM_AVAILABLE:
    __all__.extend(
        [
            "IRIS_COMM_AVAILABLE",
            "IrisCommContext",
            "all_gather",
            "comms",
            "reduce_scatter",
            "reduce_scatter_rmsnorm_quant_all_gather",
        ]
    )

"""
These following help implement backward-compatibility
for modules that were reorganized so that external repos (like sglang for example),
which depend on the old module names, can still import it the old "way" of importing.
"""
# Paths that only exist for backward compatibility and are on their way out.
_DEPRECATED_COMPAT_PATHS = (
    "gluon.gemm_a8w8",
    "gluon.gemm_a8w8_blockscale",
    "gluon.gemm_afp4wfp4",
)


def _warn_if_deprecated(name, new_path):
    if name in _DEPRECATED_COMPAT_PATHS:
        warnings.warn(
            f"aiter.ops.triton.{name} has moved to {new_path}; this path "
            "will be removed in a future release.",
            DeprecationWarning,
            stacklevel=3,
        )


# This is a mapping of the old module names to the new module names
_BACKWARD_COMPAT_MAP = {
    # Batched GEMM modules (gemm/batched/)
    "batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant": "gemm.batched.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant",
    "batched_gemm_a16wfp4": "gemm.batched.batched_gemm_a16wfp4",
    "batched_gemm_a8w8": "gemm.batched.batched_gemm_a8w8",
    "batched_gemm_afp4wfp4_pre_quant": "gemm.batched.batched_gemm_afp4wfp4_pre_quant",
    "batched_gemm_afp4wfp4": "gemm.batched.batched_gemm_afp4wfp4",
    "batched_gemm_bf16": "gemm.batched.batched_gemm_bf16",
    # Basic GEMM modules (gemm/basic/)
    "gemm_a16w16_agnostic": "gemm.basic.gemm_a16w16_agnostic",
    "gemm_a16w16_atomic": "gemm.basic.gemm_a16w16_atomic",
    "gemm_a16w16_gated": "gemm.basic.gemm_a16w16_gated",
    "gemm_a16w16": "gemm.basic.gemm_a16w16",
    "gemm_a16w8_blockscale": "gemm.basic.gemm_a16w8_blockscale",
    "gemm_a16wfp4": "gemm.basic.gemm_a16wfp4",
    "gemm_a8w8_blockscale": "gemm.basic.gemm_a8w8_blockscale",
    "gemm_a8w8_per_token_scale": "gemm.basic.gemm_a8w8_per_token_scale",
    "gemm_a8w8": "gemm.basic.gemm_a8w8",
    "gluon.gemm_a8w8": "gemm.basic.gemm_a8w8",
    "gluon.gemm_a8w8_blockscale": "gemm.basic.gemm_a8w8_blockscale",
    "gemm_a8wfp4": "gemm.basic.gemm_a8wfp4",
    "gemm_afp4wfp4_pre_quant_atomic": "gemm.basic.gemm_afp4wfp4_pre_quant_atomic",
    "gemm_afp4wfp4": "gemm.basic.gemm_afp4wfp4",
    "gluon.gemm_afp4wfp4": "gemm.basic.gemm_afp4wfp4",
    # Feed-forward modules (gemm/feed_forward/)
    "ff_a16w16_fused_gated": "gemm.feed_forward.ff_a16w16_fused_gated",
    "ff_a16w16_fused_ungated": "gemm.feed_forward.ff_a16w16_fused_ungated",
    "ff_a16w16": "gemm.feed_forward.ff_a16w16",
    # Fused GEMM modules (gemm/fused/)
    "fused_gemm_a8w8_blockscale_a16w16": "gemm.fused.fused_gemm_a8w8_blockscale_a16w16",
    "fused_gemm_a8w8_blockscale_mul_add": "gemm.fused.fused_gemm_a8w8_blockscale_mul_add",
    "fused_gemm_afp4wfp4_a16w16": "gemm.fused.fused_gemm_afp4wfp4_a16w16",
    "fused_gemm_afp4wfp4_mul_add": "gemm.fused.fused_gemm_afp4wfp4_mul_add",
    "fused_gemm_afp4wfp4_split_cat": "gemm.fused.fused_gemm_afp4wfp4_split_cat",
    "fused_gemm_a8w8_blockscale_split_cat": "gemm.fused.fused_gemm_a8w8_blockscale_split_cat",
    # Grouped GEMM modules (gemm/grouped/)
    "gmm": "gemm.grouped.gmm",
    # Attention modules (attention/)
    "chunked_pa_prefill": "attention.chunked_pa_prefill",
    "extend_attention": "attention.extend_attention",
    "fp8_mqa_logits": "attention.fp8_mqa_logits",
    "hstu_attention": "attention.hstu_attention",
    "lean_atten_paged": "attention.lean_atten_paged",
    "mha_fused_bwd": "attention.mha_fused_bwd",
    "mha_onekernel_bwd": "attention.mha_onekernel_bwd",
    "mha_v3": "attention.mha_v3",
    "mha": "attention.mha",
    "mla_decode_rope": "attention.mla_decode_rope",
    "pa_decode": "attention.pa_decode",
    "pa_mqa_logits": "attention.pa_mqa_logits",
    "pa_prefill": "attention.pa_prefill",
    "pod_attention": "attention.pod_attention",
    "prefill_attention": "attention.prefill_attention",
    "unified_attention_sparse_mla": "attention.unified_attention_sparse_mla",
    "unified_attention": "attention.unified_attention",
    # Fusions modules (fusions/)
    "activation": "fusions.activation",
    "_triton_kernels.activation": "_triton_kernels.fusions.activation",
    "fused_kv_cache": "fusions.fused_kv_cache",
    "fused_mul_add": "fusions.fused_mul_add",
    "fused_qk_concat": "fusions.fused_qk_concat",
    "fused_rmsnorm_add": "fusions.fused_rmsnorm_add",
    "normalization.fused_rmsnorm_add": "fusions.fused_rmsnorm_add",
    # MOE modules (moe/)
    "moe_op_gemm_a8w4": "moe.moe_op_gemm_a8w4",
    "moe_op_gemm_a8w8": "moe.moe_op_gemm_a8w8",
    "moe_routing": "moe.moe_routing",
    "quant_moe": "moe.quant_moe",
    # Normalization modules (normalization/)
    "fused_add_rmsnorm_pad": "normalization.fused_add_rmsnorm_pad",
    "fused_rmsnorm_add_rmsnorm": "normalization.fused_rmsnorm_add_rmsnorm",
    "norm": "normalization.norm",
    "rmsnorm": "normalization.rmsnorm",
    # RoPE modules (rope/)
    "fused_qkv_split_qk_norm_rope_cache": "rope.fused_qkv_split_qk_norm_rope_cache",
    "fused_qkv_split_qk_rope": "rope.fused_qkv_split_qk_rope",
    # Utils modules (utils/)
    "common_utils": "utils.common_utils",
    "config_utils": "utils.config_utils",
    "device_info": "utils.device_info",
    "gmm_common": "utils.gmm_common",
    "logger": "utils.logger",
    "mha_kernel_utils": "_triton_kernels.common.mha_kernel_utils",
    "moe_common": "utils.moe_common",
    "types": "utils.types",
    # Quant modules (quant/)
    "fused_fp8_quant": "quant.fused_fp8_quant",
    "fused_mxfp4_quant": "quant.fused_mxfp4_quant",
    # Conv modules (conv/)
    "causal_conv1d": "conv.causal_conv1d",
    "causal_conv1d_update_single_token": "conv.causal_conv1d_update_single_token",
}


def __getattr__(name):
    """
    Handles attribute access to the triton module
    example -
    import aiter.ops.triton
    x = aiter.ops.triton.gemm_afp4wfp4
    """
    if name in _BACKWARD_COMPAT_MAP:
        new_path = f"aiter.ops.triton.{_BACKWARD_COMPAT_MAP[name]}"
        _warn_if_deprecated(name, new_path)
        module = importlib.import_module(new_path)
        sys.modules[f"aiter.ops.triton.{name}"] = module
        return module
    raise AttributeError(f"module 'aiter.ops.triton' has no attribute '{name}'")


class _AliasLoader(importlib.abc.Loader):
    """Gives an old module path the module that is loaded at its new path.

    The module code runs only one time, so a route or custom op that the module
    registers is not registered again under the old name.
    """

    def __init__(self, module):
        self._module = module

    def create_module(self, spec):
        return self._module

    def exec_module(self, module):
        pass


def _backward_compat_find_spec(fullname, path, target=None):
    """
    Handles the import of the triton module
    examples -
     from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
     import aiter.ops.triton.gemm_afp4wfp4
    """
    if fullname.startswith("aiter.ops.triton."):
        name = fullname[len("aiter.ops.triton.") :]
        if name in _BACKWARD_COMPAT_MAP:
            new_path = f"aiter.ops.triton.{_BACKWARD_COMPAT_MAP[name]}"
            _warn_if_deprecated(name, new_path)
            try:
                module = importlib.import_module(new_path)
            except ImportError:
                return None
            return importlib.util.spec_from_loader(
                fullname,
                _AliasLoader(module),
                is_package=hasattr(module, "__path__"),
            )
    return None


# The SimpleNamespace is just to avoid creating a class and then creating an object
# This keeps it simple by letting us treat it like an object and makes it much more readable
sys.meta_path.insert(0, SimpleNamespace(find_spec=_backward_compat_find_spec))
