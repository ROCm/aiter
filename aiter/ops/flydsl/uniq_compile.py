# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from flydsl.utils import env

def prewarm_compiled_runtime(handle):
    """Initialize a retained four-stage handle without invoking its launcher.

    FlyDSL 0.5.3 defers ExecutionEngine/GPU-module loading for typed-null
    compilation. It has no public no-launch runtime preparation API. Reuse
    the same locked CallState builder as CompiledFunction.__call__, then
    prepare its thread-local ABI storage; never call the dispatch function.
    Older handles with an already-materialized runtime need no preparation.
    This is called only by four-stage startup, on the handle's CUDA device.
    """
    if handle is None or env.compile.compile_only:
        return
    if getattr(handle, "_runtime_ready", True):
        return
    from flydsl.compiler.jit_function import _call_state_from_spec
    from flydsl.runtime.device_runtime import ensure_compile_runtime_pairing_from_env

    with handle._call_lock:
        if handle._runtime_ready:
            return
        ensure_compile_runtime_pairing_from_env(handle._backend)
        state = handle._call_state
        if state is None:
            state = _call_state_from_spec(
                handle._call_spec, handle._keepalive, handle._call_params)
        if getattr(state._tls, "dispatch", None) is None:
            state._tls.dispatch = state._make_dispatch()
        handle._call_state = state
        handle._runtime_ready = True



def prewarm_native_cluster_fallbacks(device):
    """Prepare plain siblings of native configurations already warmed by the model.

    Native compute GEMM resolves cluster_m from the runtime M grid. A warmed
    cluster_n=1 artifact therefore also needs its plain sibling for arbitrary
    widths. Derive that finite sibling from the existing specialization key;
    no execution width, model tensor, or launch is needed during preparation.
    The model keeps its original runtime selection and native weight layout.
    """
    if env.compile.compile_only:
        return False
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import torch
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as native
    from aiter.ops.flydsl.kernels.tensor_shim import (
        _compile_and_keep, _PRELOAD_COMPILE_LOCK,
    )

    native._lazy_import()
    launcher = native._launch_gemm_a8w8_compute_bound
    with torch.cuda.device(device), _PRELOAD_COMPILE_LOCK:
        cache = getattr(launcher, "_cf_by_specialization", {})
        prepared = False
        for source in tuple(cache):
            # A plain artifact cannot retain multicast columns or fused split-K.
            if (len(source) != 20 or not source[7] or source[8] != 1
                    or source[14]):
                continue
            prepared = True
            key = (*source[:7], False, *source[8:])
            handle = cache.get(key)
            if handle is None:
                tile_n, tile_k, buffers = key[1], key[2], key[6]
                k_class, split_k, scale_block = key[16], key[11], key[10]
                if k_class not in (0, 1, 2):
                    raise ValueError("Unknown native K-loop configuration class")
                # Scalars are runtime ABI placeholders, not specializations.
                k = tile_k * (max(4, buffers) if k_class == 0
                              else 32 if k_class == 1 else 128) * split_k
                pointer = flyc.from_c_void_p(fx.Uint8, 0)
                arguments = (pointer, pointer, pointer, pointer, pointer,
                    0, fx.Stream(None), tile_n, k, k // scale_block, k, tile_n,
                    pointer, 1, *key[:-1], 1, key[-1])
                handle = _compile_and_keep(launcher, *arguments)
                if handle is None:
                    raise RuntimeError("Native fallback precompile returned no handle")
                prewarm_compiled_runtime(handle)
                cache[key] = handle
            else:
                prewarm_compiled_runtime(handle)
        return prepared
