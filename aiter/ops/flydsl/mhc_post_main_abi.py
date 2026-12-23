# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete BF16 reduce_mode=0 main post ABI and native dispatch."""
from functools import lru_cache
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from .main_contract_device import device_attributes
from .kernels.tensor_shim import _run_compiled, current_raw_stream
from .kernels.mhc_post_main_abi import build_post_main_abi

def device_limits(index):
    _, cu_count, max_threads = device_attributes(index)
    return cu_count, max_threads

@lru_cache(maxsize=1024)
def pick_kblocks(m, hidden_size, cu_count, max_threads):
    # Frozen mhc_post_pick_kblocks, including its ratio scoring and tie rule.
    nblk = hidden_size // 1024
    wgs = max(1, max_threads // 128)
    target = max(1, cu_count * wgs // m)
    best, best_score = 1, None
    for k in range(1, nblk + 1):
        if nblk % k:
            continue
        score = k * 1024 // target if k >= target else target * 1024 // k
        if best_score is None or score <= best_score:
            best, best_score = k, score
    return best

@lru_cache(maxsize=256)
def _pointer_arguments(addresses):
    # Cache value wrappers, never tensors or a mutable launch-argument buffer.
    # The caller rereads all current tensor addresses before this lookup.
    pointers = tuple(flyc.from_c_void_p(fx.BFloat16, p, assumed_align=16) for p in addresses[:3])
    pointers = pointers + tuple(flyc.from_c_void_p(fx.Float32, p, assumed_align=4) for p in addresses[3:])
    pre = flyc.from_c_void_p(fx.Float32, None, assumed_align=4)
    return pointers, pre

@lru_cache(maxsize=64)
def _stream_argument(raw_stream):
    # The raw current-stream query stays in the public caller on every call.
    return fx.Stream(raw_stream)

def launch_post_main_abi(
    out: torch.Tensor,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    store_nt: int = -1,
    res_preshuffle: bool = False,
) -> None:
    if res_preshuffle:
        from ..mhc import mhc_res_shuffle_enabled, mhc_res_unshuffle

        if mhc_res_shuffle_enabled(residual.size(0)):
            residual = mhc_res_unshuffle(residual)
    m, hc_mult, hidden_size = residual.shape
    with torch.cuda.device(residual.device):
        index = residual.device.index
        cu_count, max_threads = device_limits(index)
        kblocks = pick_kblocks(m, hidden_size, cu_count, max_threads)
        sub_hidden_size = hidden_size // kblocks
        use_nt = m > 8 * cu_count if store_nt < 0 else store_nt != 0
        launch = build_post_main_abi(index, use_nt, single_stage=(sub_hidden_size == 1024))
        tensors = (out, x, residual, post_layer_mix, comb_res_mix)
        addresses = tuple(t.data_ptr() for t in tensors)
        # Captured BF16 allocations are aligned; keep the native fallback for
        # public calls whose addresses cannot satisfy the alignment promise.
        pointers, pre = _pointer_arguments(addresses)
        stream = current_raw_stream(residual.device)
        scalar_args = (m, hidden_size, x.stride(0), residual.stride(0), sub_hidden_size)
        _run_compiled(launch, *pointers, *scalar_args, pre, _stream_argument(stream))

def try_post_main_abi(out, x, residual, post_layer_mix, comb_res_mix, store_nt=-1):
    if residual.shape[1:] != (4, 5120) or x.dtype != torch.bfloat16:
        return False
    addresses = tuple(t.data_ptr() for t in (out, x, residual, post_layer_mix, comb_res_mix))
    if any(p % 16 for p in addresses[:3]) or any(p % 4 for p in addresses[3:]):
        return False
    launch_post_main_abi(out, x, residual, post_layer_mix, comb_res_mix, store_nt)
    return True
