# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL decode backend of ``aiter.ops.gemm_op_a4w4.gemm_a4w4``: MXFP4 A and B with
1x32 e8m0 scales, bf16 out, 1 to 64 rows on gfx950. Its kernels are in
``kernels/mxfp4_gemm_decode.py``.

Under ``AITER_USE_A4W4_DECODE_GEMM_FLYDSL=1`` ``gemm_a4w4`` tries this backend before
its tuned table. None from :func:`try_gemm_a4w4_decode` leaves the call to
``gemm_a4w4``'s own route.
"""

import functools
import math

import torch
from torch import Tensor

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

from .kernels.mxfp4_gemm_decode import config_ok
from .kernels.tensor_shim import _run_compiled, current_stream_arg

GFX = "gfx950"
# (gfx, cu_num) of the device the table below was measured on: the pair gemm_a4w4 keys
# its own tuned table with.
TUNED_ON = (GFX, 256)
# (N, K) -> ((largest M, configuration), ...), a configuration being (tile_n, k_waves,
# num_buffers[, a_mode[, k_parts]]) of kernels/mxfp4_gemm_decode.py. Chosen from sweeps
# at M = 1, 2, 4, 8, 16, 24, 32, 40, 48, 56 and 64; an M in between takes the next
# entry's. Up to 16 rows only compile_decode_gemm's configurations were candidates.
# For 34816 columns a tile of 144 or more gives every CU at most one workgroup. A wider
# one reads A fewer times and leaves more CUs idle, which more rows favour. These tiles
# do not divide N.
TUNED = {
    (34816, 5120): (
        (16, (32, 2, 4)),
        (32, (160, 1, 3, "stream")),
        (48, (176, 1, 3, "stream")),
        (64, (192, 1, 3, "stream")),
    ),
    (5120, 17408): (
        (8, (32, 2, 4)),
        (16, (32, 4, 3)),
        (64, (64, 1, 3, "stream", 3)),
    ),
    (5120, 6144): (
        (16, (32, 2, 4)),
        (40, (32, 2, 4, "lds")),
        (64, (32, 2, 3, "stream")),
    ),
    (16384, 5120): (
        (16, (64, 1, 3)),
        (32, (64, 1, 3, "lds")),
        (64, (64, 1, 3, "stream")),
    ),
    (14336, 5120): (
        (16, (64, 1, 3)),
        (32, (64, 1, 3, "lds")),
        (64, (64, 1, 3, "stream")),
    ),
}


def config_for(M: int, N: int, K: int) -> tuple | None:
    """The tuned configuration of a shape. None: a shape the table does not have, or a
    device it was not measured on."""
    for max_m, config in TUNED.get((N, K), ()):
        if M <= max_m:
            if (get_gfx_runtime(), get_cu_num()) != TUNED_ON:
                return None
            return config if config_ok(M, N, K, *config) else None
    return None


@aot_factory("gemm_a4w4_decode")
@functools.cache
def compile_a4w4_decode_gemm(
    M, N, K, tile_n, k_waves, num_buffers, a_mode=None, k_parts=1
):
    from .kernels.mxfp4_gemm_decode import compile_decode_gemm, compile_wide_gemm
    from .kernels.tensor_shim import set_kernarg_preload

    shape = {"M": M, "N": N, "K": K}
    config = {"tile_n": tile_n, "k_waves": k_waves, "num_buffers": num_buffers}
    if a_mode is None:
        launch = compile_decode_gemm(**shape, **config)
    else:
        launch = compile_wide_gemm(**shape, **config, a_mode=a_mode, k_parts=k_parts)
    return set_kernarg_preload(launch, 16)


def run_gemm_a4w4_decode(
    A: Tensor,
    B: Tensor,
    A_scale: Tensor,
    B_scale: Tensor,
    *,
    config: tuple | None = None,
    out: Tensor | None = None,
) -> Tensor | None:
    """``gemm_a4w4(A, B, A_scale, B_scale, dtype=bf16, bpreshuffle=True)`` through the
    kernel, into ``out`` (contiguous bf16 [M, N]) or a new tensor; None where the kernel
    does not take the call. M is the product of A's leading dimensions.

    ``config`` None takes the table's configuration, so only its shapes, on the device
    it was measured on. An explicit one runs any shape ``config_ok`` accepts, on any
    gfx950."""
    M, N, K = math.prod(A.shape[:-1]), B.shape[0], A.shape[-1] * 2
    config = config or config_for(M, N, K)
    if config is None or not config_ok(M, N, K, *config) or get_gfx_runtime() != GFX:
        return None
    dev = A.device
    operands = (A, B, A_scale, B_scale)
    if dev.type != "cuda" or any(
        t.device != dev or t.element_size() != 1 or not t.is_contiguous()
        for t in operands
    ):
        return None
    if (
        B.numel() != N * K // 2
        or A_scale.numel() < K * -(-M // 32)
        or B_scale.numel() < N * K // 32
    ):
        return None
    addresses = [t.data_ptr() for t in operands]
    # what the kernel's 16-byte loads of A and B and 4-byte loads of the scales assume
    if any(address % align for address, align in zip(addresses, (16, 16, 4, 4))):
        return None
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    elif (
        out.shape != (M, N)
        or out.dtype != torch.bfloat16
        or out.device != dev
        or not out.is_contiguous()
    ):
        raise ValueError(f"out must be a contiguous bf16 {(M, N)} on {dev}")
    addresses.append(out.data_ptr())
    if len(config) > 3 and config[3] is not None:  # a_mode: compile_wide_gemm's launch
        # The fp32 partials of a split K (none for k_parts 1). The launch that writes
        # them and the one that reads them run in stream order, and a graph capture
        # records both: no partial outlives the call, so the buffer need not either.
        k_parts = config[4] if len(config) > 4 else 1
        parts = torch.empty(
            (k_parts if k_parts > 1 else 0, M, N), dtype=torch.float32, device=dev
        )
        addresses.append(parts.data_ptr())
    with torch.cuda.device(dev):
        _run_compiled(
            compile_a4w4_decode_gemm.lazy(M, N, K, *config),
            *addresses,
            current_stream_arg(dev),
            specialization_key=dev,
        )
    return out.view(*A.shape[:-1], N)


def try_gemm_a4w4_decode(
    A: Tensor,
    B: Tensor,
    A_scale: Tensor,
    B_scale: Tensor,
    bias: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
    alpha: float | None = 1.0,
    beta: float | None = 0.0,
    bpreshuffle: bool | None = True,
    apreshuffle: bool | None = False,
    global_A_scale: Tensor | None = None,
    global_B_scale: Tensor | None = None,
) -> Tensor | None:
    """``gemm_a4w4`` with its arguments: its [M, N] output, or None where this backend
    does not take the call."""
    if (
        A.dim() != 2
        or dtype != torch.bfloat16
        or not bpreshuffle
        or apreshuffle
        or bias is not None
        or global_A_scale is not None
        or global_B_scale is not None
        or alpha not in (None, 1.0)
        or beta not in (None, 0.0)
    ):
        return None
    return run_gemm_a4w4_decode(A, B, A_scale, B_scale)
