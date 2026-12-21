# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..utility.graph_alloc import capture_scoped_cache, persistent_alloc


@compile_ops(
    "module_gemm_a16w16_asm",
    fc_name="gemm_a16w16_asm",
    ffi_type="ctypes",
)
def _gemm_a16w16_asm(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    semaphore: Tensor,
    bias: Tensor | None = None,
    splitK: int | None = None,
    kernelName: str | None = None,
    bpreshuffle: bool = False,
) -> None: ...


@compile_ops("module_gemm_a16w16_asm", ffi_type="ctypes")
def gemm_a16w16_asm_has_kernel(
    arch: str, N: int, bpreshuffle: bool, add_bias: bool
) -> int:
    """1 when `gemm_a16w16_asm` without a kernelName finds a kernel for N on
    ``arch`` (``get_gfx_runtime()``; the device's when empty), else 0. 0 for
    every shape when this module was built without that arch in GPU_ARCHS (its
    kernel table then holds no row for it). The arch comes from the caller
    because the tuned-config lookup also runs in AOT replays, which hide the
    GPUs: asking the device there aborts the process."""


# Semaphore workspace shape for ASM SplitK kernels.
# The kernel indexes into a flat array of size rows*cols; candidates whose
# grid (gdx*gdy) exceeds this limit must be skipped to avoid out-of-bounds writes.
_SEMA_SHAPE = (16, 64)
ASM_SPLITK_MAX_GRID = _SEMA_SHAPE[0] * _SEMA_SHAPE[1]


@capture_scoped_cache
def _get_semaphore_workspace_keyed(device: torch.device, stream_id: int) -> Tensor:
    with persistent_alloc(device):
        return torch.zeros(_SEMA_SHAPE, dtype=torch.uint32, device=device)


def get_semaphore_workspace(device: torch.device) -> Tensor:
    """Return a per-(device, stream) zero-initialized semaphore workspace.

    SplitK a16w16 ASM kernels use an atomic-counter protocol where the last
    workgroup performs the reduction phase. Concurrent launches on different
    streams must not share the same atomic counter, or the counts get mixed
    and the reduction phase never fires (deadlock).

    Reuse across launches on the same stream relies on the kernel resetting
    the counter to zero after the reduction completes; do not call this from
    callers that violate that invariant.

    Workspace size is small (~4 KB) and stream count per process is typically
    < 8, so the LRU cap of 64 leaves plenty of headroom before any in-flight
    workspace risks being evicted.
    """
    stream = torch.cuda.current_stream(device)
    return _get_semaphore_workspace_keyed(device, stream.cuda_stream)


def gemm_a16w16_asm(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    bias: Tensor | None = None,
    splitK: int | None = None,
    kernelName: str | None = None,
    bpreshuffle: bool = False,
):
    """out = A @ B.T (+ bias when given), written into out.

    out is [M, N] with unit column stride and a row stride >= N (any row stride when M == 1), so it
    may be a column slice of a wider row-major tensor. Its base address and its row stride in bytes
    must be multiples of 4 (split-K reduces a bf16 out with 32-bit atomics). Other layouts raise.
    """
    if splitK is None or splitK > 1:
        sema = get_semaphore_workspace(out.device)
    else:
        sema = torch.empty((0,), dtype=torch.uint32, device=out.device)

    _gemm_a16w16_asm(A, B, out, sema, bias, splitK, kernelName, bpreshuffle)
    return out
