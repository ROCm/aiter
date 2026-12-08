# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_decode import _topk_decode_kernel

NUM_WARPS = 16
CAP = 16384  # candidates a row's last block selects from
OVF = 4 * CAP  # candidates a row stores past the blocks' own segments
SAMPLES = 8192  # threshold sample of the longest rows (fewer for shorter rows)
SCUT = (0, 262144, 262144)  # rows up to these lengths sample SAMPLES / 8, / 4, / 2
SRUN = (1, 1, 1, 1)  # neighbours a sample position takes, per sample tier (runs fetch fewer lines)
GMAX = 64  # blocks per row
CH = 8192  # values a block loads at once
SEGS = CAP // 2  # candidate slots of a row's blocks' own segments
# launches the one-block radix kernel is faster on, measured: (rows above, rows up to, width above, width up to)
RADIX = ((64, 256, 65536, 1 << 30), (256, 1 << 30, 262144, 524288))
BLOCKS = 192  # blocks of a launch to aim at (rows x blocks per row)

_scratch: dict = {}
# outgrown scratch stays allocated: captured graphs keep its addresses
_retired: list = []


def top_k_per_row_decode_gluon(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    k: int = 2048,
    values: torch.Tensor | None = None,
) -> torch.Tensor:
    """Top-k indices of each decode row, as top_k_per_row_decode(stable=True): ascending index order.

    Ties take the smallest index, every NaN ranks above +inf, -0 < +0.
    logits: float32 [rows, width]; row r reads seq_lens[r // next_n] - next_n + r % next_n + 1 entries.
    indices: int32 [rows, >= k] output, -1 padded; values: optional float32 [rows, >= k], -inf padded.
    Calls on one device must not run concurrently (they share counters that every call leaves zeroed).
    """
    assert logits.dtype == torch.float32 and logits.dim() == 2 and logits.stride(1) == 1
    assert indices.dtype == torch.int32 and indices.stride(1) == 1
    assert k & (k - 1) == 0 and 32 * NUM_WARPS <= k <= CAP // 2
    rows, width = logits.shape
    assert width < 1 << 24
    if rows == 0:
        return indices
    if (
        any(lo < rows <= hi and wlo < width <= whi for lo, hi, wlo, whi in RADIX)
        and k == 2048
        and indices.shape[1] == k
        and indices.is_contiguous()
        and (values is None or (values.shape[1] == k and values.is_contiguous()))
    ):
        # many long rows: the one-block radix kernel is faster (same output)
        from aiter.ops.topk import top_k_per_row_decode

        top_k_per_row_decode(
            logits, next_n, seq_lens, indices, rows, logits.stride(0), 1, k,
            stable=True, values=values,
        )
        return indices
    grid0 = min(GMAX, max(1, BLOCKS // rows), triton.cdiv(width, CH))
    key = logits.device
    sc = _scratch.get(key)
    if sc is None or sc[0].shape[0] < rows:
        if sc is not None:
            _retired.append(sc)
        n = max(rows, 64)
        sc = (
            torch.zeros((n, 2), dtype=torch.int32, device=key),
            torch.empty((n, CAP + OVF + 32 * NUM_WARPS), dtype=torch.int64, device=key),
            torch.empty((n, 2 * GMAX), dtype=torch.int64, device=key),
            torch.empty((n, GMAX * NUM_WARPS), dtype=torch.int32, device=key),
        )
        _scratch[key] = sc
    if values is None:
        values = indices
    else:
        assert values.dtype == torch.float32 and values.stride(1) == 1
    _topk_decode_kernel[(grid0, rows)](
        logits,
        seq_lens,
        indices,
        values,
        sc[1],
        sc[1].view(torch.int32),
        sc[2],
        sc[0],
        sc[3],
        logits.stride(0),
        indices.stride(0),
        values.stride(0),
        next_n,
        width,
        K=k,
        CH=CH,
        CAP=CAP,
        S=SAMPLES,
        SCUT=SCUT,
        SRUN=SRUN,
        GMAX=GMAX,
        OVF=OVF,
        SEGS=SEGS,
        VEC=4 if width % 4 == 0 and logits.stride(0) % 4 == 0 else 1,
        HAS_VALS=values is not indices,
        SHORT=width <= k,  # every row a copy: a small block, no LDS
        num_warps=8 if width <= k else NUM_WARPS,
    )
    return indices
