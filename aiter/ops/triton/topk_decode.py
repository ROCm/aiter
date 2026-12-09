# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_decode import (
    _topk_decode_filter,
    _topk_decode_select,
)

NUM_WARPS = 16
SEL_WARPS = 32
CAP = 16384  # candidates of a split row a block selects from (half: longest row a block selects alone)
CH = 8192  # values a filter block loads at once
CHMIN = 4096  # fewest values of a filter block
GMAX = 64  # filter blocks per row
BLOCKS = 256  # filter blocks of a launch to aim at (rows x blocks per row)
NSL = 8192  # candidate slots of a row, shared out over its filter blocks
FLY_SEG = 8192  # a filter block's candidates past its slots for the FlyDSL select (the Gluon select's: CAP // 4)
RADIX_ROWS = 64  # more rows go to the one-block radix kernel (measured faster)

FLY_MAX_LEN = 32768  # widest rows of the one-launch FlyDSL kernel (a workgroup a row)
FLY_MIN_WIDTH = 6144  # narrower rows (past k) go to the radix kernel (measured faster)
FLY_MAX_ROWS = 256
FLY_RADIX_WIDTH = 8192  # more rows than RADIX_ROWS take FlyDSL only past this width (measured)
_fly: dict = {}
_scratch: dict = {}
# outgrown scratch stays allocated: captured graphs keep its addresses
_retired: list = []


def _fly_select(logits, next_n, seq_lens, indices, k, values, slot_ptr, cand_ptr, tie_ptr, tab_ptr, g):
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from aiter.ops.flydsl.kernels.topk.topk_decode_onewg import (
        build_topk_decode_onewg,
    )

    has_vals = values is not None
    if has_vals:
        assert values.dtype == torch.float32 and values.stride(1) == 1
    # a launcher a device: a compiled handle does not launch on another
    ln = _fly.get((k, has_vals, logits.device))
    if ln is None:
        ln = _fly[(k, has_vals, logits.device)] = build_topk_decode_onewg(k, has_vals)
    vv = values if has_vals else indices
    _run_compiled(
        ln,
        logits.data_ptr(),
        logits.stride(0),
        seq_lens.data_ptr(),
        next_n,
        logits.shape[1],
        indices.data_ptr(),
        indices.stride(0),
        vv.data_ptr(),
        vv.stride(0),
        slot_ptr,
        cand_ptr,
        tie_ptr,
        tab_ptr,
        g,
        logits.shape[0],
        torch.cuda.current_stream(),
    )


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
    Calls on one device must not run concurrently (they share scratch).
    """
    assert logits.dtype == torch.float32 and logits.dim() == 2 and logits.stride(1) == 1
    assert indices.dtype == torch.int32 and indices.stride(1) == 1
    rows, width = logits.shape
    assert width < 1 << 24
    if rows == 0:
        return indices
    fly = (
        seq_lens.dtype == torch.int32
        and width % 4 == 0
        and logits.stride(0) % 4 == 0
        and logits.data_ptr() % 16 == 0
        and k & (k - 1) == 0
        and 256 <= k <= 4096
    )
    if fly and (
        width <= FLY_MAX_LEN
        and (width <= k or width > FLY_MIN_WIDTH)
        and (rows <= RADIX_ROWS or width > FLY_RADIX_WIDTH)
        and rows <= FLY_MAX_ROWS
    ):
        # one launch: a workgroup a row (FlyDSL)
        _fly_select(logits, next_n, seq_lens, indices, k, values, 0, 0, 0, 0, 1)
        return indices
    if (
        (rows > RADIX_ROWS or k > CAP // 4 or k < width <= FLY_MIN_WIDTH)
        and indices.shape[1] == k
        and indices.is_contiguous()
        and (values is None or (values.shape[1] == k and values.is_contiguous()))
    ):
        # many rows (a block a row is enough) or a large k: aiter's one-block radix kernel, same output
        from aiter.ops.topk import top_k_per_row_decode

        top_k_per_row_decode(
            logits,
            next_n,
            seq_lens,
            indices,
            rows,
            logits.stride(0),
            1,
            k,
            stable=True,
            values=values,
        )
        return indices
    fly = fly and rows <= RADIX_ROWS
    assert k & (k - 1) == 0 and (fly or 32 * NUM_WARPS <= k) and k <= CAP // 4
    grid0 = min(GMAX, max(1, BLOCKS // rows), triton.cdiv(width, CHMIN))
    key = logits.device
    sc = _scratch.get(key)
    if (
        sc is None
        or sc[0].shape[0] < rows * grid0
        or sc[1].shape[1] < k
        or sc[2].shape[0] < rows
    ):
        if sc is not None:
            _retired.append(sc)
        n = max(rows * grid0, BLOCKS)
        sc = (
            torch.zeros((n, FLY_SEG), dtype=torch.int64, device=key),
            torch.zeros((n, max(k, 2048)), dtype=torch.int32, device=key),
            torch.zeros((max(rows, 64), 2 * GMAX + 1), dtype=torch.int32, device=key),
            torch.zeros((max(rows, 64), NSL), dtype=torch.int64, device=key),
        )
        _scratch[key] = sc
    if values is not None:
        assert values.dtype == torch.float32 and values.stride(1) == 1
    VEC = 4 if width % 4 == 0 and logits.stride(0) % 4 == 0 else 1
    # launch 1 splits the rows past the select launch's own limit
    gate = FLY_MAX_LEN if fly else CAP // 2
    if width > gate:
        _topk_decode_filter[(grid0, rows)](
            logits,
            seq_lens,
            sc[3],
            sc[0],
            sc[1],
            sc[2],
            logits.stride(0),
            next_n,
            width,
            K=k,
            CH=CH,
            CAP=CAP,
            CHMIN=CHMIN,
            GMAX=GMAX,
            NSL=NSL,
            VEC=VEC,
            GATE=gate,
            SEG=FLY_SEG if fly else CAP // 4,
            num_warps=NUM_WARPS,
        )
    if fly:
        # launch 2 (FlyDSL): rows up to FLY_MAX_LEN alone, longer rows from launch 1's slots
        _fly_select(
            logits,
            next_n,
            seq_lens,
            indices,
            k,
            values,
            sc[3].data_ptr(),
            sc[0].data_ptr(),
            sc[1].data_ptr(),
            sc[2].data_ptr(),
            grid0,
        )
        return indices
    if values is None:
        values = indices
    _topk_decode_select[(rows,)](
        logits,
        seq_lens,
        indices,
        values,
        sc[3],
        sc[0],
        sc[1],
        sc[2],
        logits.stride(0),
        indices.stride(0),
        values.stride(0),
        next_n,
        width,
        grid0,
        K=k,
        CAP=CAP,
        CHMIN=CHMIN,
        GMAX=GMAX,
        NSL=NSL,
        VEC=VEC,
        HAS_VALS=values is not indices,
        num_warps=SEL_WARPS,
    )
    return indices
