# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MXFP4 K-grouped GEMM: the weight gradient of a grouped linear layer (gfx950 OPUS, TN).

    k_grouped_mxfp4_gemm_tn_contiguous(a, a_scale, b, b_scale, d, grouped_layout, c=None)
        d[g] = (c[g] +) (a * a_scale)[rows of g].T @ (b * b_scale)[rows of g]
        a [R, ceil(M/2)], a_scale [R/32, M], b [R, ceil(N/2)], b_scale [R/32, N], d [G, M, N] fp32

Operands as a training step produces them, nothing shuffled:
    a / b       fp4x2 (uint8 or float4_e2m1fn_x2), stored by rows: byte m // 2 of row r holds the fp4 (e2m1)
                elements of columns m (low nibble, m even) and m + 1 (high nibble). For an odd width, only
                the low nibble of the last byte belongs to the matrix.
    a_scale /   E8M0 (uint8 or float8_e8m0fnu), 32x1 along the rows (the contraction): scale[r // 32, m] is the
    b_scale     power of two of rows 32 (r // 32) .. + 31 of column m. A scale block never crosses a group
                (groups start at multiples of 128 rows).
    d           fp32 [G, M, N]. All groups share M and N. Only the token count K_g varies by group.
                c is an fp32 source with d's shape and strides, or d itself (in-place main_grad +=).
    grouped_layout   int32 [G], rows of each group; group g takes the rows after the previous groups, each
                rounded up to 128 rows, so sum(ceil(grouped_layout / 128) * 128) <= R (the K-grouped layout of
                the bf16 / FP8 grouped GEMMs and of moe_sort's group_rows).

The rows of a group past its count (the padding up to 128) are not read: they contribute nothing whatever they
hold. A group without rows gets d[g] = c[g] (0 without c). Long groups are split into segments of seg_len rows
that add into d in order, so the result does not depend on the launch.

A grouped_layout that runs past the R rows of a / b (a group over R rows, or the padded groups together) is
outside the contract: check_layout=True raises ValueError for it; unchecked, the plan kernel traps (the device
aborts the process) rather than drop rows.
"""

import functools

import torch

from csrc.opus_gemm.opus_gemm_grouped_common import a4w4_k_grouped_kids

from ...jit.core import compile_ops
from ._arch import _device_arch_and_cu

_GROUP_ALIGN = 128  # OPUS_A4W4_K_GROUPED_ALIGN
_SCALE_ROWS = 32  # OPUS_A4W4_K_GROUPED_SCALE_ROWS
# Split a group into segments of <= 1 / _SEG_SHARE of a CU's share of the work, at least _SEG_MIN rows.
_SEG_SHARE = 2
_SEG_MIN = 8192


def _check_k_grouped_layout(
    grouped_layout: torch.Tensor, rows: int, max_rows: int, split: bool
) -> None:
    """Raise ValueError unless grouped_layout [G] fits the R rows of a / b (and, without a split,
    every group fits the kernel's 32-bit offsets: max_rows)."""
    if (
        grouped_layout.dim() != 1
        or grouped_layout.numel() == 0
        or grouped_layout.dtype != torch.int32
    ):
        return  # the launcher rejects the tensor itself
    size = grouped_layout.cpu().clamp(min=0).to(torch.int64)  # the one synchronization
    total = int(((size + (_GROUP_ALIGN - 1)) // _GROUP_ALIGN * _GROUP_ALIGN).sum())
    if total > rows:
        raise ValueError(
            f"grouped_layout needs {total} rows (every group rounded up to {_GROUP_ALIGN}), "
            f"a / b have R = {rows}"
        )
    biggest = int(size.max())
    if not split and biggest > max_rows:
        raise ValueError(
            f"grouped_layout: a group of {biggest} rows exceeds the kernel's 32-bit offsets without "
            f"a split (at most {max_rows} rows; seg_len > 0 splits it)"
        )


def _gen_opus_gemm_a4w4_k_grouped_launch_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    grouped_layout: torch.Tensor,
    C: torch.Tensor | None,
    workspace: torch.Tensor,
    kid: int,
    seg_len: int,
) -> torch.Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a4w4_k_grouped_launch",
    gen_fake=_gen_opus_gemm_a4w4_k_grouped_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a4w4_k_grouped_launch_raw(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    grouped_layout: torch.Tensor,
    C: torch.Tensor | None,
    workspace: torch.Tensor,
    kid: int,
    seg_len: int,
) -> torch.Tensor: ...


def _traced(t: torch.Tensor) -> bool:
    """torch.compile / FakeTensor / meta tracing: the op records its call, no kernel runs."""
    return (
        torch.compiler.is_compiling()
        or t.is_meta
        or getattr(t, "fake_mode", None) is not None
    )


def _run_on_device_of(t: torch.Tensor, op, *args) -> None:
    """op(*args) with the device of t current (the launcher uses its current stream)."""
    if _traced(t):
        op(*args)
        return
    with torch.cuda.device(t.device):
        op(*args)


def _k_kid() -> int:
    """The K-grouped kid (256 x 256 tiles)."""
    if not a4w4_k_grouped_kids:
        raise RuntimeError(
            "no MXFP4 K-grouped kid: build its images with "
            "csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a4w4_grouped"
        )
    return min(a4w4_k_grouped_kids)


@functools.cache
def _seg_plan(
    cu_num: int, rows: int, groups: int, tiles: int, ld: int
) -> tuple[int, int]:
    """(seg_len, workspace int32 entries) of one launch; seg_len 0: no split. ld: row pitch in bytes."""
    # 32-bit byte offsets within one segment of a / b (the launcher checks the same bound)
    cap = ((2**31 - 1) // ld - 128) // _GROUP_ALIGN * _GROUP_ALIGN
    seg = min(
        max(
            rows * tiles // (cu_num * _SEG_SHARE) // _GROUP_ALIGN * _GROUP_ALIGN,
            _SEG_MIN,
        ),
        cap,
    )
    if seg <= 0 or rows <= seg:
        return 0, 4 * groups
    return seg, 4 * (rows // seg + groups) + groups * tiles


def k_grouped_mxfp4_gemm_tn_contiguous(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    c: torch.Tensor | None = None,
    kid: int | None = None,
    seg_len: int | None = None,
    check_layout: bool = False,
) -> None:
    """d[g] = (c[g] +) (a * a_scale)[rows of g].T @ (b * b_scale)[rows of g].
    a [R, ceil(M/2)] and b [R, ceil(N/2)] pack FP4 pairs by row. a_scale [R/32, M] and b_scale [R/32, N]
    are E8M0 (32x1 along the rows). All groups share d's logical M and N, including odd widths.

    grouped_layout: int32 [G], rows of each group; group g takes the rows after the previous groups, each
    rounded up to 128 rows, so sum(ceil(grouped_layout / 128) * 128) <= R.
    c: source, or d itself (in-place +=).
    seg_len: split long groups (default from the shape; 0: no split); segments add in order (deterministic).
    check_layout: True raises ValueError for a layout that runs past the rows of a / b or has an unsplit group
    over the kernel's 32-bit offsets. It reads grouped_layout on the host (one device-to-host sync), so it is
    off by default; unchecked, such a layout traps in the plan kernel (the device aborts the process).
    """
    if kid is None:
        kid = _k_kid()
    k = a4w4_k_grouped_kids[kid]
    # a meta tensor has no device to query (and launches nothing): any plan does
    cu_num = 1 if a.device.type == "meta" else _device_arch_and_cu(a.device)[1]
    rows, groups = a.shape[0], d.shape[0]
    ld = max(a.stride(0), b.stride(0), 1) if a.dim() == b.dim() == 2 else 1
    m, n = d.shape[1:]
    tiles = ((m + k.B_M - 1) // k.B_M) * ((n + k.B_N - 1) // k.B_N)
    plan_seg, ws_numel = _seg_plan(cu_num, rows, groups, tiles, ld)
    if seg_len is None:
        seg_len = plan_seg
    else:
        full = rows // seg_len if seg_len > 0 else 0
        ws_numel = 4 * (full + groups) + (groups * tiles if full else 0)
    if check_layout and not _traced(grouped_layout):
        _check_k_grouped_layout(
            grouped_layout, rows, (2**31 - 1) // ld - 128, seg_len > 0
        )
    workspace = torch.empty(ws_numel, dtype=torch.int32, device=a.device)
    _run_on_device_of(
        a,
        _opus_gemm_a4w4_k_grouped_launch_raw,
        a,
        b,
        d,
        a_scale,
        b_scale,
        grouped_layout,
        c,
        workspace,
        kid,
        seg_len,
    )
