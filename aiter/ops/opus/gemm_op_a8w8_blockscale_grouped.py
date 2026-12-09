# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FP8 blockscale grouped GEMMs with the DeepGEMM interfaces (gfx950 OPUS MXFP8 1x128 4-wave kids).

    m_grouped_fp8_blockscale_gemm_nt_contiguous(a, a_scale, b, b_scale, d, grouped_layout)
        a [M, K], a_scale [M, K/128], b [G, N, K], b_scale [G, ceil(N/128), K/128], d [M, N]
    m_grouped_fp8_blockscale_gemm_nn_contiguous(a, a_scale, b, b_scale, d, grouped_layout)
        a [M, K], a_scale [M, K/128], b [G, K, N], b_scale [G, K/128, ceil(N/128)], d [M, N]
    m_grouped_fp8_blockscale_gemm_nt_masked(a, a_scale, b, b_scale, d, masked_m, expected_m)
        a [G, max_m, K], a_scale [G, max_m, K/128], b [G, N, K], b_scale [G, ceil(N/128), K/128]
    k_grouped_fp8_blockscale_gemm_tn_contiguous(a, a_scale, b, b_scale, d, grouped_layout, c=None)
        a [R, M], a_scale [S, M], b [R, N], b_scale [S, N], d [G, M, N]

FP8 e4m3 a / b, E8M0 scales (uint8 or float8_e8m0fnu), nothing shuffled; d written in place.
M-grouped: a_scale 1x128 (storage [K/128, M]), b_scale 128x128; K-grouped: scales 128x1 along the rows.
M-grouped grouped_layout: int32 [M], group of each row (-1 padding); masked_m: int32 [G].
K-grouped grouped_layout: int32 [G], rows of each group.

Layout contract (the kernels read grouped_layout on the GPU, nothing is synchronized on the host):
    M-grouped contiguous: each group occupies one consecutive run starting at any row; ids are < G.
        Both packed rows and rows padded with -1 are accepted. Padding rows are left untouched.
    K-grouped with pad=True rounds each group's operand rows up to 128 and uses S = R/128.
        With pad=False, each group uses exactly K_g operand rows without gaps between groups.
        In both cases each group uses ceil(K_g / 128) scale rows. Without a split (bf16 d or
        seg_len 0), a group has at most INT_MAX / max(row pitch of a, b) - 128 rows.
A violation never computes the wrong rows silently. The plan kernel traps on an M-grouped layout
outside the contract, on K-grouped layouts past the operand or scale rows, and on a segment past
the 32-bit offsets. The process fails (the runtime aborts with
HSA_STATUS_ERROR_EXCEPTION, or a later launch raises a HIP launch failure), without naming the row.
To find the cause, rerun the call with check_layout=True.
check_layout=True verifies the layout on the host first and raises a ValueError that names the row /
group. That reads grouped_layout back, one device-to-host synchronization per call: the call returns
only after the GPU work queued before it (not ~20 us after it was made) and the host spends
20 - 150 us on the check (M 4096 - 262144; K-grouped ~25 us). It is off by default; pass True to
debug a layout.
"""

import functools

import numpy as np
import torch

from csrc.opus_gemm.opus_gemm_a8w8_blockscale_grouped_common import (
    a8w8_blockscale_k_grouped_kids,
    a8w8_blockscale_m_grouped_kids,
)

from ...jit.core import compile_ops
from ._arch import _device_arch_and_cu

_GROUP_ALIGN = 128  # OPUS_A8W8_BS_GROUP_ALIGN
_K_GROUPED_ITEM_INTS = 5  # OPUS_A8W8_BS_K_GROUPED_ITEM_INTS
# Split a group into segments of <= 1 / _SEG_SHARE of a CU's share of the work, at least _SEG_MIN rows.
_SEG_SHARE = 2
_SEG_MIN = 8192


@functools.cache
def _k_grouped_seg_plan(
    b_m: int,
    b_n: int,
    cu_num: int,
    rows: int,
    groups: int,
    m: int,
    n: int,
    ld_bytes: int,
    f32: bool,
    tail_rows: int = 64,
) -> tuple[int, int]:
    """(seg_len, workspace int32 entries) of one launch; seg_len 0: no split. ld_bytes: row pitch."""
    if not f32:  # bf16 d: no read-modify-write, so no split
        return 0, _K_GROUPED_ITEM_INTS * groups
    tiles = -(-m // b_m) * -(-n // b_n)
    align = _GROUP_ALIGN
    # 32-bit byte offsets within one segment of a / b (the launcher checks the same bound)
    cap = ((2**31 - 1) // ld_bytes - tail_rows) // align * align
    seg = min(
        max(rows * tiles // (cu_num * _SEG_SHARE) // align * align, _SEG_MIN), cap
    )
    if rows <= seg:
        return 0, _K_GROUPED_ITEM_INTS * groups
    return seg, _K_GROUPED_ITEM_INTS * (rows // seg + groups) + groups * tiles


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


def _check_m_grouped_layout(grouped_layout: torch.Tensor, groups: int) -> None:
    """Raise ValueError unless grouped_layout [M] meets the M-grouped contiguous contract."""
    if grouped_layout.dim() != 1 or grouped_layout.dtype != torch.int32:
        return  # the launcher rejects the tensor itself
    # the one synchronization; numpy: torch's CPU thread pool costs more than these M-element passes
    lay = grouped_layout.cpu().numpy()
    # a run of a group starts where the id differs from the row before
    start = lay >= 0
    start[1:] &= lay[1:] != lay[:-1]
    first = np.flatnonzero(start)
    ids = lay[first]
    if ids.size == 0:
        return
    if int(ids.max()) >= groups:
        r = int(first[ids >= groups][0])
        raise ValueError(
            f"grouped_layout[{r}] = {int(lay[r])}: group ids must be < G = {groups}"
        )
    runs = np.bincount(ids, minlength=groups)
    if int(runs.max()) > 1:
        g = int(np.flatnonzero(runs > 1)[0])
        raise ValueError(f"grouped_layout: the rows of group {g} are not consecutive")


def _check_k_grouped_layout(
    grouped_layout: torch.Tensor,
    rows: int,
    scale_rows: int,
    max_rows: int,
    split: bool,
    pad: bool = True,
) -> None:
    """Check the operand and scale capacities and the unsplit 32-bit offset limit."""
    if (
        grouped_layout.dim() != 1
        or grouped_layout.numel() == 0
        or grouped_layout.dtype != torch.int32
    ):
        return  # the launcher rejects the tensor itself
    size = grouped_layout.cpu().clamp(min=0).to(torch.int64)  # the one synchronization
    scale_total = int(((size + _GROUP_ALIGN - 1) // _GROUP_ALIGN).sum())
    total = scale_total * _GROUP_ALIGN if pad else int(size.sum())
    if total > rows:
        rounding = f" (every group rounded up to {_GROUP_ALIGN})" if pad else ""
        raise ValueError(
            f"grouped_layout needs {total} rows{rounding}, a / b have R = {rows}"
        )
    if scale_total > scale_rows:
        raise ValueError(
            f"grouped_layout needs {scale_total} scale rows, a_scale / b_scale have S = {scale_rows}"
        )
    biggest = int(size.max())
    if not split and biggest > max_rows:
        raise ValueError(
            f"grouped_layout: a group of {biggest} rows exceeds the kernel's 32-bit offsets without "
            f"a split (at most {max_rows} rows; fp32 d with seg_len > 0 splits it)"
        )


def _gen_opus_gemm_a8w8_blockscale_grouped_launch_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    group: torch.Tensor,
    workspace: torch.Tensor,
    kid: int,
    masked: bool,
) -> torch.Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a8w8_blockscale_grouped_launch",
    gen_fake=_gen_opus_gemm_a8w8_blockscale_grouped_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a8w8_blockscale_grouped_launch_raw(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    group: torch.Tensor,
    workspace: torch.Tensor,
    kid: int,
    masked: bool,
) -> torch.Tensor: ...


def _kid_for(n: int) -> int:
    """M-grouped kid for output width n: B_N 256 when it divides n, else 128."""
    b_n = 256 if n % 256 == 0 else 128
    kid = next(
        (
            kid
            for kid, k in sorted(a8w8_blockscale_m_grouped_kids.items())
            if k.B_N == b_n
        ),
        None,
    )
    if kid is None:
        raise RuntimeError(
            f"no M-grouped a8w8 blockscale kid with B_N {b_n}: build its images with "
            "csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a8w8_blockscale_grouped"
        )
    return kid


def _launch(a, a_scale, b, b_scale, d, group, kid, masked):
    # contiguous: the plan kernel's rows / first row per group (int32 [2 G])
    workspace = torch.empty(
        0 if masked else 2 * b.shape[0], dtype=torch.int32, device=a.device
    )
    _run_on_device_of(
        a,
        _opus_gemm_a8w8_blockscale_grouped_launch_raw,
        a,
        b,
        d,
        a_scale,
        b_scale,
        group,
        workspace,
        kid,
        masked,
    )


def m_grouped_fp8_blockscale_gemm_nt_contiguous(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    kid: int | None = None,
    check_layout: bool = False,
) -> None:
    """d[rows of group g] = (a * a_scale)[rows of g] @ (b[g] * b_scale[g]).T; b [G, N, K].

    grouped_layout: int32 [M], the group of each row. Each group occupies one consecutive run
    starting at any row. Rows labeled -1 are padding and are left untouched.
    check_layout: True verifies that on the host first (one device-to-host synchronization;
    ValueError naming the row). Skipped under FakeTensor / meta tracing (no data to read).
    """
    if kid is None:
        kid = _kid_for(b.shape[1])
    if check_layout and not _traced(grouped_layout):
        _check_m_grouped_layout(grouped_layout, b.shape[0])
    _launch(a, a_scale, b, b_scale, d, grouped_layout, kid, False)


def m_grouped_fp8_blockscale_gemm_nn_contiguous(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    kid: int | None = None,
    check_layout: bool = False,
) -> None:
    """d[rows of group g] = (a * a_scale)[rows of g] @ (b[g] * b_scale[g]); b [G, K, N],
    b_scale [G, K/128, ceil(N/128)] (the weight of the NT GEMM and its scale, as stored).

    grouped_layout / check_layout: as m_grouped_fp8_blockscale_gemm_nt_contiguous."""
    if kid is None:
        kid = _kid_for(b.shape[2])
    if check_layout and not _traced(grouped_layout):
        _check_m_grouped_layout(grouped_layout, b.shape[0])
    _launch(
        a,
        a_scale,
        b.transpose(1, 2),
        b_scale.transpose(1, 2),
        d,
        grouped_layout,
        kid,
        False,
    )


def m_grouped_fp8_blockscale_gemm_nt_masked(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    kid: int | None = None,
) -> None:
    """d[g, :masked_m[g]] = (a * a_scale)[g, :masked_m[g]] @ (b[g] * b_scale[g]).T.
    expected_m: kept for the DeepGEMM signature (the tiles follow masked_m)."""
    if kid is None:
        kid = _kid_for(b.shape[1])
    _launch(a, a_scale, b, b_scale, d, masked_m, kid, True)


# ---- K-grouped (weight gradient) -------------------------------------------


def _gen_opus_gemm_a8w8_blockscale_k_grouped_launch_fake_tensors(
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
    pad: bool = True,
) -> torch.Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a8w8_blockscale_k_grouped_launch",
    gen_fake=_gen_opus_gemm_a8w8_blockscale_k_grouped_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a8w8_blockscale_k_grouped_launch_raw(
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
    pad: bool = True,
) -> torch.Tensor: ...


def _k_kid() -> int:
    """The K-grouped kid (256 x 256 tiles)."""
    if not a8w8_blockscale_k_grouped_kids:
        raise RuntimeError(
            "no K-grouped a8w8 blockscale kid: build its images with "
            "csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a8w8_blockscale_grouped"
        )
    return min(a8w8_blockscale_k_grouped_kids)


def k_grouped_fp8_blockscale_gemm_tn_contiguous(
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
    *,
    pad: bool = True,
) -> None:
    """d[g] = (c[g] +) (a * a_scale)[rows of g].T @ (b * b_scale)[rows of g]; a [R, M], b [R, N],
    d [G, M, N], a_scale [S, M], b_scale [S, N].

    grouped_layout is int32 [G] with the valid token rows K_g of each group in either mode.
    With pad=True (default), round each group's operand rows up to 128 and set S = R / 128.
    With pad=False, each group starts directly after the K_g rows of the preceding group.
    Both operands use 128x1 scales within each group. Each group uses ceil(K_g / 128) scale rows
    stored directly after the scales of the preceding group.
    c (fp32 d): source, or d itself (in-place +=).
    seg_len: split long groups (default from the shape); segments add in order (deterministic).
    Without a split (bf16 d, seg_len 0) a group has at most INT_MAX / max(row pitch of a, b) - 128 rows.
    check_layout: True verifies grouped_layout on the host (one device-to-host sync; ValueError).
    """
    f32 = d.dtype == torch.float32
    if kid is None:
        kid = _k_kid()
    k = a8w8_blockscale_k_grouped_kids[kid]
    # a meta tensor has no device to query (and launches nothing): any plan does
    cu_num = 1 if a.device.type == "meta" else _device_arch_and_cu(a.device)[1]
    rows, groups = a.shape[0], d.shape[0]
    ld = max(a.stride(0), b.stride(0))
    plan_seg, ws_numel = _k_grouped_seg_plan(
        k.B_M, k.B_N, cu_num, rows, groups, d.shape[1], d.shape[2], ld, f32, 128
    )
    if seg_len is None:
        seg_len = plan_seg
    else:
        tiles = -(-d.shape[1] // k.B_M) * -(-d.shape[2] // k.B_N)
        full = rows // seg_len if seg_len > 0 else 0
        ws_numel = _K_GROUPED_ITEM_INTS * (full + groups) + (
            groups * tiles if full else 0
        )
    if check_layout and not _traced(grouped_layout):
        _check_k_grouped_layout(
            grouped_layout,
            rows,
            min(a_scale.shape[0], b_scale.shape[0]),
            (2**31 - 1) // max(ld, 1) - 128,
            seg_len > 0,
            pad,
        )
    workspace = torch.empty(ws_numel, dtype=torch.int32, device=a.device)
    _run_on_device_of(
        a,
        _opus_gemm_a8w8_blockscale_k_grouped_launch_raw,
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
        pad,
    )
