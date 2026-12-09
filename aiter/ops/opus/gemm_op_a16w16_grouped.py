# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 grouped GEMMs with the DeepGEMM interfaces (gfx950 OPUS 4-wave grouped kids).

    m_grouped_bf16_gemm_nt_contiguous(a, b, d, grouped_layout)  a [M, K], b [G, N, K], d [M, N]
    m_grouped_bf16_gemm_nn_contiguous(a, b, d, grouped_layout)  a [M, K], b [G, K, N], d [M, N]
    m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, expected_m)
        a [G, max_m, K], b [G, N, K], d [G, max_m, N]
    k_grouped_bf16_gemm_tn_contiguous(a, b, d, grouped_layout, c=None)
        a [R, M], b [R, N], d [G, M, N]

All groups share N in each call. Per-expert N_g is outside the scope of these
DeepGEMM-style tensor interfaces.

M-grouped grouped_layout: int32 [M], group of each row (-1: a row to skip, e.g. padding).
K-grouped grouped_layout: int32 [G], rows of each group; group g starts at the row where the
groups before it end, each rounded up to 128 rows (the last one needs no padding), or right after
group g - 1 with pad=False (packed rows). d is written in place.

Layout contract (the kernels read grouped_layout on the GPU, nothing is synchronized on the host):
    M-grouped contiguous: each group is one consecutive run of rows and ids are < G. A group starts
        at any row and M is arbitrary, so packed rows and rows padded with -1 (e.g. every group to
        128 rows) both work. A -1 row is neither read nor written.
    K-grouped: group g takes the rows after the previous groups, each rounded up to 128 rows
        (pad=False: not rounded), and ends by row R; without a split (bf16 d, seg_len 0) a group has at most
        INT_MAX / (2 * max(row pitch of a, b)) - 64 rows.
A violation never computes the wrong rows silently. The plan kernel traps on an M-grouped layout
outside the contract, on a K-grouped group that ends past row R and on a segment past the 32-bit
offsets: the process fails (the runtime aborts with HSA_STATUS_ERROR_EXCEPTION, or a later launch
raises a HIP launch failure), without naming the row. To find the cause, rerun the call with
check_layout=True.
check_layout=True verifies the layout on the host first and raises a ValueError that names the
row / group. That reads grouped_layout back, one device-to-host synchronization per call (the call
returns only after the GPU work queued before it), so it is off by default; pass True to debug a
layout. It is skipped under FakeTensor / meta tracing (no data to read).
"""

import functools

import torch

from csrc.opus_gemm.opus_gemm_grouped_common import (
    a16w16_k_grouped_kids,
    a16w16_m_grouped_kids,
)

from ...jit.core import compile_ops
from ._arch import _device_arch_and_cu

_GROUP_ALIGN = 128  # OPUS_A16W16_GROUP_ALIGN


def _gen_opus_gemm_a16w16_grouped_launch_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    group: torch.Tensor,
    workspace: torch.Tensor,
    kid: int,
    masked: bool,
) -> torch.Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a16w16_grouped_launch",
    gen_fake=_gen_opus_gemm_a16w16_grouped_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a16w16_grouped_launch_raw(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    group: torch.Tensor,
    workspace: torch.Tensor,
    kid: int,
    masked: bool,
) -> torch.Tensor: ...


def get_mk_alignment_for_contiguous_layout() -> int:
    """Rows every group of a K-grouped layout is padded to. M-grouped layouts need no padding;
    one padded to this many rows is accepted as well."""
    return _GROUP_ALIGN


def _kid_for(n: int) -> int:
    """Pick B_N from the output width. The kernel chooses the M tile from each group's rows."""
    b_n = 256 if n >= 256 else 128
    kid = next(
        (
            kid
            for kid, k in sorted(a16w16_m_grouped_kids.items())
            if k.kind == "m_grouped" and k.B_N == b_n
        ),
        None,
    )
    if kid is None:
        raise RuntimeError(
            f"no M-grouped a16w16 kid with B_N {b_n}: build its images with "
            "csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a16w16_grouped"
        )
    return kid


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
    """Reject an M-grouped contiguous layout the plan kernel traps on: an id >= G, or a group that
    is not one run of rows. Reads grouped_layout on the host."""
    if grouped_layout.dim() != 1 or grouped_layout.is_floating_point():
        return  # the launcher rejects it
    layout = grouped_layout.to("cpu", torch.int64)
    rows = torch.arange(layout.numel(), device="cpu")
    bad = (layout >= groups).nonzero()
    if bad.numel():
        r = int(bad[0])
        raise ValueError(
            f"m_grouped grouped_layout[{r}] = {int(layout[r])}: group ids must be < G = {groups} "
            "(-1 is padding)"
        )
    # the kernel reads a negative id as padding
    valid = layout >= 0
    layout, rows = layout[valid], rows[valid]
    sizes = torch.bincount(layout, minlength=groups)
    first = layout.new_full((groups,), grouped_layout.numel())
    first = first.scatter_reduce(0, layout, rows, "amin")
    last = layout.new_full((groups,), -1).scatter_reduce(0, layout, rows, "amax")
    bad = ((sizes > 0) & (last - first + 1 != sizes)).nonzero()
    if bad.numel():
        g = int(bad[0])
        raise ValueError(
            f"m_grouped grouped_layout: group {g} ({int(sizes[g])} rows, rows {int(first[g])} to "
            f"{int(last[g])}) must be one run of rows"
        )


def _launch(a, b, d, group, kid, masked, *, check_layout=False):
    if check_layout and not _traced(group):
        _check_m_grouped_layout(group, b.shape[0])
    if kid is None:
        kid = _kid_for(b.shape[1])
    # contiguous: the plan kernel's rows / first row per group (int32 [2 G])
    workspace = torch.empty(
        0 if masked else 2 * b.shape[0], dtype=torch.int32, device=a.device
    )
    _run_on_device_of(
        a, _opus_gemm_a16w16_grouped_launch_raw, a, b, d, group, workspace, kid, masked
    )


def m_grouped_bf16_gemm_nt_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    kid: int | None = None,
    check_layout: bool = False,
) -> None:
    """d[rows of group g] = a[rows of group g] @ b[g].T; b [G, N, K].
    grouped_layout: int32 [M], the group of each row, -1 for a row to skip. Every group is one run
    of rows that starts anywhere, so packed rows and rows padded with -1 both work.
    check_layout: True validates the group ids and runs on the host. It waits for the device, so
    it is off by default. Unchecked bad layouts trap in the plan kernel. Skipped under FakeTensor /
    meta tracing."""
    _launch(a, b, d, grouped_layout, kid, False, check_layout=check_layout)


def m_grouped_bf16_gemm_nn_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    kid: int | None = None,
    check_layout: bool = False,
) -> None:
    """d[rows of group g] = a[rows of group g] @ b[g]; b [G, K, N].
    grouped_layout: int32 [M], the group of each row, -1 for a row to skip. Every group is one run
    of rows that starts anywhere, so packed rows and rows padded with -1 both work.
    check_layout: True validates the group ids and runs on the host. It waits for the device, so
    it is off by default. Unchecked bad layouts trap in the plan kernel. Skipped under FakeTensor /
    meta tracing."""
    _launch(
        a, b.transpose(1, 2), d, grouped_layout, kid, False, check_layout=check_layout
    )


def m_grouped_bf16_gemm_nt_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    kid: int | None = None,
) -> None:
    """d[g, :masked_m[g]] = a[g, :masked_m[g]] @ b[g].T. expected_m: kept for the DeepGEMM
    signature, the kernel sizes its tiles per group from masked_m."""
    _launch(a, b, d, masked_m, kid, True)


# ---- K-grouped (weight gradient) -------------------------------------------


def _gen_opus_gemm_a16w16_k_grouped_launch_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    grouped_layout: torch.Tensor,
    C: torch.Tensor | None,
    workspace: torch.Tensor,
    kid: int,
    seg_len: int,
    pad: bool,
) -> torch.Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a16w16_k_grouped_launch",
    gen_fake=_gen_opus_gemm_a16w16_k_grouped_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a16w16_k_grouped_launch_raw(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    grouped_layout: torch.Tensor,
    C: torch.Tensor | None,
    workspace: torch.Tensor,
    kid: int,
    seg_len: int,
    pad: bool,
) -> torch.Tensor: ...


# Split a group into segments of <= 1 / _SEG_SHARE of a CU's share of the work, at least _SEG_MIN rows.
_SEG_SHARE = 2
_SEG_MIN = 8192


def _k_kid_for(m: int, n: int) -> int:
    """K-grouped kid: a 256 tile edge where the output is at least that wide."""
    tile = (256 if m >= 256 else 128, 256 if n >= 256 else 128)
    kid = next(
        (
            kid
            for kid, k in sorted(a16w16_k_grouped_kids.items())
            if (k.B_M, k.B_N) == tile
        ),
        None,
    )
    if kid is None:
        raise RuntimeError(
            f"no K-grouped a16w16 kid with tile {tile[0]}x{tile[1]}: build its images with "
            "csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a16w16_grouped"
        )
    return kid


def _k_max_rows(ld: int) -> int:
    """The most rows of one segment of a / b (row pitch ld): the kernel addresses a segment with
    32-bit byte offsets (max_rows of the launcher)."""
    return (2**31 - 1) // (2 * ld) - 64


@functools.cache
def _k_grouped_plan(
    kid: int, cu_num: int, rows: int, groups: int, m: int, n: int, ld: int, f32: bool
) -> tuple[int, int]:
    """(seg_len, workspace int32 entries) of one launch; seg_len 0: no group is split."""
    if not f32:  # bf16 d: no read-modify-write, so no split
        return 0, 4 * groups
    k = a16w16_k_grouped_kids[kid]
    tiles = -(-m // k.B_M) * -(-n // k.B_N)
    align = _GROUP_ALIGN
    cap = _k_max_rows(ld) // align * align
    seg = min(
        max(rows * tiles // (cu_num * _SEG_SHARE) // align * align, _SEG_MIN), cap
    )
    if rows <= seg:
        return 0, 4 * groups
    return seg, 4 * (rows // seg + groups) + groups * tiles


def _check_k_grouped_layout(
    grouped_layout: torch.Tensor, rows: int, max_rows: int, split: bool, pad: bool
) -> None:
    """Reject a K-grouped layout the plan kernel traps on: a group that, placed as the plan kernel
    places it (group g at the sum of the groups before it, each rounded up to _GROUP_ALIGN rows
    when pad),
    runs past the rows of a / b, or an unsplit group of more than max_rows rows (a split group is
    cut into segments of seg_len <= max_rows rows). Reads grouped_layout on the host."""
    if grouped_layout.dim() != 1 or grouped_layout.is_floating_point():
        return  # the launcher rejects it
    # the kernel reads < 0 as 0
    sizes = grouped_layout.to("cpu", torch.int64).clamp(min=0)
    align = _GROUP_ALIGN if pad else 1
    padded = (sizes + align - 1) // align * align
    ends = padded.cumsum(0) - padded + sizes
    bad = ((sizes > 0) & (ends > rows)).nonzero()
    if bad.numel():
        g = int(bad[0])
        raise ValueError(
            f"k_grouped grouped_layout: group {g} ({int(sizes[g])} rows) ends at row "
            f"{int(ends[g])} of {rows}"
            + (
                f"; every group must start at a multiple of {_GROUP_ALIGN} rows (pad the groups "
                f"before it to {_GROUP_ALIGN} rows, or pass pad=False for packed rows)"
                if pad
                else ""
            )
        )
    bad = (sizes > max_rows).nonzero()
    if not split and bad.numel():
        g = int(bad[0])
        raise ValueError(
            f"k_grouped grouped_layout: group {g} ({int(sizes[g])} rows) exceeds the {max_rows} "
            "rows the kernel addresses with 32-bit offsets; split it (fp32 d: seg_len > 0)"
        )


def k_grouped_bf16_gemm_tn_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    c: torch.Tensor | None = None,
    kid: int | None = None,
    seg_len: int | None = None,
    check_layout: bool = False,
    *,
    pad: bool = True,
) -> None:
    """d[g] = (c[g] +) a[rows of g].T @ b[rows of g]; a [R, M], b [R, N], d [G, M, N].

    M and N can be odd. Row-major inputs and outputs may have odd row pitches.
    grouped_layout: int32 [G], rows of each group. It holds the same counts for padded and for
    packed rows, so pad says where the groups are:
    pad=True (default): group g starts at the row where the groups before it end, each rounded up
        to get_mk_alignment_for_contiguous_layout() (128) rows; the last group needs no padding.
    pad=False: packed rows, group g starts right after group g - 1.
    Optional fp32 c has the same shape and strides as d and may be d itself for in-place addition.
    seg_len: split long groups (default from the shape); segments add in order (deterministic).
    check_layout: True raises ValueError for a layout that runs past the rows of a / b (e.g.
    packed groups with pad=True) or has an unsplit group over the kernel's 32-bit offsets. It reads
    grouped_layout on the host, which waits for the device, so it is off by default; unchecked,
    such a layout traps in the plan kernel (the process fails). Skipped under FakeTensor / meta
    tracing (no data to read).
    """
    f32 = d.dtype == torch.float32
    if kid is None:
        kid = _k_kid_for(d.shape[1], d.shape[2])
    # a meta tensor has no device to query (and launches nothing): any plan does
    cu_num = 1 if a.device.type == "meta" else _device_arch_and_cu(a.device)[1]
    rows, groups = a.shape[0], d.shape[0]
    ld = max(a.stride(0), b.stride(0)) if a.dim() == b.dim() == 2 else 1
    plan_seg, ws_numel = _k_grouped_plan(
        kid, cu_num, rows, groups, d.shape[1], d.shape[2], ld, f32
    )
    if seg_len is None:
        seg_len = plan_seg
    else:
        k = a16w16_k_grouped_kids[kid]
        tiles = -(-d.shape[1] // k.B_M) * -(-d.shape[2] // k.B_N)
        full = rows // seg_len if seg_len > 0 else 0
        ws_numel = 4 * (full + groups) + (groups * tiles if full else 0)
    if check_layout and not _traced(grouped_layout):
        _check_k_grouped_layout(grouped_layout, rows, _k_max_rows(ld), seg_len > 0, pad)
    workspace = torch.empty(ws_numel, dtype=torch.int32, device=a.device)
    _run_on_device_of(
        a,
        _opus_gemm_a16w16_k_grouped_launch_raw,
        a,
        b,
        d,
        grouped_layout,
        c,
        workspace,
        kid,
        seg_len,
        pad,
    )
