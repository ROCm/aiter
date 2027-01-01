# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 grouped GEMMs with the DeepGEMM interfaces (gfx950 OPUS 4-wave grouped kids).

    m_grouped_bf16_gemm_nt_contiguous(a, b, d, grouped_layout)  a [M, K], b [G, N, K], d [M, N]
    m_grouped_bf16_gemm_nn_contiguous(a, b, d, grouped_layout)  a [M, K], b [G, K, N], d [M, N]
    m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, expected_m)
        a [G, max_m, K], b [G, N, K], d [G, max_m, N]
    k_grouped_bf16_gemm_tn_contiguous(a, b, d, grouped_layout, c=None)
        a [R, M], b [R, N], d [G, M, N]

All groups share N in each call of these DeepGEMM-style interfaces. Groups with their own
(M_g, N_g) go through the per-group views (lists of 2-D views, one per group), always one dense
GEMM per group:
    grouped_bf16_gemm_nt(a, b, d)  a[g] [M_g, K], b[g] [N_g, K], d[g] [M_g, N_g]
    grouped_bf16_gemm_nn(a, b, d)  a[g] [M_g, K], b[g] [K, N_g], d[g] [M_g, N_g]
    grouped_bf16_gemm_tn(a, b, d)  a[g] [R_g, M_g], b[g] [R_g, N_g], d[g] [M_g, N_g]

Dispatch: every interface computes every valid request. The native OPUS kernels (PATH_OPUS) take
gfx950, M-grouped any K >= 1 with a / b read as stored (any row pitch, any element-aligned base)
and a 16-byte aligned base of d, and shapes inside their 32-bit offsets and plan limits. A valid
request outside that is chosen before any launch, from host facts only (shapes, strides, base
pointers, the device, the launcher's checked bounds) and runs one dense GEMM per group
(PATH_PER_GROUP); that backup reads the layout on the host and raises ValueError for an invalid
one. Invalid requests (dtypes, shapes that do not match, outputs that overlap) raise on either
path. last_dispatch holds the (path, reason) of the last call.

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
from ._arch import GFX950, _device_arch_and_cu
from ._grouped_launch import _run_on_device_of, _traced

_GROUP_ALIGN = 128  # OPUS_A16W16_GROUP_ALIGN

# OpusGroupedStatus of the launchers (csrc/opus_gemm/include/opus_gemm_grouped.h): 0 launched, else
# a valid request the native kernels do not take; nothing was launched and the backup runs.
_LAUNCHED = 0
_UNSUPPORTED = {1: "device", 2: "shape", 3: "layout", 4: "bounds"}

PATH_OPUS = "opus"
PATH_PER_GROUP = "per_group"

# (path, reason) of the last grouped call of this module: PATH_OPUS with reason None, or
# PATH_PER_GROUP with why the native kernels did not take the request. For tests and debugging.
last_dispatch: tuple[str, str | None] = (PATH_OPUS, None)


def _dispatched(path: str, reason: str | None = None) -> None:
    global last_dispatch
    last_dispatch = (path, reason)


def _host_unsupported(t: torch.Tensor) -> str | None:
    """Why the native kernels cannot run on the device of t (None: they can). Host facts only."""
    if _traced(t):
        return None  # the launch is recorded, nothing runs
    if t.device.type != "cuda" or _device_arch_and_cu(t.device)[0] != GFX950:
        return "device"
    return None


def _bf16(name: str, *tensors: torch.Tensor) -> None:
    for t in tensors:
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name}: a and b must be bf16, got {t.dtype}")


def _host_layout(name: str, layout: torch.Tensor, numel: int) -> torch.Tensor:
    """The backup's host copy of a layout tensor (int64); an integer 1-D tensor of numel entries."""
    if layout.dim() != 1 or layout.numel() != numel or layout.is_floating_point():
        raise ValueError(
            f"{name}: the group tensor must be a 1-D integer tensor of {numel} entries, "
            f"got {layout.dtype} {tuple(layout.shape)}"
        )
    return layout.to("cpu", torch.int64)


def _gen_opus_gemm_a16w16_grouped_launch_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    Y: torch.Tensor,
    group: torch.Tensor,
    workspace: torch.Tensor,
    kid: int,
    masked: bool,
) -> int:
    return _LAUNCHED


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
) -> int: ...


def get_mk_alignment_for_contiguous_layout() -> int:
    """Rows every group of a K-grouped layout is padded to. M-grouped layouts need no padding;
    one padded to this many rows is accepted as well."""
    return _GROUP_ALIGN


# B_N -> its M-grouped kid. Descending kids, so the lowest kid of a B_N is the one kept.
_M_KID_OF_B_N = {
    k.B_N: kid
    for kid, k in sorted(a16w16_m_grouped_kids.items(), reverse=True)
    if k.kind == "m_grouped"
}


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


def _m_grouped_per_group(a, b, d, group, masked) -> None:
    """The backup of the M-grouped interfaces: one dense GEMM per group, b [G, N, K] of any
    strides. It reads the group tensor on the host and rejects what the interface does not allow.
    """
    name = "m_grouped masked" if masked else "m_grouped contiguous"
    rank = 3 if masked else 2
    if a.dim() != rank or d.dim() != rank or b.dim() != 3:
        raise ValueError(
            f"{name}: needs a {'[G, max_m, K]' if masked else '[M, K]'}, b [G, N, K], "
            f"d {'[G, max_m, N]' if masked else '[M, N]'}"
        )
    G, N, K = b.shape
    M = a.shape[-2]
    if (
        a.shape[-1] != K
        or tuple(d.shape[-2:]) != (M, N)
        or (masked and (a.shape[0] != G or d.shape[0] != G))
    ):
        raise ValueError(
            f"{name}: shapes of a {tuple(a.shape)}, b {tuple(b.shape)} and d "
            f"{tuple(d.shape)} do not match"
        )
    _bf16(name, a, b, d)
    weights = b.transpose(1, 2)
    if (d.stride(-1) == 1 and d.stride(-2) < N and M > 1) or (
        masked and G > 1 and d.stride(0) < M * d.stride(1)
    ):
        raise ValueError(f"{name}: the rows or the groups of d overlap")
    if masked:
        # as the kernel: masked_m under 0 counts as 0, over max_m as max_m
        rows = _host_layout(name, group, G).clamp(min=0, max=M)
        for g, m in enumerate(rows.tolist()):
            if m:
                d[g, :m] = a[g, :m] @ weights[g]
        return
    _check_m_grouped_layout(group, G)
    layout = _host_layout(name, group, M)
    ids, counts = torch.unique_consecutive(layout, return_counts=True)
    start = 0
    for g, m in zip(ids.tolist(), counts.tolist()):
        if g >= 0:  # a negative id is padding: neither read nor written
            d[start : start + m] = a[start : start + m] @ weights[g]
        start += m


def _launch(a, b, d, group, kid, masked, *, check_layout=False):
    reason = _host_unsupported(a)
    if reason is None:
        if check_layout and not _traced(group):
            _check_m_grouped_layout(group, b.shape[0])
        if kid is None:
            kid = _M_KID_OF_B_N.get(256 if b.shape[1] >= 256 else 128)
        if kid is None:
            reason = "device"  # the images of this tile are not built
    if reason is None:
        # contiguous: the plan kernel's rows / first row per group (int32 [2 G])
        workspace = torch.empty(
            0 if masked else 2 * b.shape[0], dtype=torch.int32, device=a.device
        )
        status = _run_on_device_of(
            a,
            _opus_gemm_a16w16_grouped_launch_raw,
            a,
            b,
            d,
            group,
            workspace,
            kid,
            masked,
        )
        if status == _LAUNCHED:
            _dispatched(PATH_OPUS)
            return
        reason = _UNSUPPORTED[status]
    _m_grouped_per_group(a, b, d, group, masked)
    _dispatched(PATH_PER_GROUP, reason)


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
) -> int:
    return _LAUNCHED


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
) -> int: ...


# Split a group into segments of <= 1 / _SEG_SHARE of a CU's share of the work, at least _SEG_MIN rows.
_SEG_SHARE = 2
_SEG_MIN = 8192


# (B_M, B_N) -> its K-grouped kid. Descending kids, so the lowest kid of a tile is the one kept.
_K_KID_OF_TILE = {
    (k.B_M, k.B_N): kid
    for kid, k in sorted(a16w16_k_grouped_kids.items(), reverse=True)
}


def _k_kid_for(m: int, n: int) -> int | None:
    """K-grouped kid: a 256 tile edge where the output is at least that wide. None: the images of
    that tile are not built."""
    return _K_KID_OF_TILE.get((256 if m >= 256 else 128, 256 if n >= 256 else 128))


def _k_grouped_per_group(a, b, d, grouped_layout, c, pad) -> None:
    """The backup of the K-grouped interface: one dense GEMM per group, accumulated in fp32. It
    reads grouped_layout on the host and rejects what the interface does not allow."""
    name = "k_grouped"
    if a.dim() != 2 or b.dim() != 2 or d.dim() != 3:
        raise ValueError(f"{name}: needs a [R, M], b [R, N], d [G, M, N]")
    rows, groups = a.shape[0], d.shape[0]
    if b.shape[0] != rows or tuple(d.shape[1:]) != (a.shape[1], b.shape[1]):
        raise ValueError(
            f"{name}: shapes of a {tuple(a.shape)}, b {tuple(b.shape)} and d "
            f"{tuple(d.shape)} do not match"
        )
    _bf16(name, a, b)
    if d.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"{name}: d must be fp32 or bf16, got {d.dtype}")
    if c is not None and (c.dtype != torch.float32 or c.shape != d.shape):
        raise ValueError(f"{name}: c needs fp32 d and the shape of d")
    if c is not None and d.dtype != torch.float32:
        raise ValueError(f"{name}: bf16 d does not take c")
    # as the launcher: rows or matrices of d that overlap are invalid
    m, n, ldc, step = d.shape[1], d.shape[2], d.stride(1), d.stride(0)
    apart = ldc >= n > 0 and (groups == 1 or (step >= n and (step - n) // ldc >= m - 1))
    if groups and m and n and d.stride(2) == 1 and not apart:
        raise ValueError(f"{name}: the rows or the matrices of d overlap")
    _check_k_grouped_layout(grouped_layout, rows, pad)
    sizes = _host_layout(name, grouped_layout, groups).clamp(min=0).tolist()
    align = _GROUP_ALIGN if pad else 1
    start = 0
    for g, size in enumerate(sizes):
        x, w = a[start : start + size], b[start : start + size]
        out = x.t().float() @ w.float()  # no rows: zeros
        if c is not None:
            out += c[g]
        d[g] = out
        start += -(-size // align) * align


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


def _check_k_grouped_layout(grouped_layout: torch.Tensor, rows: int, pad: bool) -> None:
    """Reject an invalid K-grouped layout (the plan kernel traps on it): a group that, placed as
    the plan kernel places it (group g at the sum of the groups before it, each rounded up to
    _GROUP_ALIGN rows when pad), runs past the rows of a / b. Reads grouped_layout on the host.
    """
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

    M and N can be odd. Row-major inputs and outputs may have odd row pitches. An odd-width a / b
    that ends on a page boundary at the end of its device allocation runs on the backup: the
    kernel's last load takes the 2 bytes after it too.
    grouped_layout: int32 [G], rows of each group. It holds the same counts for padded and for
    packed rows, so pad says where the groups are:
    pad=True (default): group g starts at the row where the groups before it end, each rounded up
        to get_mk_alignment_for_contiguous_layout() (128) rows; the last group needs no padding.
    pad=False: packed rows, group g starts right after group g - 1.
    Optional fp32 c has the same shape and strides as d and may be d itself for in-place addition.
    seg_len: split long groups (default from the shape); segments add in order (deterministic).
    check_layout: True raises ValueError for a layout that runs past the rows of a / b (e.g.
    packed groups with pad=True). It reads
    grouped_layout on the host, which waits for the device, so it is off by default; unchecked,
    such a layout traps in the plan kernel (the process fails). Skipped under FakeTensor / meta
    tracing (no data to read).
    """
    reason = _host_unsupported(a)
    if reason is None and kid is None:
        kid = _k_kid_for(d.shape[1], d.shape[2])
        if kid is None:
            reason = "device"  # the images of this tile are not built
    if reason is not None:
        _k_grouped_per_group(a, b, d, grouped_layout, c, pad)
        _dispatched(PATH_PER_GROUP, reason)
        return
    f32 = d.dtype == torch.float32
    rows, groups = a.shape[0], d.shape[0]
    # at least 1: a / b with row pitch 0 (expanded rows) are declined by the launcher
    ld = max(a.stride(0), b.stride(0), 1) if a.dim() == b.dim() == 2 else 1
    if seg_len is None:
        # a meta tensor has no device to query (and launches nothing): any plan does
        cu_num = 1 if a.device.type == "meta" else _device_arch_and_cu(a.device)[1]
        seg_len, ws_numel = _k_grouped_plan(
            kid, cu_num, rows, groups, d.shape[1], d.shape[2], ld, f32
        )
    else:
        k = a16w16_k_grouped_kids[kid]
        tiles = -(-d.shape[1] // k.B_M) * -(-d.shape[2] // k.B_N)
        full = rows // seg_len if seg_len > 0 else 0
        ws_numel = 4 * (full + groups) + (groups * tiles if full else 0)
    if check_layout and not _traced(grouped_layout):
        _check_k_grouped_layout(grouped_layout, rows, pad)
    if (
        seg_len <= 0
        and rows > _k_max_rows(ld)
        and grouped_layout.dim() == 1
        and grouped_layout.numel()
        and not grouped_layout.is_floating_point()
        and not _traced(grouped_layout)
        # Only with this many rows can an unsplit group pass the kernel's 32-bit offsets (the
        # plan kernel would trap): the one case that reads the layout to choose the path.
        and int(grouped_layout.max()) > _k_max_rows(ld)
    ):
        _k_grouped_per_group(a, b, d, grouped_layout, c, pad)
        _dispatched(PATH_PER_GROUP, "bounds")
        return
    workspace = torch.empty(ws_numel, dtype=torch.int32, device=a.device)
    status = _run_on_device_of(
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
    if status == _LAUNCHED:
        _dispatched(PATH_OPUS)
        return
    _k_grouped_per_group(a, b, d, grouped_layout, c, pad)
    _dispatched(PATH_PER_GROUP, _UNSUPPORTED[status])


# ---- Per-group views: every group has its own (M_g, N_g) ------------------


def _views(name: str, a, b, d) -> tuple[list, list, list]:
    a, b, d = list(a), list(b), list(d)
    if not (len(a) == len(b) == len(d)):
        raise ValueError(
            f"{name}: a, b and d must list one view per group, got {len(a)}, {len(b)} "
            f"and {len(d)}"
        )
    if any(t.dim() != 2 for t in (*a, *b, *d)):
        raise ValueError(f"{name}: every view must be 2-D")
    return a, b, d


def _m_grouped_views(name: str, a, b, d, nn: bool) -> None:
    a, b, d = _views(name, a, b, d)
    if not a:
        return
    k_dim, n_dim = (0, 1) if nn else (1, 0)
    for g, (x, w, y) in enumerate(zip(a, b, d)):
        if x.shape[1] != w.shape[k_dim] or tuple(y.shape) != (
            x.shape[0],
            w.shape[n_dim],
        ):
            raise ValueError(
                f"{name}: group {g}: a {tuple(x.shape)}, b {tuple(w.shape)} and d "
                f"{tuple(y.shape)} do not match"
            )
    _bf16(name, *a, *b, *d)
    for x, w, y in zip(a, b, d):
        if x.shape[0] and y.shape[1]:
            y.copy_(x @ (w if nn else w.t()))
    _dispatched(PATH_PER_GROUP, "shape" if len({w.shape for w in b}) > 1 else "layout")


def grouped_bf16_gemm_nt(a, b, d) -> None:
    """d[g] = a[g] @ b[g].T for every group g, each with its own shape: a[g] [M_g, K_g],
    b[g] [N_g, K_g], d[g] [M_g, N_g] (lists of bf16 views of any strides, d[g] written in place).

    The shapes come from the views, so groups of different M_g and N_g are one call and nothing
    is read back from the device. Every request runs one dense GEMM per group. For groups of one
    N in one packed tensor, m_grouped_bf16_gemm_nt_contiguous is the native path."""
    _m_grouped_views("grouped_bf16_gemm_nt", a, b, d, False)


def grouped_bf16_gemm_nn(a, b, d) -> None:
    """d[g] = a[g] @ b[g] for every group g: a[g] [M_g, K_g], b[g] [K_g, N_g], d[g] [M_g, N_g].
    As grouped_bf16_gemm_nt with N-contiguous weights."""
    _m_grouped_views("grouped_bf16_gemm_nn", a, b, d, True)


def grouped_bf16_gemm_tn(a, b, d) -> None:
    """d[g] = a[g].T @ b[g] for every group g (weight gradient): a[g] [R_g, M_g], b[g] [R_g, N_g]
    bf16, d[g] [M_g, N_g] fp32 or bf16, written in place.

    Every request runs one dense GEMM per group, accumulated in fp32. For groups of one (M, N) in
    packed tensors, k_grouped_bf16_gemm_tn_contiguous is the native path."""
    name = "grouped_bf16_gemm_tn"
    a, b, d = _views(name, a, b, d)
    if not a:
        return
    for g, (x, w, y) in enumerate(zip(a, b, d)):
        if x.shape[0] != w.shape[0] or tuple(y.shape) != (x.shape[1], w.shape[1]):
            raise ValueError(
                f"{name}: group {g}: a {tuple(x.shape)}, b {tuple(w.shape)} and d "
                f"{tuple(y.shape)} do not match"
            )
    _bf16(name, *a, *b)
    if any(y.dtype not in (torch.float32, torch.bfloat16) for y in d):
        raise ValueError(f"{name}: d must be fp32 or bf16")
    for x, w, y in zip(a, b, d):
        y.copy_(x.t().float() @ w.float())
    _dispatched(PATH_PER_GROUP, "shape" if len({y.shape for y in d}) > 1 else "layout")
