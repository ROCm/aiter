# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FP8 blockscale grouped GEMMs with the DeepGEMM interfaces (gfx950 OPUS MXFP8 1x128 4-wave kids).

    m_grouped_fp8_blockscale_gemm_nt_contiguous(a, a_scale, b, b_scale, d, grouped_layout)
        a [M, K], a_scale [M, KB], b [G, N, K], b_scale [G, NB, KB], d [M, N]
    m_grouped_fp8_blockscale_gemm_nn_contiguous(a, a_scale, b, b_scale, d, grouped_layout)
        a [M, K], a_scale [M, KB], b [G, K, N], b_scale [G, KB, NB], d [M, N]
    m_grouped_fp8_blockscale_gemm_nt_masked(a, a_scale, b, b_scale, d, masked_m, expected_m)
        a [G, max_m, K], a_scale [G, max_m, KB], b [G, N, K], b_scale [G, NB, KB], d [G, max_m, N]
    k_grouped_fp8_blockscale_gemm_tn_contiguous(a, a_scale, b, b_scale, d, grouped_layout, c=None)
        a [R, M], a_scale [S, M], b [R, N], b_scale [S, N], d [G, M, N]

All groups of one of these calls share N (K-grouped: M and N). Groups with their own shapes go
through the per-group views, sequences holding one 2-D view per group, always one torch GEMM
per group:
    grouped_fp8_blockscale_gemm_nt(a, a_scale, b, b_scale, d)
        a[g] [M_g, K_g], a_scale[g] [M_g, KB_g], b[g] [N_g, K_g], b_scale[g] [NB_g, KB_g], d[g] [M_g, N_g]
    grouped_fp8_blockscale_gemm_nn(a, a_scale, b, b_scale, d)
        as nt, with b[g] [K_g, N_g] and b_scale[g] [KB_g, NB_g]
    grouped_fp8_blockscale_gemm_tn(a, a_scale, b, b_scale, d, c=None)
        a[g] [R_g, M_g], a_scale[g] [RB_g, M_g], b[g] [R_g, N_g], b_scale[g] [RB_g, N_g], d[g] [M_g, N_g]

FP8 e4m3 a / b, E8M0 scales (uint8 or float8_e8m0fnu, the byte e scales by 2^(e - 127), 255 is
NaN), nothing shuffled; d written in place. KB = ceil(K / 128), NB = ceil(N / 128),
RB = ceil(R / 128): one scale per 128 elements, the last block of a dimension can be partial.
M-grouped: a_scale 1x128 (a[m, k] takes a_scale[m, k // 128]), b_scale 128x128 (b[g, n, k]
takes b_scale[g, n // 128, k // 128]), bf16 d. K-grouped: scales 128x1 along the rows of each
group (its row r takes the group's scale row r // 128), fp32 or bf16 d, fp32 d adds c.
M-grouped grouped_layout: int32 [M], group of each row (negative: padding); masked_m: int32 [G],
rows of each group, read as 0 below 0 and as max_m above it.
K-grouped grouped_layout: int32 [G], rows of each group (negative: 0).

Dispatch. Every entry point computes every valid request. The OPUS kernels (PATH_OPUS) take a
gfx950 device with the grouped images built, a / b in its e4m3 encoding (float8_e4m3fn) and
    M-grouped: any K >= 1 (a K off the 128 grid is cut at K in its last K tile, which has
        its own scale block); a and d rows contiguous; b K-contiguous [G, N, K] (NT) or
        N-contiguous [G, K, N] (NN) and b_scale stored as b; a_scale M-contiguous (storage
        [KB, M], e.g. per_1x128 quant with transpose_scale); a scale dimension of one block
        has no storage order (a_scale [M, 1] is taken as stored); G <= 4096 (contiguous);
    K-grouped: a, b, the scales and the matrices of d row-major; c with the strides of d;
    a contiguous layout tensor, and shapes inside the kernels' 32-bit offsets and grid limits.
A valid request outside that (K = 0, another scale or operand layout, another device, a
bound) is chosen before any launch, from host facts only (shapes, strides, dtypes, the device
and the launcher's checked bounds: the launcher returns a status and launches nothing), and runs
one dense GEMM per group in torch (PATH_PER_GROUP): the operands dequantized with their block
scales and accumulated in float64, then rounded to the dtype of d; fp32 d adds c, as on the
kernels. That backup reads the layout on the host. An invalid request (dtypes, shapes that do
not match, a d that overlaps itself) is a ValueError on either path, before anything runs.
backend=None chooses as above; "per_group" forces the backup; "opus" forces the kernels and
raises RuntimeError for a request they do not take. The per-group views take no backend: they
are the backup of every request. last_dispatch holds the (path, reason) of the last call.

Layout contract (the kernels read grouped_layout on the GPU, nothing is synchronized on the host):
    M-grouped contiguous: each group occupies one consecutive run starting at any row; ids are < G.
        Both packed rows and rows padded with -1 are accepted. Padding rows are left untouched.
    K-grouped with pad=True rounds each group's operand rows up to 128 and uses S = R/128.
        With pad=False, each group uses exactly K_g operand rows without gaps between groups.
        In both cases each group uses ceil(K_g / 128) scale rows.
A violation never computes the wrong rows silently. On the OPUS path the plan kernel traps on an
M-grouped layout outside the contract and on K-grouped layouts past the operand or scale rows. The
process fails (the runtime aborts with HSA_STATUS_ERROR_EXCEPTION, or a later launch raises a HIP
launch failure), without naming the row. To find the cause, rerun the call with check_layout=True.
check_layout=True verifies the layout on the host first and raises a ValueError that names the row /
group. That reads grouped_layout back, one device-to-host synchronization per call: the call returns
only after the GPU work queued before it (not ~20 us after it was made) and the host spends
20 - 150 us on the check (M 4096 - 262144; K-grouped ~25 us). It is off by default; pass True to
debug a layout. The backup has the layout on the host and always raises that ValueError.
"""

import functools
import logging

import numpy as np
import torch

from csrc.opus_gemm.opus_gemm_a8w8_blockscale_grouped_common import (
    a8w8_blockscale_k_grouped_kids,
    a8w8_blockscale_m_grouped_kids,
)

from ...jit.core import compile_ops
from ._arch import GFX950, _device_arch_and_cu
from ._grouped_launch import _run_on_device_of, _traced

logger = logging.getLogger("aiter")

_GROUP_ALIGN = 128  # OPUS_A8W8_BS_GROUP_ALIGN
_SCALE_BLOCK = 128  # elements one E8M0 scale covers
_K_GROUPED_ITEM_INTS = 5  # OPUS_A8W8_BS_K_GROUPED_ITEM_INTS
_M_GROUPED_PLAN_MAX_GROUPS = 4096  # OPUS_A8W8_BS_M_GROUPED_PLAN_MAX_GROUPS
_INT_MAX = 2**31 - 1
# Split a group into segments of <= 1 / _SEG_SHARE of a CU's share of the work, at least _SEG_MIN rows.
_SEG_SHARE = 2
_SEG_MIN = 8192

# OpusA8W8BsGroupedStatus of the launchers (csrc/opus_gemm/include/opus_gemm.h): 0 launched, else
# a valid request the kernels do not take; nothing was launched and the backup runs.
_LAUNCHED = 0
_UNSUPPORTED = {1: "device", 2: "shape", 3: "layout", 4: "bounds"}

PATH_OPUS = "opus"
PATH_PER_GROUP = "per_group"
_BACKENDS = (PATH_OPUS, PATH_PER_GROUP)

# (path, reason) of the last grouped call of this module: PATH_OPUS with reason None, or
# PATH_PER_GROUP with why the OPUS kernels did not run it: "forced" (backend), "device", "shape",
# "layout" or "bounds". For tests and debugging.
last_dispatch: tuple[str, str | None] = (PATH_OPUS, None)

_FP8 = tuple(
    t
    for t in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
    )
    if t is not None
)
_OPUS_FP8 = getattr(torch, "float8_e4m3fn", None)  # the encoding gfx950 implements
_E8M0 = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))

# The backup dequantizes and accumulates in float64: every fp8 value times every E8M0 scale is
# exact there (an operand reaches 2^136, past fp32), as is every product of two of them.
_ACC = torch.float64
# float64 elements of one dequantized run of an operand, and of one run of rows of the result
_CHUNK_ELEMS = 1 << 25


def _dispatched(path: str, reason: str | None = None) -> None:
    global last_dispatch
    last_dispatch = (path, reason)


@functools.cache
def _note_backup(name: str, reason: str) -> None:
    """Say once per entry point and reason that the kernels did not take a request."""
    logger.warning(
        "%s: the OPUS kernels do not take this request (%s); it runs one torch GEMM per group. "
        "See the dispatch notes of aiter/ops/opus/gemm_op_a8w8_blockscale_grouped.py",
        name,
        reason,
    )


def _check_backend(name: str, backend: str | None) -> None:
    """Reject a pin naming a backend these entry points do not have."""
    if backend is not None and backend not in _BACKENDS:
        raise ValueError(
            f"{name}: backend must be one of {_BACKENDS} or None, got {backend!r}"
        )


def _host_reason(backend, traced: bool, a, b) -> str | None:
    """Why a call does not go to the OPUS kernels, from what the host knows without a launch
    (None: it does)."""
    if backend == PATH_PER_GROUP:
        return "forced"
    if traced:
        return None  # the launch is recorded, nothing runs
    if a.device.type != "cuda" or _device_arch_and_cu(a.device)[0] != GFX950:
        return "device"
    if a.dtype != _OPUS_FP8 or b.dtype != _OPUS_FP8:
        return "device"  # the e4m3 encoding of another device
    return None


def _to_backup(name: str, backend, reason: str, traced: bool = False) -> None:
    """A request goes to the backup for reason: raise where that must not run."""
    if backend == PATH_OPUS:
        raise RuntimeError(
            f"{name}: backend='opus', but the OPUS kernels do not take this request ({reason})"
        )
    if traced:
        raise RuntimeError(
            f"{name}: the OPUS kernels do not take this request ({reason}) and its backup "
            "cannot be traced (it reads the layout on the host)"
        )
    if reason != "forced":
        _note_backup(name, reason)


def _launch(check, request, t: torch.Tensor, launcher, *args) -> str | None:
    """launcher(*args) on the device of t. None: the kernels run the request; else why they do
    not take it (nothing was launched, and the request is not checked yet).

    The launcher checks the request it runs, so a launch costs no check on the host. Where it
    objects, check(*request) names an invalid request (ValueError); what is left is the
    launcher's own error, e.g. the reason of a strict launch."""
    try:
        status = _run_on_device_of(t, launcher, *args)
    except RuntimeError:
        check(*request)
        raise
    return None if status == _LAUNCHED else _UNSUPPORTED[status]


# ---- Requests ---------------------------------------------------------------


def _self_overlapping(t: torch.Tensor) -> bool:
    """Two elements of t at one address (an expanded tensor, rows closer than their width).
    Taken from the smallest stride up, every dimension must step past the extent of the ones
    before it, as it does in any slice, transpose or permutation of a dense tensor."""
    if t.numel() == 0:
        return False
    extent = 0
    for stride, size in sorted(zip(t.stride(), t.shape)):
        if size > 1:
            if stride <= extent:
                return True
            extent += (size - 1) * stride
    return False


def _check_dtypes(name: str, a, a_scale, b, b_scale, d, d_dtypes) -> None:
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"{name}: a and b must be fp8 e4m3, got {a.dtype}, {b.dtype}")
    if a_scale.dtype not in _E8M0 or b_scale.dtype not in _E8M0:
        raise ValueError(
            f"{name}: the scales must be E8M0 (uint8 or float8_e8m0fnu), got "
            f"{a_scale.dtype}, {b_scale.dtype}"
        )
    if d.dtype not in d_dtypes:
        raise ValueError(
            f"{name}: d must be {' or '.join(str(t) for t in d_dtypes)}, got {d.dtype}"
        )


def _check_output(name: str, d: torch.Tensor, *others: torch.Tensor) -> None:
    if any(t.device != d.device for t in others):
        raise ValueError(f"{name}: all tensors must be on one device")
    if _self_overlapping(d):
        raise ValueError(
            f"{name}: elements of d overlap (shape {tuple(d.shape)}, strides {d.stride()})"
        )


_M_SHAPES = {
    "nt": "a [M, K], a_scale [M, KB], b [G, N, K], b_scale [G, NB, KB], d [M, N]",
    "nn": "a [M, K], a_scale [M, KB], b [G, K, N], b_scale [G, KB, NB], d [M, N]",
    "masked": "a [G, max_m, K], a_scale [G, max_m, KB], b [G, N, K], b_scale [G, NB, KB], "
    "d [G, max_m, N]",
}


def _check_m_grouped_request(
    name, kind, a, a_scale, b, b_scale, d, group, masked
) -> None:
    """ValueError unless the tensors are a request of an M-grouped interface; b [G, N, K] and
    b_scale [G, NB, KB] (NT order, as a view for NN). Host facts only."""
    rank = 3 if masked else 2
    if not (a.dim() == a_scale.dim() == d.dim() == rank) or b.dim() != 3:
        raise ValueError(f"{name}: needs {_M_SHAPES[kind]}")
    G, N, K = b.shape
    M = a.shape[-2]
    lead = (G,) if masked else ()
    kb, nb = -(-K // _SCALE_BLOCK), -(-N // _SCALE_BLOCK)
    if (
        b_scale.dim() != 3
        or a.shape != (*lead, M, K)
        or d.shape != (*lead, M, N)
        or a_scale.shape != (*lead, M, kb)
        or b_scale.shape != (G, nb, kb)
    ):
        raise ValueError(
            f"{name}: needs {_M_SHAPES[kind]} with KB = ceil(K / 128), NB = ceil(N / 128); "
            f"got a {tuple(a.shape)}, a_scale {tuple(a_scale.shape)}, b {tuple(b.shape)}, "
            f"b_scale {tuple(b_scale.shape)}, d {tuple(d.shape)} (b and b_scale as [G, N, K])"
        )
    entries = G if masked else M
    if group.dim() != 1 or group.numel() != entries or group.dtype != torch.int32:
        raise ValueError(
            f"{name}: {'masked_m' if masked else 'grouped_layout'} must be int32 "
            f"[{'G' if masked else 'M'}] = [{entries}], got {group.dtype} {tuple(group.shape)}"
        )
    _check_dtypes(name, a, a_scale, b, b_scale, d, (torch.bfloat16,))
    _check_output(name, d, a, a_scale, b, b_scale, group)


def _check_k_grouped_request(
    name, a, a_scale, b, b_scale, d, grouped_layout, c, seg_len, pad
) -> None:
    """ValueError unless the tensors are a request of the K-grouped interface. Host facts only."""
    shapes = "a [R, M], a_scale [S, M], b [R, N], b_scale [S, N], d [G, M, N]"
    if not (a.dim() == a_scale.dim() == b.dim() == b_scale.dim() == 2) or d.dim() != 3:
        raise ValueError(f"{name}: needs {shapes}")
    R, M = a.shape
    N = b.shape[1]
    G, S = d.shape[0], a_scale.shape[0]
    if (
        b.shape[0] != R
        or d.shape != (G, M, N)
        or a_scale.shape != (S, M)
        or b_scale.shape != (S, N)
    ):
        raise ValueError(
            f"{name}: needs {shapes}; got a {tuple(a.shape)}, a_scale {tuple(a_scale.shape)}, "
            f"b {tuple(b.shape)}, b_scale {tuple(b_scale.shape)}, d {tuple(d.shape)}"
        )
    if pad and (R % _GROUP_ALIGN != 0 or S != R // _GROUP_ALIGN):
        raise ValueError(
            f"{name}: pad=True needs R a multiple of {_GROUP_ALIGN} and S = R / {_GROUP_ALIGN}, "
            f"got R = {R}, S = {S}"
        )
    if (
        grouped_layout.dim() != 1
        or grouped_layout.numel() != G
        or grouped_layout.dtype != torch.int32
    ):
        raise ValueError(
            f"{name}: grouped_layout must be int32 [G] = [{G}], got {grouped_layout.dtype} "
            f"{tuple(grouped_layout.shape)}"
        )
    _check_dtypes(name, a, a_scale, b, b_scale, d, (torch.float32, torch.bfloat16))
    f32 = d.dtype == torch.float32
    if c is not None and not (f32 and c.dtype == d.dtype and c.shape == d.shape):
        raise ValueError(
            f"{name}: c needs fp32 d and must be fp32 of its shape, got d {d.dtype} "
            f"{tuple(d.shape)}, c {c.dtype} {tuple(c.shape)}"
        )
    if seg_len is not None and seg_len > 0 and (not f32 or seg_len % _GROUP_ALIGN):
        raise ValueError(
            f"{name}: seg_len = {seg_len} needs fp32 d and a multiple of {_GROUP_ALIGN}"
        )
    others = (a, a_scale, b, b_scale, grouped_layout)
    _check_output(name, d, *others, *(() if c is None else (c,)))


# ---- Layouts (read on the host) ---------------------------------------------


def _m_grouped_runs(grouped_layout: torch.Tensor, groups: int):
    """(group, first row, rows) arrays of the runs of an M-grouped contiguous layout [M]; ValueError
    unless it meets the contract: ids < G, every group one run of rows."""
    # the one synchronization; numpy: torch's CPU thread pool costs more than these M-element passes
    lay = grouped_layout.cpu().numpy()
    # a run of a group starts where the id differs from the row before, and ends before the next
    # row that differs
    start = lay >= 0
    end = start.copy()
    start[1:] &= lay[1:] != lay[:-1]
    end[:-1] &= lay[1:] != lay[:-1]
    first = np.flatnonzero(start)
    ids = lay[first]
    if ids.size == 0:
        return ids, first, first
    if int(ids.max()) >= groups:
        r = int(first[ids >= groups][0])
        raise ValueError(
            f"grouped_layout[{r}] = {int(lay[r])}: group ids must be < G = {groups}"
        )
    runs = np.bincount(ids, minlength=groups)
    if int(runs.max()) > 1:
        g = int(np.flatnonzero(runs > 1)[0])
        raise ValueError(f"grouped_layout: the rows of group {g} are not consecutive")
    return ids, first, np.flatnonzero(end) + 1 - first


def _check_m_grouped_layout(grouped_layout: torch.Tensor, groups: int) -> None:
    """Raise ValueError unless grouped_layout [M] meets the M-grouped contiguous contract."""
    if grouped_layout.dim() != 1 or grouped_layout.dtype != torch.int32:
        return  # the entry point rejects the tensor itself
    _m_grouped_runs(grouped_layout, groups)


def _k_grouped_sizes(
    grouped_layout: torch.Tensor, rows: int, scale_rows: int, pad: bool = True
) -> torch.Tensor:
    """Rows of every group of a K-grouped layout [G] (int64, on the host; negative: 0); ValueError
    unless the groups fit the operand rows and the scale rows."""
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
    return size


def _check_k_grouped_layout(
    grouped_layout: torch.Tensor, rows: int, scale_rows: int, pad: bool = True
) -> None:
    """Raise ValueError unless grouped_layout [G] fits the operand and the scale rows."""
    if grouped_layout.dim() != 1 or grouped_layout.dtype != torch.int32:
        return  # the entry point rejects the tensor itself
    _k_grouped_sizes(grouped_layout, rows, scale_rows, pad)


# ---- Backup: one dense GEMM per group ---------------------------------------


def _dequant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """float64 [rows, cols]: fp8 x [rows, cols] times its E8M0 scales [rows, ceil(cols / 128)],
    one per row and 128 columns."""
    e = scale.view(torch.uint8)
    value = torch.exp2(e.to(_ACC) - 127).masked_fill_(e == 255, float("nan"))
    value = value.repeat_interleave(_SCALE_BLOCK, dim=1)[:, : x.shape[1]]
    return x.to(_ACC).mul_(value)


def _blockscale_gemm(a, a_scale, b, b_scale) -> torch.Tensor:
    """float64 [I, J]: the sum over k of a[i, k] b[j, k], each with its scale; fp8 a [I, K] and
    b [J, K], E8M0 a_scale [I, ceil(K / 128)] and b_scale [J, ceil(K / 128)], any strides. K is
    taken in runs of whole scale blocks, which bounds the dequantized copies."""
    (rows, k), cols = a.shape, b.shape[0]
    out = torch.zeros(rows, cols, dtype=_ACC, device=a.device)
    step = max(_CHUNK_ELEMS // max(rows + cols, 1) // _SCALE_BLOCK, 1) * _SCALE_BLOCK
    for k0 in range(0, k, step):
        k1 = min(k0 + step, k)
        blocks = slice(k0 // _SCALE_BLOCK, -(-k1 // _SCALE_BLOCK))
        out.addmm_(
            _dequant(a[:, k0:k1], a_scale[:, blocks]),
            _dequant(b[:, k0:k1], b_scale[:, blocks]).t(),
        )
    return out


def _write_rows(d, a, a_scale, b, b_scale) -> None:
    """d [m, N] = a [m, K] @ b [N, K].T with their scales, b_scale [NB, KB] 128x128; in runs of
    rows that bound the float64 copy of d."""
    if a.shape[0] == 0 or d.shape[1] == 0:
        return
    b_scale = b_scale.repeat_interleave(_SCALE_BLOCK, dim=0)[: b.shape[0]]
    step = max(_CHUNK_ELEMS // d.shape[1], 1)
    for r0 in range(0, a.shape[0], step):
        rows = slice(r0, r0 + step)
        d[rows] = _blockscale_gemm(a[rows], a_scale[rows], b, b_scale)


def _write_matrix(d, a, a_scale, b, b_scale, c) -> None:
    """d [M, N] = (c +) a [R, M].T @ b [R, N] with their scales [ceil(R / 128), M or N], 128x1
    along the rows; no rows: d = c, or 0."""
    out = _blockscale_gemm(a.t(), a_scale.t(), b.t(), b_scale.t())
    if c is not None:
        out += c
    d.copy_(out)


def _m_grouped_per_group(a, a_scale, b, b_scale, d, group, masked) -> None:
    """The backup of the M-grouped interfaces: one dense GEMM per group, b [G, N, K] and b_scale
    [G, NB, KB] of any strides. It reads the group tensor on the host and raises ValueError for a
    contiguous layout outside the contract."""
    if masked:
        # the kernel reads a count below 0 as 0 and one above max_m as max_m
        counts = group.to("cpu", torch.int64).clamp(0, a.shape[1]).tolist()
        for g, m in enumerate(counts):
            _write_rows(d[g, :m], a[g, :m], a_scale[g, :m], b[g], b_scale[g])
        return
    ids, first, rows = _m_grouped_runs(group, b.shape[0])
    for g, r0, m in zip(ids.tolist(), first.tolist(), rows.tolist()):
        run = slice(r0, r0 + m)  # padding rows are in no run: neither read nor written
        _write_rows(d[run], a[run], a_scale[run], b[g], b_scale[g])


def _k_grouped_per_group(a, a_scale, b, b_scale, d, grouped_layout, c, pad) -> None:
    """The backup of the K-grouped interface: one dense GEMM per group. It reads grouped_layout
    on the host and raises ValueError for a layout past the operand or the scale rows.
    """
    sizes = _k_grouped_sizes(grouped_layout, a.shape[0], a_scale.shape[0], pad)
    row0 = scale0 = 0
    for g, size in enumerate(sizes.tolist()):
        blocks = -(-size // _GROUP_ALIGN)
        rows, scales = slice(row0, row0 + size), slice(scale0, scale0 + blocks)
        _write_matrix(
            d[g],
            a[rows],
            a_scale[scales],
            b[rows],
            b_scale[scales],
            None if c is None else c[g],
        )
        row0 += blocks * _GROUP_ALIGN if pad else size
        scale0 += blocks


# ---- M-grouped --------------------------------------------------------------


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
    cap = (_INT_MAX // ld_bytes - tail_rows) // align * align
    seg = min(
        max(rows * tiles // (cu_num * _SEG_SHARE) // align * align, _SEG_MIN), cap
    )
    # under one block per segment (seg < align): no split, the launcher reports the bounds
    if rows <= seg or seg < align:
        return 0, _K_GROUPED_ITEM_INTS * groups
    return seg, _K_GROUPED_ITEM_INTS * (rows // seg + groups) + groups * tiles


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
    strict: bool = False,
) -> int:
    return _LAUNCHED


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
    strict: bool = False,
) -> int: ...


# B_N -> the lowest registered M-grouped kid with that tile width
_M_GROUPED_KID_OF_B_N: dict[int, int] = {}
for _kid, _k in sorted(a8w8_blockscale_m_grouped_kids.items()):
    _M_GROUPED_KID_OF_B_N.setdefault(_k.B_N, _kid)
del _kid, _k


def _kid_for(n: int) -> int | None:
    """M-grouped kid for output width n: B_N 256 when it divides n, else 128. None: the images of
    that tile are not built (csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family
    a8w8_blockscale_grouped)."""
    return _M_GROUPED_KID_OF_B_N.get(256 if n % 256 == 0 else 128)


def _m_grouped_opus(
    name, kind, a, a_scale, b, b_scale, d, group, kid, check_layout, backend
) -> str | None:
    """One M-grouped call on the OPUS kernels; b [G, N, K] and b_scale [G, NB, KB] (NT order, as
    a view for NN). None: launched. Else why the kernels do not take the request: nothing was
    launched and the request is valid (an invalid one is a ValueError), for the caller's backup.
    """
    masked = kind == "masked"
    request = (name, kind, a, a_scale, b, b_scale, d, group, masked)
    traced = _traced(a)
    reason = _host_reason(backend, traced, a, b)
    # A launch leaves the request to the launcher's checks. Checked here first: what goes to the
    # backup, a traced call (nothing runs), one that reads the layout, a b without the G and N
    # of a launch.
    checked = reason is not None or traced or check_layout or b.dim() != 3
    if checked:
        _check_m_grouped_request(*request)
    if reason is None:
        groups = b.shape[0]
        if kid is None:
            kid = _kid_for(b.shape[1])
        if kid is None:
            reason = "device"  # the images of this tile are not built
        elif not masked and groups > _M_GROUPED_PLAN_MAX_GROUPS:
            reason = "bounds"  # as the launcher, before a workspace of 2 G entries is allocated
    if reason is None:
        # the consecutive-run contract is the contiguous layout's only (masked_m holds row counts)
        if check_layout and not masked and not traced:
            _m_grouped_runs(group, groups)
        # contiguous: the plan kernel's rows / first row per group (int32 [2 G])
        workspace = torch.empty(
            0 if masked else 2 * groups, dtype=torch.int32, device=a.device
        )
        reason = _launch(
            _check_m_grouped_request,
            request,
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
            traced or backend == PATH_OPUS,  # no backup to run: the launcher throws
        )
        if reason is None:
            _dispatched(PATH_OPUS)
            return None
    if not checked:  # no backup runs an unchecked request
        _check_m_grouped_request(*request)
    return reason


def _m_grouped(
    name, kind, a, a_scale, b, b_scale, d, group, kid, check_layout, backend
) -> None:
    """One M-grouped call: the OPUS kernels where they take it, else one GEMM per group."""
    _check_backend(name, backend)
    reason = _m_grouped_opus(
        name, kind, a, a_scale, b, b_scale, d, group, kid, check_layout, backend
    )
    if reason is None:
        return
    _to_backup(name, backend, reason, _traced(a))
    _m_grouped_per_group(a, a_scale, b, b_scale, d, group, kind == "masked")
    _dispatched(PATH_PER_GROUP, reason)


def m_grouped_fp8_blockscale_gemm_nt_contiguous(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    kid: int | None = None,
    check_layout: bool = False,
    *,
    backend: str | None = None,  # None: automatic; "opus" / "per_group": forced
) -> None:
    """d[rows of group g] = (a * a_scale)[rows of g] @ (b[g] * b_scale[g]).T; b [G, N, K].

    grouped_layout: int32 [M], the group of each row. Each group occupies one consecutive run
    starting at any row. Rows labeled -1 are padding and are left untouched.
    check_layout: True verifies that on the host first (one device-to-host synchronization;
    ValueError naming the row). Skipped under FakeTensor / meta tracing (no data to read).
    backend: None runs the OPUS kernels where they take the request and one torch GEMM per group
    otherwise (see the module docstring); "per_group" forces the latter, "opus" the former.
    """
    _m_grouped(
        "m_grouped_fp8_blockscale_gemm_nt_contiguous",
        "nt",
        a,
        a_scale,
        b,
        b_scale,
        d,
        grouped_layout,
        kid,
        check_layout,
        backend,
    )


def m_grouped_fp8_blockscale_gemm_nn_contiguous(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    d: torch.Tensor,
    grouped_layout: torch.Tensor,
    kid: int | None = None,
    check_layout: bool = False,
    *,
    backend: str | None = None,  # None: automatic; "opus" / "per_group": forced
) -> None:
    """d[rows of group g] = (a * a_scale)[rows of g] @ (b[g] * b_scale[g]); b [G, K, N],
    b_scale [G, KB, NB] (the weight of the NT GEMM and its scale, as stored).

    grouped_layout / check_layout / backend: as m_grouped_fp8_blockscale_gemm_nt_contiguous.
    """
    name = "m_grouped_fp8_blockscale_gemm_nn_contiguous"
    if b.dim() != 3 or b_scale.dim() != 3:
        raise ValueError(f"{name}: needs {_M_SHAPES['nn']}")
    _m_grouped(
        name,
        "nn",
        a,
        a_scale,
        b.transpose(1, 2),
        b_scale.transpose(1, 2),
        d,
        grouped_layout,
        kid,
        check_layout,
        backend,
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
    *,
    backend: str | None = None,  # None: automatic; "opus" / "per_group": forced
) -> None:
    """d[g, :masked_m[g]] = (a * a_scale)[g, :masked_m[g]] @ (b[g] * b_scale[g]).T. The other
    rows of d are left untouched; masked_m[g] is read as 0 below 0 and as max_m above it.
    expected_m: kept for the DeepGEMM signature (the tiles follow masked_m).
    backend: as m_grouped_fp8_blockscale_gemm_nt_contiguous."""
    _m_grouped(
        "m_grouped_fp8_blockscale_gemm_nt_masked",
        "masked",
        a,
        a_scale,
        b,
        b_scale,
        d,
        masked_m,
        kid,
        False,
        backend,
    )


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
    strict: bool = False,
) -> int:
    return _LAUNCHED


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
    strict: bool = False,
) -> int: ...


def _k_kid() -> int | None:
    """The K-grouped kid (256 x 256 tiles). None: its images are not built
    (csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a8w8_blockscale_grouped).
    """
    return min(a8w8_blockscale_k_grouped_kids, default=None)


def _k_grouped_opus(
    name,
    a,
    a_scale,
    b,
    b_scale,
    d,
    grouped_layout,
    c,
    kid,
    seg_len,
    check_layout,
    pad,
    backend,
) -> str | None:
    """One K-grouped call on the OPUS kernels. None: launched. Else why the kernels do not take
    the request: nothing was launched and the request is valid (an invalid one is a ValueError),
    for the caller's backup."""
    request = (name, a, a_scale, b, b_scale, d, grouped_layout, c, seg_len, pad)
    traced = _traced(a)
    reason = _host_reason(backend, traced, a, b)
    # A launch leaves the request to the launcher's checks. Checked here first: what goes to the
    # backup, a traced call (nothing runs), one that reads the layout, tensors without the
    # dimensions a launch is planned by.
    checked = (
        reason is not None
        or traced
        or check_layout
        or not (a.dim() == b.dim() == a_scale.dim() == 2 and d.dim() == 3)
    )
    if checked:
        _check_k_grouped_request(*request)
    if reason is None and kid is None:
        kid = _k_kid()
        if kid is None:
            reason = "device"  # the images are not built
    if reason is None:
        k = a8w8_blockscale_k_grouped_kids.get(kid)
        if k is None:
            raise ValueError(f"{name}: unknown kid {kid} (or its images are not built)")
        rows, groups = a.shape[0], d.shape[0]
        f32 = d.dtype == torch.float32
        ld = max(a.stride(0), b.stride(0), 1)
        tiles = -(-d.shape[1] // k.B_M) * -(-d.shape[2] // k.B_N)
        if seg_len is None:
            # a meta tensor has no device to query (and launches nothing): any plan does
            cu_num = 1 if a.device.type == "meta" else _device_arch_and_cu(a.device)[1]
            seg_len, ws_numel = _k_grouped_seg_plan(
                k.B_M, k.B_N, cu_num, rows, groups, d.shape[1], d.shape[2], ld, f32, 128
            )
        else:
            full = rows // seg_len if seg_len > 0 else 0
            ws_numel = _K_GROUPED_ITEM_INTS * (full + groups) + (
                groups * tiles if full else 0
            )
        items = (rows // seg_len if seg_len > 0 else 0) + groups
        if items * max(tiles, _K_GROUPED_ITEM_INTS) > _INT_MAX:
            reason = "bounds"  # as the launcher, before a workspace of that size is allocated
    if reason is None and not traced:
        sizes = None
        if check_layout:
            sizes = _k_grouped_sizes(grouped_layout, rows, a_scale.shape[0], pad)
        # A segment is addressed with 32-bit byte offsets: at most max_rows rows. Only with more
        # rows than that can an unsplit group pass it (the plan kernel would trap): the one case
        # that reads the layout to choose the path.
        max_rows = _INT_MAX // ld - 128
        if seg_len <= 0 and rows > max_rows and groups:
            if not checked:  # the layout tensor itself, before it is read
                _check_k_grouped_request(*request)
                checked = True
            biggest = sizes.max() if sizes is not None else grouped_layout.max()
            if int(biggest) > max_rows:
                reason = "bounds"
    if reason is None:
        workspace = torch.empty(ws_numel, dtype=torch.int32, device=a.device)
        reason = _launch(
            _check_k_grouped_request,
            request,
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
            traced or backend == PATH_OPUS,  # no backup to run: the launcher throws
        )
        if reason is None:
            _dispatched(PATH_OPUS)
            return None
    if not checked:  # no backup runs an unchecked request
        _check_k_grouped_request(*request)
    return reason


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
    backend: str | None = None,  # None: automatic; "opus" / "per_group": forced
) -> None:
    """d[g] = (c[g] +) (a * a_scale)[rows of g].T @ (b * b_scale)[rows of g]; a [R, M], b [R, N],
    d [G, M, N], a_scale [S, M], b_scale [S, N].

    grouped_layout is int32 [G] with the valid token rows K_g of each group in either mode.
    With pad=True (default), round each group's operand rows up to 128 and set S = R / 128.
    With pad=False, each group starts directly after the K_g rows of the preceding group.
    Both operands use 128x1 scales within each group. Each group uses ceil(K_g / 128) scale rows
    stored directly after the scales of the preceding group.
    c (fp32 d): source of any strides, or d itself (in-place +=). A group without rows gives
    d[g] = c[g], or 0.
    seg_len: split long groups (default from the shape); segments add in order (deterministic).
    Without a split (bf16 d, seg_len 0) the kernel takes groups of at most
    INT_MAX / max(row pitch of a, b) - 128 rows; a longer one runs on the backup. That bound can
    only be passed when R itself is past it: only then is grouped_layout read back to choose.
    check_layout: True verifies grouped_layout on the host (one device-to-host sync; ValueError).
    backend: None runs the OPUS kernels where they take the request and one torch GEMM per group
    otherwise (see the module docstring); "per_group" forces the latter, "opus" the former.
    """
    name = "k_grouped_fp8_blockscale_gemm_tn_contiguous"
    _check_backend(name, backend)
    reason = _k_grouped_opus(
        name,
        a,
        a_scale,
        b,
        b_scale,
        d,
        grouped_layout,
        c,
        kid,
        seg_len,
        check_layout,
        pad,
        backend,
    )
    if reason is None:
        return
    _to_backup(name, backend, reason, _traced(a))
    _k_grouped_per_group(a, a_scale, b, b_scale, d, grouped_layout, c, pad)
    _dispatched(PATH_PER_GROUP, reason)


# ---- Per-group views: every group has its own shape -------------------------


def _views(name: str, *lists) -> list[list[torch.Tensor]]:
    """The lists of 2-D views of a per-group call, one view per group in each."""
    lists = [list(views) for views in lists]
    if len({len(views) for views in lists}) > 1:
        raise ValueError(
            f"{name}: every argument must list one view per group, got "
            f"{[len(views) for views in lists]} views"
        )
    if any(t.dim() != 2 for views in lists for t in views):
        raise ValueError(f"{name}: every view must be 2-D")
    return lists


def _m_grouped_views(name, a, a_scale, b, b_scale, d, nn: bool) -> None:
    a, a_scale, b, b_scale, d = _views(name, a, a_scale, b, b_scale, d)
    if not a:
        return
    if nn:  # weights and their scales in NT order
        b, b_scale = [w.t() for w in b], [s.t() for s in b_scale]
    for g, (x, sx, w, sw, y) in enumerate(zip(a, a_scale, b, b_scale, d)):
        (m, k), n = x.shape, w.shape[0]
        kb, nb = -(-k // _SCALE_BLOCK), -(-n // _SCALE_BLOCK)
        if (
            w.shape[1] != k
            or y.shape != (m, n)
            or sx.shape != (m, kb)
            or sw.shape != (nb, kb)
        ):
            order = "[KB_g, NB_g]" if nn else "[NB_g, KB_g]"
            raise ValueError(
                f"{name}: group {g} needs a [M_g, K_g], a_scale [M_g, KB_g], b "
                f"{'[K_g, N_g]' if nn else '[N_g, K_g]'}, b_scale {order}, d [M_g, N_g] with "
                f"KB_g = ceil(K_g / 128), NB_g = ceil(N_g / 128); got a {tuple(x.shape)}, "
                f"a_scale {tuple(sx.shape)}, b and b_scale as [N_g, K_g] {tuple(w.shape)}, "
                f"{tuple(sw.shape)}, d {tuple(y.shape)}"
            )
        _check_dtypes(name, x, sx, w, sw, y, (torch.bfloat16,))
        _check_output(name, y, x, sx, w, sw, d[0])
    for x, sx, w, sw, y in zip(a, a_scale, b, b_scale, d):
        _write_rows(y, x, sx, w, sw)
    # shape: groups of different (N, K), which no kernel takes; layout: one (N, K) given as
    # views (packed in one tensor it is a request of the shared-width interfaces)
    _dispatched(PATH_PER_GROUP, "shape" if len({w.shape for w in b}) > 1 else "layout")


def grouped_fp8_blockscale_gemm_nt(a, a_scale, b, b_scale, d) -> None:
    """d[g] = (a[g] * a_scale[g]) @ (b[g] * b_scale[g]).T for every group g, each with its own
    shape: a[g] [M_g, K_g] and b[g] [N_g, K_g] fp8, a_scale[g] [M_g, ceil(K_g / 128)] 1x128 and
    b_scale[g] [ceil(N_g / 128), ceil(K_g / 128)] 128x128 E8M0, d[g] [M_g, N_g] bf16 (sequences
    of 2-D views of any strides, one per group; every d[g] is written in place and must not
    overlap another).

    The shapes come from the views, so groups of different M_g, N_g and K_g are one call and
    nothing is read back from the device. Every request runs one torch GEMM per group, as the
    backup of the shared-width interfaces does. For groups of one N in one packed tensor,
    m_grouped_fp8_blockscale_gemm_nt_contiguous runs the OPUS kernels."""
    _m_grouped_views("grouped_fp8_blockscale_gemm_nt", a, a_scale, b, b_scale, d, False)


def grouped_fp8_blockscale_gemm_nn(a, a_scale, b, b_scale, d) -> None:
    """d[g] = (a[g] * a_scale[g]) @ (b[g] * b_scale[g]) for every group g: b[g] [K_g, N_g] and
    b_scale[g] [ceil(K_g / 128), ceil(N_g / 128)] (the weight of the NT GEMM and its scale, as
    stored). Otherwise as grouped_fp8_blockscale_gemm_nt."""
    _m_grouped_views("grouped_fp8_blockscale_gemm_nn", a, a_scale, b, b_scale, d, True)


def grouped_fp8_blockscale_gemm_tn(a, a_scale, b, b_scale, d, c=None) -> None:
    """d[g] = (c[g] +) (a[g] * a_scale[g]).T @ (b[g] * b_scale[g]) for every group g (weight
    gradient), each with its own shape: a[g] [R_g, M_g] and b[g] [R_g, N_g] fp8, a_scale[g]
    [ceil(R_g / 128), M_g] and b_scale[g] [ceil(R_g / 128), N_g] E8M0 128x1 along the rows,
    d[g] [M_g, N_g] fp32 or bf16 (sequences of 2-D views of any strides, one per group; every
    d[g] is written in place and must not overlap another). c: None, or one fp32 [M_g, N_g] view
    per group (fp32 d[g]), which may be d[g] itself (in-place +=). A group without rows gives
    d[g] = c[g], or 0.

    Every request runs one torch GEMM per group, as the backup of the shared-shape interface
    does. For groups of one (M, N) in packed tensors,
    k_grouped_fp8_blockscale_gemm_tn_contiguous runs the OPUS kernels."""
    name = "grouped_fp8_blockscale_gemm_tn"
    a, a_scale, b, b_scale, d = _views(name, a, a_scale, b, b_scale, d)
    groups = len(a)
    if c is not None:
        (c,) = _views(name, c)
        if len(c) != groups:
            raise ValueError(
                f"{name}: c must list one view per group, got {len(c)} for {groups} groups"
            )
    if not groups:
        return
    for g, (x, sx, w, sw, y) in enumerate(zip(a, a_scale, b, b_scale, d)):
        (r, m), n = x.shape, w.shape[1]
        rb = -(-r // _SCALE_BLOCK)
        if (
            w.shape[0] != r
            or y.shape != (m, n)
            or sx.shape != (rb, m)
            or sw.shape != (rb, n)
        ):
            raise ValueError(
                f"{name}: group {g} needs a [R_g, M_g], a_scale [ceil(R_g / 128), M_g], b "
                f"[R_g, N_g], b_scale [ceil(R_g / 128), N_g], d [M_g, N_g]; got a "
                f"{tuple(x.shape)}, a_scale {tuple(sx.shape)}, b {tuple(w.shape)}, b_scale "
                f"{tuple(sw.shape)}, d {tuple(y.shape)}"
            )
        _check_dtypes(name, x, sx, w, sw, y, (torch.float32, torch.bfloat16))
        _check_output(name, y, x, sx, w, sw, d[0])
        if c is not None and not (
            y.dtype == c[g].dtype == torch.float32
            and c[g].shape == y.shape
            and c[g].device == y.device
        ):
            raise ValueError(
                f"{name}: group {g}: c needs fp32 d and must be fp32 of its shape on its "
                f"device, got d {y.dtype} {tuple(y.shape)}, c {c[g].dtype} {tuple(c[g].shape)}"
            )
    for g, (x, sx, w, sw, y) in enumerate(zip(a, a_scale, b, b_scale, d)):
        _write_matrix(y, x, sx, w, sw, None if c is None else c[g])
    # shape: groups of different (M, N), which no kernel takes; layout: one (M, N) given as
    # views (packed in two tensors it is a request of the shared-shape interface)
    _dispatched(PATH_PER_GROUP, "shape" if len({y.shape for y in d}) > 1 else "layout")
