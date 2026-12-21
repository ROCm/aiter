# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""OPUS gfx950 MXFP4 x MXFP4 GEMM (family ``a4w4``): ``layout="plain"`` and
``layout="bpreshuffle"`` kids, in one (CU, local kid) namespace.

``layout`` declares the operand *content* (as in every OPUS family):
``"plain"`` = row-major operands and scales, the layout of Triton
``gemm_afp4wfp4``; ``"bpreshuffle"`` = the inputs of aiter
``gemm_a4w4(..., bpreshuffle=True)``. NT / NN / TT / TN are not a ``layout``
value; like ``a8w8_mxfp8`` they would come from the XQ / WQ strides (only NT
exists today).

The two layouts share the dtype, scale-presence and bias rules
(:func:`_check_a4w4_dtypes`, :func:`_check_a4w4_scales_and_bias`) and the
workspace / device preparation of a launch (:func:`_prepare_a4w4_launch`). The
layout constraints, the split-K planning (:func:`_a4w4_plan`,
:func:`_a4w4_bpreshuffle_plan`) and the raw launch entry are per layout.

``layout="plain"`` (NT) operands:

* ``XQ``: [M, K/2] (or [batch, M, K/2]) fp4x2, row-major.
* ``WQ``: [N, K/2] (or [batch, N, K/2]) fp4x2, row-major (no
  ``shuffle_weight``).
  ``opus_gemm`` / ``opus_bmm`` reject any other XQ / WQ dtype; only
  :func:`gemm_afp4wfp4_opus` also takes uint8 (viewed as fp4x2).
* ``x_scale`` / ``w_scale``: 1x32 e8m0 (or uint8), row-major (no
  ``e8m0_shuffle``), [rows, K/32] per batch with rows >= M / N (no padding
  needed): 2D [rows, K/32] for ``opus_gemm`` and 3D [batch, rows, K/32] for
  ``opus_bmm`` (the rank of XQ, as in every OPUS family). Only
  :func:`gemm_afp4wfp4_opus` also takes the batches flattened, 2D
  [batch * rows, K/32].

Shapes the entry takes: M >= 1; N % 8 == 0 (C columns past N are dropped per
stored piece, 8 bf16 in the 2x2 pipeline, not per column); K % 256 == 0 (every
kid's K tile is 256, with no K tail); M, N, K below
2^31 - 255 (the kernels index with int32). Output bf16 [M, N] (or [batch, M, N]).
Python rejects any other shape before a kid is selected or launched
(:func:`_check_a4w4_shape`).

What one kid runs natively is narrower than that, per kid:

* M / N that end inside a tile: the kids with M / N boundary handling only
  (100-105, 110-115, 500-504). Kid 130 ("nob") has none and needs
  M % 256 == 0 and N % 256 == 0.
* Each kid addresses one tile of A / B / C through a 32-bit buffer range with
  int offsets, so a kid with a B_M x B_N tile needs max(B_M, B_N) * K / 2 < 2^31
  and 2 * B_M * N < 2^31 bytes (:func:`_tile_ranges_fit`; e.g. K <= 2^24 - 256
  and N <= 2^22 - 8 on a 256x256 tile).
* The small-tile kids have the launch grid and split-K limits listed below.

:func:`_a4w4_plan` enforces these: an explicit kid outside its limits raises
before the launch. The checks keep the 32-bit ranges and the launch grid from
overflowing; they do not widen what a kernel addresses. The heuristic leaves a
kid that does not fit out, which makes the shape run on another kid, not on the
one that was left out.

Local kids (``a4w4/gfx950``, plain; enabled on a 256-CU device only,
``A4W4_PLAIN_CUS``: the heuristic is calibrated there, and a device with another
CU count gets none of them): 100-105 persistent, 110-115 one
tile per block, 130 persistent without M/N boundary handling (the pre-compiled
2x2 pipeline, ``gen_co/gfx950/a4w4``), 500-504 the JIT-built 1x4 small-tile pipeline
(launch grid (tiles of N, tiles of M, batch * split_k): ceil(M / B_M) <= 65536 and
batch * split_k <= 65536; split-K through ``split_k`` and a Torch workspace; the
fp32 partials must stay below 4 GiB, the range the shared split-K reduce kernel
addresses, and batch * M <= 65535, one reduce block per output row). Launched
through ``opus_gemm`` / ``opus_bmm`` (``family="a4w4"``, ``layout="plain"``) or
:func:`gemm_afp4wfp4_opus`.

``layout="bpreshuffle"`` (NT) operands:

* ``XQ``: [M, K/2] (or [batch, M, K/2]) fp4x2, row-major.
* ``WQ``: [N, K/2] (or [batch, N, K/2]) fp4x2 in ``shuffle_weight(w, layout=(16, 16))``.
* ``x_scale`` / ``w_scale``: 1x32 e8m0 (or uint8) in the ``e8m0_shuffle`` layout,
  [rows, cols] per batch with rows >= M / N padded to 32 (a multiple of 32) and
  cols = K/32 padded to 8: 2D [rows, cols] for ``opus_gemm`` and 3D
  [batch, rows, cols] for ``opus_bmm`` (the rank of XQ, as in every OPUS family).
  Only the raw C++ entry also takes the batches flattened, 2D [batch * rows, cols].

Any M; N % 16 == 0; K % 256 == 0. Output bf16 [M, N] (or [batch, M, N]). A kid
needs the same tile ranges as a plain one (:func:`_tile_ranges_fit`), checked by
:func:`_a4w4_bpreshuffle_plan` and the C++ launchers; an explicit kid that does
not fit raises.

Local kids (``a4w4/gfx950/<CU>``, bpreshuffle; CU128 and CU256): 0-5 persistent,
10-15 one tile per block, 21-25 split-K (the pre-compiled 2x2 pipeline,
``gen_co/gfx950/a4w4_bpreshuffle``; at most 2^31 - 1 blocks, tiles * split_k),
410-416 the JIT-built 1x4 small-tile pipeline (launch grid (tiles of N, tiles of
M, batch * split_k): ceil(M / B_M) <= 65536 and batch * split_k <= 65536; its
scale ranges run to the end of the matrix: ceil(M / 32) * K < 2^31 and
ceil(N / 32) * K < 2^31, :func:`_bpreshuffle_small_scale_ranges_fit`; split-K
through ``split_k`` and a Torch workspace). Launched through
``opus_gemm`` / ``opus_bmm`` (``family="a4w4"``, ``layout="bpreshuffle"``);
``aiter.gemm_a4w4`` dispatches tuned-CSV rows whose kernelName is the OPUS
instance name.

:func:`gemm_afp4wfp4_opus` is one more backend for the row-major A4W4 GEMM, next
to Triton ``gemm_afp4wfp4``, not a replacement of it: it takes the same operands
(``x, w, x_scales, w_scales, dtype, y``), writes bf16 only, and has no ``config``
/ ``skip_reduce`` / ``backend`` argument (those select and drive the Triton /
Gluon kernel).
"""

import operator
from functools import lru_cache

import torch
from torch import Tensor

from csrc.opus_gemm.opus_gemm_common import (
    A4W4_BPRESHUFFLE_CO_MODE,
    A4W4_BPRESHUFFLE_TAGS,
    A4W4_TAGS,
    get_kernel_instance,
    get_registry,
)

from ...jit.core import compile_ops
from ...utility import dtypes
from ._arch import _device_arch_and_cu

A4W4_FAMILY = "a4w4"
# Small-tile split-K workspace (both layouts): [256 B handle][S][batch][padded_M][padded_N]
# fp32, M / N padded to whole tiles.
_SMALL_WS_HEADER_NUMEL = 64
# M / N / K limit: the launchers and kernels hold them (and M / N rounded up to a
# tile of at most 256) in int32. Also the largest K % 256 == 0 below 2^31.
_A4W4_DIM_MAX = 2**31 - 256
_INT32_MAX = 2**31 - 1
# splitk_reduce_kernel (splitk_reduce_gfx950.cuh) addresses the fp32 partials
# through one 32-bit buffer range.
_SPLITK_PARTIAL_BYTES_MAX = 2**32 - 1
# HIP launch grid limit in y and z (hipDeviceProp_t::maxGridSize), which the
# small-tile launches hold tiles of M and batch * split_k in.
_GRID_DIM_MAX = 65536
# ... and runs one grid.y block per output row (batch * M of them).
_SPLITK_REDUCE_ROWS_MAX = 65535


# ---- Low-level backend -------------------------------------------------------


def _gen_opus_gemm_a4w4_launch_fake_tensors(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    workspace: Tensor | None,
    kid: int,
    split_k: int,
) -> Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a4w4_launch",
    gen_fake=_gen_opus_gemm_a4w4_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a4w4_launch_raw(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    workspace: Tensor | None,
    kid: int,
    split_k: int,
) -> Tensor: ...


def _gen_opus_gemm_a4w4_bpreshuffle_launch_fake_tensors(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    workspace: Tensor | None,
    kid: int,
    split_k: int,
) -> Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a4w4_bpreshuffle_launch",
    gen_fake=_gen_opus_gemm_a4w4_bpreshuffle_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a4w4_bpreshuffle_launch_raw(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    workspace: Tensor | None,
    kid: int,
    split_k: int,
) -> Tensor: ...


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _tile_ranges_fit(B_M: int, B_N: int, N: int, K: int) -> bool:
    """Whether a kid with a B_M x B_N tile addresses its operands at this N, K.

    The kernels bind one tile of A (B_M rows of K / 2 bytes), B (B_N rows) and C
    (B_M rows of N bf16) to a buffer descriptor with a 32-bit byte range, and index
    it with int offsets that span the full tile even where M / N end inside it.
    """
    return max(B_M, B_N) * (K // 2) <= _INT32_MAX and 2 * B_M * N <= _INT32_MAX


def _tile_ranges_error(kid: int, B_M: int, B_N: int, N: int, K: int) -> str:
    return (
        f"OPUS a4w4 kid {kid}: one {B_M}x{B_N} tile of the operands is over the "
        f"2 GiB buffer range the kernel addresses (needs max(B_M, B_N) * K / 2 <= "
        f"{_INT32_MAX} and 2 * B_M * N <= {_INT32_MAX}, got N={N} K={K}); use a "
        "smaller-tile kid"
    )


def _bpreshuffle_small_scale_ranges_fit(M: int, N: int, K: int) -> bool:
    """Whether a bpreshuffle small-tile kid addresses its scales at this M, N, K.

    Unlike A / B / C, the kernel binds each scale from the tile's first 32-row
    block to the last block of the matrix: up to ceil(M / 32) (ceil(N / 32))
    e8m0_shuffle blocks of 32 * K / 32 bytes, a byte count it holds in an int.
    The .co kids bind the tile's own blocks only.
    """
    return _cdiv(M, 32) * K <= _INT32_MAX and _cdiv(N, 32) * K <= _INT32_MAX


def _a4w4_plain_kids(gfx: str, cu_num: int) -> dict:
    """The layout="plain" kids (kid -> registry record) enabled on a ``gfx`` device
    with ``cu_num`` CUs. The a4w4 namespace also holds the layout="bpreshuffle"
    kids, which :func:`aiter.ops.opus.policy.a4w4_heuristic_kid` must not pick."""
    registry = get_registry(A4W4_FAMILY, gfx, cu_num, enabled_only=True)
    return {kid: inst for kid, inst in registry.items() if inst.kernel_tag in A4W4_TAGS}


def _small_grid_fits(B_M: int, M: int, batch: int, S: int) -> bool:
    """Whether the small-tile launch grid (tiles of N, tiles of M, batch * S) of a
    kid with B_M rows per tile stays within the grid limit in y and z."""
    return _cdiv(M, B_M) <= _GRID_DIM_MAX and batch * S <= _GRID_DIM_MAX


def _splitk_padded(B_M: int, B_N: int, M: int, N: int) -> int:
    """Elements of one [padded_M][padded_N] split-K partial (M, N up to whole tiles)."""
    return _cdiv(M, B_M) * B_M * _cdiv(N, B_N) * B_N


def _splitk_partials_fit(
    B_M: int, B_N: int, M: int, N: int, batch: int, S: int
) -> bool:
    """Whether the fp32 partials [S][batch][padded_M][padded_N] of a small-tile kid
    stay in the 32-bit range the shared split-K reduce kernel addresses."""
    return 4 * S * batch * _splitk_padded(B_M, B_N, M, N) <= _SPLITK_PARTIAL_BYTES_MAX


def _check_a4w4_shape(M: int, N: int, K: int, batch: int, n_align: int = 8) -> None:
    """Reject a shape no a4w4 kid of the layout runs (the C++ entry repeats these
    checks); ``n_align`` is 8 for plain and 16 for bpreshuffle."""
    if M < 1 or batch < 1:
        raise ValueError(
            f"OPUS a4w4 needs M >= 1 and batch >= 1, got M={M} batch={batch}"
        )
    if N < n_align or N % n_align:
        raise ValueError(
            f"OPUS a4w4 needs N to be a positive multiple of {n_align}, got N={N}"
        )
    if K < 256 or K % 256:
        raise ValueError(
            f"OPUS a4w4 needs K to be a positive multiple of 256, got K={K}"
        )
    if max(M, N, K) > _A4W4_DIM_MAX or batch > _INT32_MAX:
        raise ValueError(
            f"OPUS a4w4 needs M, N, K <= {_A4W4_DIM_MAX} and batch <= {_INT32_MAX} "
            f"(int32 kernel arguments), got M={M} N={N} K={K} batch={batch}"
        )


@lru_cache(maxsize=4096)
def _a4w4_plan(
    arch: str, cu_num: int, kid: int, M: int, N: int, K: int, batch: int, split_k: int
) -> tuple[int, int]:
    """Return (ABI split_k, fp32 workspace elements; 0 = none) for one launch."""
    _check_a4w4_shape(M, N, K, batch)
    inst = get_kernel_instance(arch, A4W4_FAMILY, kid, torch.bfloat16, cu_num=cu_num)
    if inst is None:
        raise ValueError(
            f"no registered OPUS kernel for (arch={arch!r}, "
            f"family={A4W4_FAMILY!r}, kid={kid}, cu_num={cu_num})"
        )
    if inst.kernel_tag not in A4W4_TAGS:
        # The two layouts share the kid namespace; each raw entry runs its own kids.
        raise ValueError(f"OPUS a4w4 kid {kid} is not a layout='plain' kid")
    if split_k < 0:
        raise ValueError(f"OPUS a4w4 split_k must be >= 0, got {split_k}")
    if not _tile_ranges_fit(inst.B_M, inst.B_N, N, K):
        raise ValueError(_tile_ranges_error(kid, inst.B_M, inst.B_N, N, K))
    if inst.kernel_tag == "a4w4_mxfp4_nt_small":
        S = max(1, split_k)
        if K // inst.B_K < S:
            raise ValueError(
                f"OPUS a4w4 kid {kid}: K / {inst.B_K} must be >= split_k={S}"
            )
        if not _small_grid_fits(inst.B_M, M, batch, S):
            raise ValueError(
                f"OPUS a4w4 kid {kid}: the launch grid needs ceil(M / {inst.B_M}) "
                f"<= {_GRID_DIM_MAX} and batch * split_k <= {_GRID_DIM_MAX}, got "
                f"M={M} batch={batch} split_k={S}; use a larger-tile kid"
            )
        if S == 1:
            return 1, 0
        if batch * M > _SPLITK_REDUCE_ROWS_MAX:
            raise ValueError(
                f"OPUS a4w4 kid {kid}: split_k={S} needs batch * M <= "
                f"{_SPLITK_REDUCE_ROWS_MAX} (one split-K reduce block per output "
                f"row), got M={M} batch={batch}; do not split K"
            )
        padded = _splitk_padded(inst.B_M, inst.B_N, M, N)
        if not _splitk_partials_fit(inst.B_M, inst.B_N, M, N, batch, S):
            raise ValueError(
                f"OPUS a4w4 kid {kid}: split_k={S} needs {4 * S * batch * padded} "
                f"bytes of fp32 partials, over the {_SPLITK_PARTIAL_BYTES_MAX} the "
                "split-K reduce kernel addresses; lower split_k or do not split K"
            )
        return S, _SMALL_WS_HEADER_NUMEL + S * batch * padded
    if inst.co_variant == "nob" and (M % inst.B_M or N % inst.B_N):
        raise ValueError(
            f"OPUS a4w4 kid {kid} needs M % {inst.B_M} == 0 and " f"N % {inst.B_N} == 0"
        )
    if split_k > 1:
        raise ValueError(f"OPUS a4w4 kid {kid} does not split K (split_k={split_k})")
    if _cdiv(M, inst.B_M) * _cdiv(N, inst.B_N) * batch > _INT32_MAX:
        raise ValueError(
            f"OPUS a4w4 kid {kid}: M={M} N={N} batch={batch} is more than "
            f"{_INT32_MAX} tiles"
        )
    return 1, 0


@lru_cache(maxsize=4096)
def _a4w4_bpreshuffle_plan(
    arch: str, cu_num: int, kid: int, M: int, N: int, K: int, batch: int, split_k: int
) -> tuple[int, int]:
    """Return (ABI split_k, fp32 workspace elements; 0 = none) for one launch.

    Split-K .co kids with split_k = 0 pick S: the largest of {8, 4, 2} with
    tiles * S <= CUs and K a multiple of S * 256 (whole K tiles per segment).
    """
    _check_a4w4_shape(M, N, K, batch, 16)
    inst = get_kernel_instance(arch, A4W4_FAMILY, kid, torch.bfloat16, cu_num=cu_num)
    if inst is None:
        raise ValueError(
            f"no registered OPUS kernel for (arch={arch!r}, "
            f"family={A4W4_FAMILY!r}, kid={kid}, cu_num={cu_num})"
        )
    if inst.kernel_tag not in A4W4_BPRESHUFFLE_TAGS:
        # The two layouts share the kid namespace; each raw entry runs its own kids.
        raise ValueError(f"OPUS a4w4 kid {kid} is not a layout='bpreshuffle' kid")
    if split_k < 0:
        raise ValueError(f"OPUS a4w4 split_k must be >= 0, got {split_k}")
    if not _tile_ranges_fit(inst.B_M, inst.B_N, N, K):
        raise ValueError(_tile_ranges_error(kid, inst.B_M, inst.B_N, N, K))
    tiles = _cdiv(M, inst.B_M) * _cdiv(N, inst.B_N) * batch
    # fp32 partials of one K segment.
    padded = batch * _cdiv(M, inst.B_M) * inst.B_M * _cdiv(N, inst.B_N) * inst.B_N

    def partials(S: int) -> int:
        if batch * M > _SPLITK_REDUCE_ROWS_MAX:
            raise ValueError(
                f"OPUS a4w4 kid {kid}: split-K reduce requires batch * M <= "
                f"{_SPLITK_REDUCE_ROWS_MAX} (M={M} batch={batch} split_k={S})"
            )
        if 4 * S * padded > _SPLITK_PARTIAL_BYTES_MAX:
            raise ValueError(
                f"OPUS a4w4 kid {kid}: split-K workspace of {S * padded} fp32 "
                f"elements exceeds the reduce kernel's 4 GiB range (split_k={S})"
            )
        return S * padded

    if inst.kernel_tag == "a4w4_mxfp4_nt_bpreshuffle_small":
        S = max(1, split_k)
        if K // inst.B_K < S:
            raise ValueError(
                f"OPUS a4w4 kid {kid}: K / {inst.B_K} must be >= split_k={S}"
            )
        if not _small_grid_fits(inst.B_M, M, batch, S):
            raise ValueError(
                f"OPUS a4w4 kid {kid}: the launch grid needs ceil(M / {inst.B_M}) "
                f"<= {_GRID_DIM_MAX} and batch * split_k <= {_GRID_DIM_MAX}, got "
                f"M={M} batch={batch} split_k={S}; use a larger-tile kid"
            )
        if not _bpreshuffle_small_scale_ranges_fit(M, N, K):
            raise ValueError(
                f"OPUS a4w4 kid {kid}: the scales of one tile run to the end of "
                f"the matrix, over the 2 GiB buffer range the kernel addresses "
                f"(needs ceil(M / 32) * K <= {_INT32_MAX} and ceil(N / 32) * K <= "
                f"{_INT32_MAX}, got M={M} N={N} K={K}); use a .co kid"
            )
        if S == 1:
            return 1, 0
        return S, _SMALL_WS_HEADER_NUMEL + partials(S)

    def check_blocks(S: int) -> None:
        # The .co kids launch on grid.x: one block per tile and K segment.
        if tiles * S > _INT32_MAX:
            raise ValueError(
                f"OPUS a4w4 kid {kid}: M={M} N={N} batch={batch} split_k={S} is "
                f"more than {_INT32_MAX} blocks"
            )

    if A4W4_BPRESHUFFLE_CO_MODE[inst.co_variant] != 2:
        if split_k > 1:
            raise ValueError(
                f"OPUS a4w4 kid {kid} does not split K (split_k={split_k})"
            )
        check_blocks(1)
        return 1, 0
    S = split_k
    if S == 0:
        S = next(
            (
                s
                for s in (8, 4, 2)
                if tiles * s <= cu_num
                and K % (s * inst.B_K) == 0
                and 4 * s * padded <= _SPLITK_PARTIAL_BYTES_MAX
                and batch * M <= _SPLITK_REDUCE_ROWS_MAX
            ),
            1,
        )
    if K % (S * inst.B_K):
        raise ValueError(
            f"OPUS a4w4 kid {kid}: K={K} is not a multiple of "
            f"split_k * {inst.B_K} (split_k={S})"
        )
    check_blocks(S)
    if S == 1:
        return 1, 0
    return S, partials(S)


# ---- Execution adapters (opus_gemm / opus_bmm, gemm_afp4wfp4_opus) -----------


def _prepare_a4w4_launch(
    kid: int,
    ws_numel: int,
    workspace: Tensor | None,
    device: torch.device,
) -> tuple[Tensor | None, torch.cuda.device]:
    """Launch preparation shared by every a4w4 layout, after its own planning.

    Returns the fp32 split-K workspace to pass to the raw entry (``None`` when
    the plan needs none, a fresh one when the caller gave none) and the context
    that selects ``device`` for the launch.
    """
    if ws_numel == 0:
        workspace = None
    elif workspace is None:
        workspace = torch.empty(ws_numel, dtype=torch.float32, device=device)
    elif (
        workspace.dtype != torch.float32
        or not workspace.is_contiguous()
        or workspace.numel() < ws_numel
    ):
        raise ValueError(
            f"OPUS a4w4 kid {kid} needs a contiguous fp32 workspace of "
            f">= {ws_numel} elements, got {workspace.dtype} {tuple(workspace.shape)}"
        )
    return workspace, torch.cuda.device(device)


def _launch_a4w4_bmm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    *,
    kid: int,
    split_k: int = 0,
    workspace: Tensor | None = None,
    route_arch: str | None = None,
) -> Tensor:
    """Launch batch-first ``[B,M,K/2] x [B,N,K/2] -> bf16 [B,M,N]``.

    The checked C++ entry owns the tensor contract (dtypes, shapes, scale rows,
    contiguity); Python only plans split-K and sizes the fp32 workspace.
    """
    batch, M, K2 = map(int, XQ.shape)
    device_arch, cu_num = _device_arch_and_cu(XQ.device)
    abi_split_k, ws_numel = _a4w4_plan(
        route_arch or device_arch,
        cu_num,
        int(kid),
        M,
        int(WQ.shape[1]),
        2 * K2,
        batch,
        int(split_k),
    )
    workspace, on_device = _prepare_a4w4_launch(kid, ws_numel, workspace, XQ.device)
    with on_device:
        _opus_gemm_a4w4_launch_raw(
            XQ, WQ, Y, x_scale, w_scale, workspace, int(kid), abi_split_k
        )
    return Y


def _launch_a4w4_gemm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    **kwargs,
) -> Tensor:
    """Launch logical 2D ``[M,K/2] x [N,K/2] -> bf16 [M,N]``."""
    _launch_a4w4_bmm(
        XQ.unsqueeze(0), WQ.unsqueeze(0), Y.unsqueeze(0), x_scale, w_scale, **kwargs
    )
    return Y


def _launch_a4w4_bpreshuffle_bmm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    *,
    kid: int,
    split_k: int = 0,
    workspace: Tensor | None = None,
    route_arch: str | None = None,
    route_cu_num: int | None = None,
) -> Tensor:
    """Launch batch-first ``[B,M,K/2] x [B,N,K/2] -> bf16 [B,M,N]``, ``layout="bpreshuffle"``.

    The checked C++ entry owns the tensor contract (dtypes, shapes, scale rows,
    contiguity); Python only plans split-K and sizes the fp32 workspace.
    """
    batch, M, K2 = map(int, XQ.shape)
    # The dispatcher passes the (arch, CU count) it resolved the kid with.
    if route_arch is not None and route_cu_num is not None:
        arch, cu_num = route_arch, route_cu_num
    else:
        arch, cu_num = _device_arch_and_cu(XQ.device)
    abi_split_k, ws_numel = _a4w4_bpreshuffle_plan(
        arch,
        cu_num,
        int(kid),
        M,
        int(WQ.shape[1]),
        2 * K2,
        batch,
        int(split_k),
    )
    workspace, on_device = _prepare_a4w4_launch(kid, ws_numel, workspace, XQ.device)
    with on_device:
        _opus_gemm_a4w4_bpreshuffle_launch_raw(
            XQ, WQ, Y, x_scale, w_scale, workspace, int(kid), abi_split_k
        )
    return Y


def _launch_a4w4_bpreshuffle_gemm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    **kwargs,
) -> Tensor:
    """Launch logical 2D ``[M,K/2] x [N,K/2] -> bf16 [M,N]``."""
    _launch_a4w4_bpreshuffle_bmm(
        XQ.unsqueeze(0), WQ.unsqueeze(0), Y.unsqueeze(0), x_scale, w_scale, **kwargs
    )
    return Y


def _check_a4w4_dtypes(
    kid: int,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> None:
    """The operand / output dtype rule every a4w4 layout shares."""
    if input_dtype != dtypes.fp4x2 or weight_dtype != dtypes.fp4x2:
        raise ValueError(
            f"OPUS a4w4 kid {kid} requires fp4x2 XQ/WQ; got "
            f"{input_dtype}/{weight_dtype}"
        )
    if output_dtype != torch.bfloat16:
        raise ValueError(f"OPUS a4w4 kid {kid} requires bf16 Y; got {output_dtype}")


def _check_a4w4_scales_and_bias(
    has_x_scale: bool, has_w_scale: bool, has_bias: bool
) -> None:
    """The scale-presence and bias rule every a4w4 layout shares."""
    if not (has_x_scale and has_w_scale):
        raise ValueError("OPUS a4w4 requires x_scale and w_scale")
    if has_bias:
        raise ValueError("OPUS family a4w4 does not support bias")


def _validate_a4w4_public_contract(
    *,
    kid: int,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    output_dtype: torch.dtype,
    layout: str,
    has_x_scale: bool,
    has_w_scale: bool,
    has_bias: bool,
) -> None:
    """Immutable per-kid contract checked (and cached) by ``dispatch._resolve_contract``."""
    _check_a4w4_dtypes(kid, input_dtype, weight_dtype, output_dtype)
    if layout != "plain":
        raise ValueError(
            f"OPUS kid {kid} is an a4w4 row-major kid and requires "
            f"layout='plain'; got {layout!r}"
        )
    _check_a4w4_scales_and_bias(has_x_scale, has_w_scale, has_bias)


def _validate_a4w4_bpreshuffle_public_contract(
    *,
    kid: int,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    output_dtype: torch.dtype,
    layout: str,
    has_x_scale: bool,
    has_w_scale: bool,
    has_bias: bool,
) -> None:
    """Immutable per-kid contract checked (and cached) by ``dispatch._resolve_contract``."""
    _check_a4w4_dtypes(kid, input_dtype, weight_dtype, output_dtype)
    if layout != "bpreshuffle":
        raise ValueError(
            f"OPUS kid {kid} is an a4w4 bpreshuffle kid and requires "
            f"layout='bpreshuffle'; got {layout!r}"
        )
    _check_a4w4_scales_and_bias(has_x_scale, has_w_scale, has_bias)


def _as_int(name: str, value) -> int:
    """``value`` as an int; a float (which int() would truncate) is an error."""
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(
            f"OPUS a4w4 {name} must be an integer, got {value!r}"
        ) from None


def gemm_afp4wfp4_opus(
    x: Tensor,
    w: Tensor,
    x_scales: Tensor,
    w_scales: Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: Tensor | None = None,
    kernelId: int | None = None,
    splitK: int | None = None,
) -> Tensor:
    """OPUS backend of the row-major A4W4 GEMM: ``y = x @ w^T`` (gfx950 CU256).

    One more backend next to Triton ``gemm_afp4wfp4``, not a replacement of it. It
    takes the same operands: row-major ``x`` [M, K/2] / ``w`` [N, K/2] (fp4x2 or
    uint8) and row-major 1x32 e8m0 ``x_scales`` / ``w_scales``; 3D (batched)
    ``x`` / ``w`` / ``y`` are accepted too. What it does not take from the Triton
    entry: ``dtype`` must be bf16 (or None), and there is no ``config``,
    ``skip_reduce`` or ``backend`` -- the kernel is chosen by ``kernelId`` /
    ``splitK`` instead.

    ``kernelId=None`` picks :func:`aiter.ops.opus.policy.a4w4_heuristic_kid`
    (among the kids that split K when ``splitK`` > 1). ``splitK`` (small-tile
    kids 500-504 only): None / 0 / 1 = no split, S >= 2 splits K S ways. Both
    must be integers. Returns ``y``, allocated when omitted.
    """
    if dtype not in (None, torch.bfloat16):
        raise ValueError(f"OPUS a4w4 GEMM supports bf16 output, got {dtype}")
    for name, t in (("x", x), ("w", w)):
        # .view(fp4x2) of a wider dtype would silently multiply K.
        if t.dtype not in (dtypes.fp4x2, torch.uint8):
            raise ValueError(
                f"OPUS a4w4 GEMM needs fp4x2 or uint8 {name}, got {t.dtype}"
            )
        if t.dim() not in (2, 3):
            raise ValueError(
                f"OPUS a4w4 GEMM needs 2D or 3D {name}, got {tuple(t.shape)}"
            )
    kid = None if kernelId is None else _as_int("kernelId", kernelId)
    split_k = 0 if splitK is None else _as_int("splitK", splitK)
    if split_k < 0:
        raise ValueError(f"OPUS a4w4 splitK must be >= 0, got {split_k}")
    x3 = (x if x.dim() == 3 else x.unsqueeze(0)).view(dtypes.fp4x2)
    w3 = (w if w.dim() == 3 else w.unsqueeze(0)).view(dtypes.fp4x2)
    batch, M, K2 = map(int, x3.shape)
    N = int(w3.shape[1])
    _check_a4w4_shape(M, N, 2 * K2, batch)
    if y is None:
        shape = (M, N) if x.dim() == 2 else (batch, M, N)
        y = torch.empty(shape, device=x.device, dtype=torch.bfloat16)
    if kid is None:
        from .policy import a4w4_heuristic_kid

        gfx, cu_num = _device_arch_and_cu(x.device)
        kid = a4w4_heuristic_kid(
            M, N, 2 * K2, batch, gfx=gfx, cu_num=cu_num, split_k=split_k
        )
    _launch_a4w4_bmm(
        x3,
        w3,
        y if y.dim() == 3 else y.unsqueeze(0),
        x_scales,
        w_scales,
        kid=kid,
        split_k=split_k,
    )
    return y


__all__ = ["gemm_afp4wfp4_opus"]
