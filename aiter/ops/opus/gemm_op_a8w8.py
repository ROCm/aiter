# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Private OPUS A8W8 exact-kid launch APIs."""

# Keep annotations eager in this binding module.  ``torch_compile_guard`` uses
# the first parameter's concrete ``torch.Tensor`` identity to decide whether a
# custom op already has a Tensor dispatch key.  Postponed string annotations
# make it add a dummy CUDA Tensor to every raw launch, which is observable host
# overhead on short BMM kernels.

import re
from functools import lru_cache

import torch
from torch import Tensor

from csrc.opus_gemm.opus_gemm_common import (
    a8w8_mxscale_bpreshuffle_supports_shape,
    bpreshuffle_workspace_bytes,
    get_registry,
    mxfp8_direction,
)

from ...jit.core import compile_ops
from ._arch import _device_arch_and_cu
from .launch_plan import (
    _A8W8_BLOCKSCALE_FAMILY,
    _A8W8_BPRESHUFFLE_FAMILY,
    _A8W8_FAMILY,
    _A8W8_MXFP8_FAMILY,
    _A8W8_MXSCALE_BMM_FAMILY,
    _FP8_DTYPES,
    _get_cached_a8w8_mxscale_bmm_plan,
    _require_registered_kid,
)

_E8M0_DTYPES = frozenset(
    dtype
    for dtype in (
        torch.uint8,
        getattr(torch, "float8_e8m0fnu", None),
    )
    if dtype is not None
)


# ---- Low-level A8W8 backend ----------------------------------------------


def _gen_opus_gemm_a8w8_launch_fake_tensors(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    kid: int,
) -> Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a8w8_launch",
    gen_fake=_gen_opus_gemm_a8w8_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a8w8_launch_raw(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    kid: int,
) -> Tensor: ...


def _gen_opus_gemm_a8w8_blockscale_launch_fake_tensors(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    kid: int,
) -> Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a8w8_blockscale_launch",
    gen_fake=_gen_opus_gemm_a8w8_blockscale_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a8w8_blockscale_launch_raw(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    kid: int,
) -> Tensor: ...


def _gen_opus_gemm_a8w8_blockscale_bpreshuffle_launch_fake_tensors(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor,
    kid: int,
    workspace: Tensor | None = None,
) -> Tensor:
    return Y


def _gen_opus_gemm_a8w8_blockscale_mxfp8_launch_fake_tensors(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor,
    kid: int,
) -> Tensor:
    return Y


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a8w8_blockscale_mxfp8_launch",
    gen_fake=_gen_opus_gemm_a8w8_blockscale_mxfp8_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a8w8_blockscale_mxfp8_launch_raw(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor,
    kid: int,
) -> Tensor: ...


@compile_ops(
    "module_deepgemm_opus",
    fc_name="opus_gemm_a8w8_blockscale_bpreshuffle_launch",
    gen_fake=_gen_opus_gemm_a8w8_blockscale_bpreshuffle_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a8w8_blockscale_bpreshuffle_launch_raw(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor,
    kid: int,
    workspace: Tensor | None = None,
) -> Tensor: ...


def opus_gemm_a8w8_blockscale_bpreshuffle_tune(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor | None = None,
    kernelId: int = 0,
) -> Tensor:
    """Compatibility entry for the existing A8W8 blockscale tuner."""
    if Y is None:
        Y = torch.empty(
            (XQ.shape[-2], WQ.shape[-2]),
            device=XQ.device,
            dtype=torch.bfloat16,
        )

    return _launch_a8w8_blockscale_bpreshuffle_gemm(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Y,
        kid=int(kernelId),
    )


def _gen_opus_gemm_a8w8_mxscale_bmm_launch_fake_tensors(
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
    fc_name="opus_gemm_a8w8_mxscale_bmm_launch",
    gen_fake=_gen_opus_gemm_a8w8_mxscale_bmm_launch_fake_tensors,
    develop=True,
)
def _opus_gemm_a8w8_mxscale_bmm_launch_raw(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    workspace: Tensor | None,
    kid: int,
    split_k: int,
) -> Tensor: ...


def _launch_a8w8_backend(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor | None,
    w_scale: Tensor | None,
    workspace: Tensor | None,
    family: str,
    kid: int,
    split_k: int,
) -> None:
    if family == _A8W8_FAMILY:
        if x_scale is not None or w_scale is not None:
            raise RuntimeError("A8W8 no-scale backend received scale tensors")
        if workspace is not None or split_k != 0:
            raise RuntimeError("A8W8 no-scale backend received split-K state")
        _opus_gemm_a8w8_launch_raw(XQ, WQ, Y, kid)
        return

    if x_scale is None or w_scale is None:
        raise RuntimeError(f"A8W8 backend family {family!r} requires both scales")

    if family == _A8W8_BLOCKSCALE_FAMILY:
        if workspace is not None or split_k != 0:
            raise RuntimeError("A8W8 blockscale backend received split-K state")
        _opus_gemm_a8w8_blockscale_launch_raw(
            XQ,
            WQ,
            Y,
            x_scale,
            w_scale,
            kid,
        )
        return

    if family == _A8W8_BPRESHUFFLE_FAMILY:
        if split_k != 0:
            raise RuntimeError(
                "A8W8 blockscale-bpreshuffle backend received split-K state"
            )
        _opus_gemm_a8w8_blockscale_bpreshuffle_launch_raw(
            XQ,
            WQ,
            x_scale,
            w_scale,
            Y,
            kid,
            *((workspace,) if workspace is not None else ()),
        )
        return

    if family == _A8W8_MXFP8_FAMILY:
        if workspace is not None or split_k != 0:
            raise RuntimeError("A8W8 blockscale-mxfp8 backend received split-K state")
        _opus_gemm_a8w8_blockscale_mxfp8_launch_raw(XQ, WQ, x_scale, w_scale, Y, kid)
        return

    if family == _A8W8_MXSCALE_BMM_FAMILY:
        _opus_gemm_a8w8_mxscale_bmm_launch_raw(
            XQ,
            WQ,
            Y,
            x_scale,
            w_scale,
            workspace,
            kid,
            split_k,
        )
        return

    raise RuntimeError(f"unsupported A8W8 backend family {family!r}")


# ---- A8W8 execution and logical adapters ---------------------------------


def _launch_a8w8_gemm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    *,
    kid: int,
    route_arch: str | None = None,
    instance: object | None = None,
) -> Tensor:
    """Launch logical 2D no-scale FP8 ``[M,K] x [N,K] -> FP32 [M,N]``."""
    resolved_kid = kid
    if instance is None:
        if XQ.dim() != 2 or WQ.dim() != 2 or Y.dim() != 2:
            raise ValueError(
                "opus_gemm A8W8 expects logical 2D XQ/WQ/Y; " "this family is GEMM-only"
            )
        device_arch, cu_num = _device_arch_and_cu(XQ.device)
        arch = route_arch or device_arch
        resolved_kid = _require_registered_kid(
            arch=arch,
            family=_A8W8_FAMILY,
            kid=kid,
            output_dtype=Y.dtype,
            cu_num=cu_num,
        )
    _launch_a8w8_backend(
        XQ.unsqueeze(0),
        WQ.unsqueeze(0),
        Y.unsqueeze(0),
        None,
        None,
        None,
        _A8W8_FAMILY,
        resolved_kid,
        0,
    )
    return Y


def _launch_a8w8_blockscale_gemm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    *,
    kid: int,
    route_arch: str | None = None,
    instance: object | None = None,
) -> Tensor:
    """Launch logical 2D blockscale A8W8 GEMM with 2D scales."""
    resolved_kid = kid
    if instance is None:
        if any(tensor.dim() != 2 for tensor in (XQ, WQ, Y, x_scale, w_scale)):
            raise ValueError(
                "opus_gemm A8W8 blockscale expects logical 2D "
                "XQ/WQ/Y/x_scale/w_scale; this family is GEMM-only"
            )
        device_arch, cu_num = _device_arch_and_cu(XQ.device)
        arch = route_arch or device_arch
        resolved_kid = _require_registered_kid(
            arch=arch,
            family=_A8W8_BLOCKSCALE_FAMILY,
            kid=kid,
            output_dtype=Y.dtype,
            cu_num=cu_num,
        )
    _launch_a8w8_backend(
        XQ.unsqueeze(0),
        WQ.unsqueeze(0),
        Y.unsqueeze(0),
        x_scale,
        w_scale,
        None,
        _A8W8_BLOCKSCALE_FAMILY,
        resolved_kid,
        0,
    )
    return Y


def _launch_a8w8_blockscale_bpreshuffle_gemm(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor,
    *,
    kid: int,
    route_arch: str | None = None,
    instance: object | None = None,
    workspace: Tensor | None = None,
) -> Tensor:
    """Launch logical 2D bpreshuffled blockscale A8W8 GEMM.

    ``WQ`` pre-shuffle is a content/layout semantic. It
    cannot be proven from Tensor shape or strides. Build it with
    ``shuffle_weight(WQ, layout=(16, 16))``. The generated launcher checks
    output dtype, scale layout, batch and tile alignment.
    """
    resolved_kid = kid
    if instance is None:
        if any(tensor.dim() != 2 for tensor in (XQ, WQ, Y, x_scale, w_scale)):
            raise ValueError(
                "opus_gemm A8W8 blockscale bpreshuffle expects logical 2D "
                "XQ/WQ/Y/x_scale/w_scale; this family is GEMM-only"
            )
        device_arch, cu_num = _device_arch_and_cu(XQ.device)
        arch = route_arch or device_arch
        resolved_kid = _require_registered_kid(
            arch=arch,
            family=_A8W8_BPRESHUFFLE_FAMILY,
            kid=kid,
            output_dtype=Y.dtype,
            cu_num=cu_num,
        )
        instance = get_registry(_A8W8_BPRESHUFFLE_FAMILY, arch, cu_num)[resolved_kid]
    launch_workspace = workspace
    if instance.splitk_workspace_dtype is not None:
        if launch_workspace is None:
            M, K = map(int, XQ.shape)
            N = int(WQ.shape[0])
            if not a8w8_mxscale_bpreshuffle_supports_shape(instance, M, N, K):
                raise ValueError(
                    f"OPUS bpreshuffle kid {resolved_kid}: "
                    "shape exceeds this pipeline configuration"
                )
            required_bytes = bpreshuffle_workspace_bytes(instance, M, N, K)
            launch_workspace = torch.empty(
                (required_bytes // 4,), dtype=torch.float32, device=XQ.device
            )
    elif launch_workspace is not None:
        raise ValueError(f"OPUS bpreshuffle kid {resolved_kid} does not use workspace")
    _launch_a8w8_backend(
        XQ.unsqueeze(0),
        WQ.unsqueeze(0),
        Y.unsqueeze(0),
        x_scale,
        w_scale,
        launch_workspace,
        _A8W8_BPRESHUFFLE_FAMILY,
        resolved_kid,
        0,
    )
    if workspace is not None:
        workspace.record_stream(torch.cuda.current_stream(XQ.device))
    return Y


def _launch_a8w8_blockscale_mxfp8_gemm(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor,
    *,
    kid: int,
    route_arch: str | None = None,
    instance: object | None = None,
) -> Tensor:
    """Launch logical 2D MXFP8 blockscale GEMM with plain A / B.

    ``XQ`` [M, K] / ``WQ`` [N, K] are logical views of any M, N, K; the kid's layout
    (NT / NN / TT / TN) must match their strides, which the generated launcher checks.
    """
    resolved_kid = kid
    if instance is None and any(
        tensor.dim() != 2 for tensor in (XQ, WQ, Y, x_scale, w_scale)
    ):
        raise ValueError(
            "opus_gemm A8W8 blockscale mxfp8 expects logical 2D "
            "XQ/WQ/Y/x_scale/w_scale; this family is GEMM-only"
        )
    # An empty product: nothing to launch (the kernels take M, N, K >= 1).
    if (
        XQ.dim() == 2
        and WQ.dim() == 2
        and tuple(Y.shape) == (XQ.shape[0], WQ.shape[0])
        and XQ.shape[1] == WQ.shape[1]
        and min(*XQ.shape, WQ.shape[0]) == 0
    ):
        return Y.zero_() if Y.numel() else Y
    if instance is None:
        device_arch, cu_num = _device_arch_and_cu(XQ.device)
        resolved_kid = _require_registered_kid(
            arch=route_arch or device_arch,
            family=_A8W8_MXFP8_FAMILY,
            kid=kid,
            output_dtype=Y.dtype,
            cu_num=cu_num,
        )
    _launch_a8w8_backend(
        XQ.unsqueeze(0),
        WQ.unsqueeze(0),
        Y.unsqueeze(0),
        x_scale,
        w_scale,
        None,
        _A8W8_MXFP8_FAMILY,
        resolved_kid,
        0,
    )
    return Y


# ---- MXFP8 NT / NN / TT / TN, plain B (gfx950 CO kids) ------------------------


def _mxfp8_directions(XQ: Tensor, WQ: Tensor) -> tuple[tuple[str, int, int], ...]:
    """Storage of logical XQ [M, K] / WQ [N, K] as the kernel names spell it: every
    (direction, A pitch, B pitch) that describes the tensors, the K-contiguous reading
    of an operand first.

    First letter A, second B. A "N" is stored [M, K] (strides (>= K, 1)), A "T"
    [K, M] (strides (1, >= M)); B "T" is stored [N, K] (strides (>= K, 1)), B "N"
    [K, N] (strides (1, >= N)). The pitch is the row pitch of a K-contiguous operand
    and the K-row pitch of a transposed one. A dimension of size 1 has no stride to
    speak of (it takes the packed pitch), so a single row or a single column is both
    storages: the bytes are the same either way.
    """
    M, K = XQ.shape
    N = WQ.shape[0]
    a_row, a_k = XQ.stride()
    b_row, b_k = WQ.stride()
    a = []
    if (K == 1 or a_k == 1) and (M == 1 or a_row >= K):
        a.append(("N", K if M == 1 else a_row))
    if (M == 1 or a_row == 1) and (K == 1 or a_k >= M):
        a.append(("T", M if K == 1 else a_k))
    b = []
    if (K == 1 or b_k == 1) and (N == 1 or b_row >= K):
        b.append(("T", K if N == 1 else b_row))
    if (N == 1 or b_row == 1) and (K == 1 or b_k >= N):
        b.append(("N", N if K == 1 else b_k))
    return tuple((x + y, pitch_a, pitch_b) for x, pitch_a in a for y, pitch_b in b)


# Scalar-only key, as _get_cached_a16w16_launch_plan: the pick filters the registry
# (one CO image stat per kid), which costs more than a small GEMM if redone per call.
@lru_cache(maxsize=256)
def _select_mxfp8_direction_kid(
    direction: str,
    M: int,
    N: int,
    K: int,
    arch: str,
    cu_num: int,
    stride_a: int | None = None,
    stride_b: int | None = None,
    stride_c: int | None = None,
) -> int | None:
    """Pick a supported NT / NN / TT / TN kid for the shape (any M, N, K >= 1).

    The rule is fitted to a sweep of every kid over 264 shapes per direction on a
    256-CU gfx950 (M 16 to 32768, N 128 to 8192, K 512 to 7168), where the pick is
    about 1% slower than the fastest kid on average and within 2% of it on 85% of
    the shapes:

    * 256x128 tiles while they do not outnumber the CUs, else 256x256: more, smaller
      tiles only pay while there are CUs left to fill.
    * GroupM for a tall, narrow grid (at least 4 M tiles of at most 8 N tiles):
      8 on 256x128, 4 on 256x256 (8 from 128 M tiles of at most 4 N tiles).

    The strides are those of ``mxfp8_view_extents`` (None: packed operands).
    """
    m_tiles = -(-M // 256)
    want_bn = 256 if m_tiles * -(-N // 128) > cu_num else 128

    # By the tile width of the kid ranked, not of the one wanted: when no kid of the
    # wanted width supports the strides, the other width takes its own GroupM.
    def want_group_m(bn):
        n_tiles = -(-N // bn)
        if m_tiles < 4 or n_tiles > 8:
            return 0
        return 4 if bn == 256 and not (m_tiles >= 128 and n_tiles <= 4) else 8

    best = None
    for kid, instance in get_registry(_A8W8_MXFP8_FAMILY, arch, cu_num).items():
        if mxfp8_direction(instance.bpreshuffle_co) != direction:
            continue
        if not a8w8_mxscale_bpreshuffle_supports_shape(
            instance, M, N, K, stride_a, stride_b, stride_c
        ):
            continue
        group_m = re.search(r"_gm(\d+)", instance.name)
        rank = (
            instance.B_N != want_bn,
            (int(group_m[1]) if group_m else 0) != want_group_m(instance.B_N),
            kid,
        )
        if best is None or rank < best[0]:
            best = (rank, kid)
    return None if best is None else best[1]


@lru_cache(maxsize=256)
def _mxfp8_kid_supports(
    kid: int,
    M: int,
    N: int,
    K: int,
    arch: str,
    cu_num: int,
    stride_a: int,
    stride_b: int,
    stride_c: int,
) -> bool:
    """Whether an a8w8_blockscale_mxfp8 kid runs the shape with these strides (the
    check the pick applies to every kid). Cached as _select_mxfp8_direction_kid."""
    instance = get_registry(_A8W8_MXFP8_FAMILY, arch, cu_num)[kid]
    return a8w8_mxscale_bpreshuffle_supports_shape(
        instance, M, N, K, stride_a, stride_b, stride_c
    )


def _mxfp8_unsupported(what: str, M, N, K, XQ, WQ, Y, arch) -> ValueError:
    return ValueError(
        f"{what} M={M}, N={N}, K={K} with XQ strides {tuple(XQ.stride())}, WQ strides "
        f"{tuple(WQ.stride())} and output strides {tuple(Y.stride())} on {arch}: M, "
        "N and K, one tile of rows of an operand stored [M, K] / [N, K] (256 of XQ, "
        "128 or 256 of WQ), 128 K rows of one stored [K, M] / [K, N], 256 rows of "
        "the output and each scale must stay below 2**31 (bytes)"
    )


@lru_cache(maxsize=256)
def _mxfp8_kid_direction(kid: int, arch: str, cu_num: int) -> str | None:
    """Layout ("NT" / "NN" / "TT" / "TN") of an a8w8_blockscale_mxfp8 kid, None if there
    is no such kid. Cached: the registry lookup costs more than a small GEMM."""
    instance = get_registry(_A8W8_MXFP8_FAMILY, arch, cu_num).get(kid)
    return None if instance is None else mxfp8_direction(instance.bpreshuffle_co)


def gemm_a8w8_blockscale_opus(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = torch.bfloat16,
    *,
    kernelId: int | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """gfx950 MXFP8 1x128 blockscale GEMM for NT / NN / TT / TN operand storage.

    Computes Y[M, N] = XQ[M, K] @ WQ[N, K]^T on logical shapes; the storage is
    read from the strides (see ``_mxfp8_directions``), so pass the transposed
    view of a [K, M] A or of a [K, N] B, never a copy. A and B are plain FP8
    (no ``shuffle_weight``), as DeepGEMM's fp8_gemm_{nt,nn,tn,tt}. x_scale is
    the E8M0 [M, ceil(K / 128)] scale with column-major bytes: the contiguous tensor
    ``per_group_quant_hip(transpose_scale=True)`` emits, or a strides (1, M) view. A
    contiguous x_scale is always read column-major, so a row-major [M, ceil(K / 128)]
    scale must be passed as ``scale.t().contiguous().t()``. w_scale is
    the E8M0 [ceil(N / 128), ceil(K / 128)] scale stored like WQ ([N/128, K/128] for
    B "T", [K/128, N/128] for B "N"). The last scale group of N / K covers the
    N % 128 / K % 128 elements left. Output is BF16.

    M, N and K are any sizes and the kernels read XQ, WQ and x_scale in place and
    write ``out`` in place: nothing is padded or copied. XQ, WQ and the output may
    each be 4 GiB or larger (M, N and K, and what one tile spans of each, stay below
    2**31: see ``mxfp8_view_extents``). An operand may be a view of a wider buffer
    (rows of a [M, K] / [N, K] operand any pitch >= K apart, K rows of a [K, M] /
    [K, N] one any pitch >= M / N apart), and so may ``out`` (rows any pitch >= N
    apart); only the operand's own bytes are read. An empty product (M, N or K of 0) returns an
    empty or zero output without a launch.

    Speed: the kernels copy 16 bytes at a time and are fastest on 128-byte aligned
    rows, i.e. with a pitch that is a multiple of 128 (K rows of a [K, M] / [K, N]
    operand, rows of a [M, K] / [N, K] one, rows of ``out``). A packed operand whose
    row length is not such a multiple (K % 128 != 0 stored [M, K], M % 128 != 0
    stored [K, M], ...) runs up to 2x slower on a small GEMM; a view of a buffer with
    an aligned pitch does not.

    ``kernelId`` runs that a8w8_blockscale_mxfp8 kid (0-31: NT 0-7, NN 8-15,
    TT 16-23, TN 24-31), whose layout the operands must have; otherwise one is
    picked by shape.
    """
    # 1. Check the request.
    if XQ.dim() != 2 or WQ.dim() != 2:
        raise ValueError("gemm_a8w8_blockscale_opus expects 2D XQ / WQ")
    if dtype != torch.bfloat16:
        raise ValueError("gemm_a8w8_blockscale_opus writes BF16 only")
    M, K = XQ.shape
    N = WQ.shape[0]
    if WQ.shape[1] != K:
        raise ValueError(
            f"XQ is [M, K] = {tuple(XQ.shape)} but WQ is [N, K] = {tuple(WQ.shape)}"
        )
    if out is None:
        Y = torch.empty((M, N), dtype=dtype, device=XQ.device)
        stride_c = N
    else:
        Y = out
        if Y.shape != (M, N) or Y.dtype != dtype:
            raise ValueError(
                f"out must be {dtype} [{M}, {N}], got {Y.dtype} {tuple(Y.shape)}"
            )
        row_stride, column_stride = Y.stride()
        if (N > 1 and column_stride != 1) or (M > 1 and row_stride < N):
            raise ValueError(
                "out must have contiguous rows (strides (>= N, 1)), got strides "
                f"{tuple(Y.stride())}"
            )
        stride_c = N if M == 1 else row_stride
    if M == 0 or N == 0 or K == 0:
        return Y.zero_() if Y.numel() else Y

    # 2. Read the storage (NT / NN / TT / TN) off the strides.
    directions = _mxfp8_directions(XQ, WQ)
    if not directions:
        raise ValueError(
            "gemm_a8w8_blockscale_opus serves NT / NN / TT / TN storage (XQ strides "
            "(>= K, 1) or (1, >= M), WQ strides (>= K, 1) or (1, >= N)); got "
            f"XQ strides {tuple(XQ.stride())}, WQ strides {tuple(WQ.stride())}"
        )
    arch, cu_num = _device_arch_and_cu(XQ.device)

    # 3. Pick the kid, unless the caller named one.
    if kernelId is None:
        # A single row or column is more than one storage (see _mxfp8_directions),
        # each with its own pitch: the first that a kid supports.
        for direction, stride_a, stride_b in directions:
            kernelId = _select_mxfp8_direction_kid(
                direction, M, N, K, arch, cu_num, stride_a, stride_b, stride_c
            )
            if kernelId is not None:
                break
        if kernelId is None:
            if not get_registry(_A8W8_MXFP8_FAMILY, arch, cu_num):
                raise ValueError(f"gemm_a8w8_blockscale_opus has no kernel for {arch}")
            layouts = " / ".join(stored for stored, _, _ in directions)
            raise _mxfp8_unsupported(
                f"no {layouts} MXFP8 kernel supports", M, N, K, XQ, WQ, Y, arch
            )
    else:
        kernelId = int(kernelId)
        direction = _mxfp8_kid_direction(kernelId, arch, cu_num)
        if direction is None:
            raise ValueError(
                f"kernelId {kernelId} is not an a8w8_blockscale_mxfp8 kid on {arch}"
            )
        if not any(direction == stored for stored, _, _ in directions):
            raise ValueError(
                f"kernelId {kernelId} is a {direction} kernel, but XQ strides "
                f"{tuple(XQ.stride())} and WQ strides {tuple(WQ.stride())} are "
                f"{' / '.join(stored for stored, _, _ in directions)} storage"
            )
        stride_a, stride_b = next(
            pitches for stored, *pitches in directions if stored == direction
        )
        if not _mxfp8_kid_supports(
            kernelId, M, N, K, arch, cu_num, stride_a, stride_b, stride_c
        ):
            what = f"kernelId {kernelId} ({direction}) does not support"
            raise _mxfp8_unsupported(what, M, N, K, XQ, WQ, Y, arch)

    # 4. Launch; the generated launcher checks the kid against the tensors.
    _opus_gemm_a8w8_blockscale_mxfp8_launch_raw(XQ, WQ, x_scale, w_scale, Y, kernelId)
    return Y


def _validate_a8w8_mxscale_bmm_tensors(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    kid: int,
) -> None:
    entry = "opus_gemm_a8w8_mxscale_bmm_launch"
    tensors = (XQ, WQ, Y, x_scale, w_scale)
    if any(tensor.dim() != 3 for tensor in tensors):
        raise ValueError(f"{entry}: all inputs and Y must be 3D")
    # This path validates inputs before Python allocates split-K workspace;
    # ordinary launches leave the same-device contract to the checked C++ ABI.
    device = XQ.device
    if any(tensor.device != device for tensor in tensors[1:]):
        devices = {tensor.device for tensor in tensors}
        raise ValueError(
            f"{entry}: all tensors must be on one device; got "
            f"{sorted(map(str, devices))}"
        )
    if XQ.dtype not in _FP8_DTYPES or WQ.dtype != XQ.dtype:
        raise ValueError(f"{entry}: XQ and WQ must have the same FP8 dtype")
    if Y.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{entry}: Y must be BF16 or FP32")
    if x_scale.dtype not in _E8M0_DTYPES or w_scale.dtype not in _E8M0_DTYPES:
        raise ValueError(
            f"{entry}: x_scale and w_scale must contain one-byte E8M0 values"
        )

    M, batch, K = map(int, XQ.shape)
    w_batch, N, w_K = map(int, WQ.shape)
    if min(M, batch, N, K) <= 0:
        raise ValueError(f"{entry}: M, batch, N and K must be positive")
    # The kid's own quantisation block, read off the same instance table the
    # generated kid->group table in C++ is built from. It used to be a literal
    # 128 here and in opus_bmm_a8w8_common_checks, and fixing only the C++ copy
    # left this one rejecting every correct GROUP_K=32 launch that reached it --
    # the same rule living in two places and drifting.
    arch, cu_num = _device_arch_and_cu(XQ.device)
    inst = get_registry(_A8W8_MXSCALE_BMM_FAMILY, arch, cu_num)[int(kid)]
    group_n, group = inst.GROUP_N, inst.GROUP_K
    if N % group_n or K % group:
        raise ValueError(
            f"{entry}: N and K must be multiples of {group_n} and {group}; got N={N}, K={K}"
        )
    if (w_batch, w_K) != (batch, K):
        raise ValueError(
            f"{entry}: WQ must have shape [{batch},N,{K}], got {tuple(WQ.shape)}"
        )
    if tuple(Y.shape) != (M, batch, N):
        raise ValueError(
            f"{entry}: Y must have shape {(M, batch, N)}, got {tuple(Y.shape)}"
        )
    expected_x_scale = (M, batch, K // group)
    expected_w_scale = (batch, N // group_n, K // group)
    if tuple(x_scale.shape) != expected_x_scale:
        raise ValueError(
            f"{entry}: x_scale must have shape {expected_x_scale}, "
            f"got {tuple(x_scale.shape)}"
        )
    if tuple(w_scale.shape) != expected_w_scale:
        raise ValueError(
            f"{entry}: w_scale must have shape {expected_w_scale}, "
            f"got {tuple(w_scale.shape)}"
        )
    if any(tensor.stride(-1) != 1 for tensor in (XQ, WQ, Y, x_scale, w_scale)):
        raise ValueError(f"{entry}: every tensor must be contiguous in its last axis")


def _launch_a8w8_mxscale_bmm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    *,
    kid: int,
    split_k: int,
    workspace: Tensor | None,
    route_arch: str | None = None,
    instance: object | None = None,
) -> Tensor:
    """Launch batch-first MXFP8 BMM through the shared physical launcher.

    Public tensors use ``[B,M,K]``, ``[B,N,K]`` and ``[B,M,N]``.  The raw
    kernels retain their established M-major ``[M,B,*]`` activation/output
    ABI; transpose views bridge the two contracts without copying storage.
    """
    if instance is None and any(
        tensor.dim() != 3 for tensor in (XQ, WQ, Y, x_scale, w_scale)
    ):
        raise ValueError(
            "opus_bmm A8W8 mxscale expects batch-first 3D " "XQ/WQ/Y/x_scale/w_scale"
        )
    launch_x = XQ.transpose(0, 1)
    launch_y = Y.transpose(0, 1)
    launch_x_scale = x_scale.transpose(0, 1)

    if instance is not None and (
        split_k <= 1 or (workspace is not None and not instance.direct_only)
    ):
        # The checked C++ entry validates tensors and caller-owned workspace,
        # including device, dtype, layout, capacity and alignment, and the
        # kid's M/N/K tile alignment, which no plan is built here to check.
        # Planning is only needed below when Python must allocate the
        # workspace itself.
        if workspace is not None and not isinstance(workspace, Tensor):
            raise TypeError(
                "opus_gemm_a8w8_mxscale_bmm_launch: workspace must be a Tensor"
            )
        _launch_a8w8_backend(
            launch_x,
            WQ,
            launch_y,
            launch_x_scale,
            w_scale,
            workspace,
            _A8W8_MXSCALE_BMM_FAMILY,
            kid,
            max(1, split_k),
        )
        return Y

    M, batch, K = map(int, launch_x.shape)
    N = int(WQ.shape[1])
    device_arch, cu_num = _device_arch_and_cu(XQ.device)
    arch = route_arch or device_arch
    plan = _get_cached_a8w8_mxscale_bmm_plan(
        arch,
        int(kid),
        Y.dtype,
        M,
        batch,
        N,
        K,
        int(split_k),
        cu_num=cu_num,
    )

    launch_workspace = workspace
    workspace_spec = plan.workspace_spec
    if workspace_spec is not None:
        # Workspace sizing reads Tensor dimensions before entering C++. Keep
        # the full Python contract here so malformed metadata cannot drive an
        # allocation. The split-one hot path above remains C++-checked only.
        _validate_a8w8_mxscale_bmm_tensors(
            launch_x,
            WQ,
            launch_y,
            launch_x_scale,
            w_scale,
            int(kid),
        )
        required_numel = workspace_spec.shape[0]
        if launch_workspace is None:
            launch_workspace = torch.empty(
                workspace_spec.shape,
                dtype=workspace_spec.dtype,
                device=XQ.device,
            )
        else:
            if not isinstance(launch_workspace, Tensor):
                raise TypeError(
                    "opus_gemm_a8w8_mxscale_bmm_launch: workspace must be a Tensor"
                )
            if launch_workspace.device != XQ.device:
                raise ValueError(
                    "opus_gemm_a8w8_mxscale_bmm_launch: workspace must be on "
                    f"{XQ.device}, got {launch_workspace.device}"
                )
            if launch_workspace.dtype != workspace_spec.dtype:
                raise ValueError(
                    "opus_gemm_a8w8_mxscale_bmm_launch: workspace must be FP32"
                )
            if not launch_workspace.is_contiguous():
                raise ValueError(
                    "opus_gemm_a8w8_mxscale_bmm_launch: workspace must be contiguous"
                )
            if launch_workspace.numel() < required_numel:
                raise ValueError(
                    "opus_gemm_a8w8_mxscale_bmm_launch: workspace capacity is "
                    f"{launch_workspace.numel()}, but {required_numel} elements "
                    "are required"
                )
    elif launch_workspace is not None:
        raise ValueError(
            f"OPUS BMM kid {plan.resolved_kid} with split_k={split_k} "
            "does not use workspace"
        )

    _launch_a8w8_backend(
        launch_x,
        WQ,
        launch_y,
        launch_x_scale,
        w_scale,
        launch_workspace,
        _A8W8_MXSCALE_BMM_FAMILY,
        plan.resolved_kid,
        plan.abi_split_k,
    )
    return Y


def bmm_a8w8_mxscale_opus(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
    kernelId: int | None = None,
    splitK: int | None = None,
    *,
    group_size: int = 128,
) -> Tensor:
    """Run OPUS MXFP8 BMM with a row-major weight.

    ``x`` is [M, G, K], ``wo_a`` is [G, N, K], ``x_scale`` is
    [M, G, K/group_size], and ``w_scale`` is
    [G, N/group_size, K/group_size]. Scales are ordinary E8M0 blocks;
    ``group_size`` is 32 or 128. Returns ``out`` [M, G, N], allocating it
    with ``dtype`` when omitted.

    ``kernelId=None`` selects the shape heuristic. An incompatible tuned id
    falls back to a compatible kernel and drops its splitK. ``splitK=None``,
    0 and 1 all mean no split. Use :func:`bmm_a8w8_mxscale_opus_bpreshuffle`
    for a weight already in the (16, 16) MFMA-fragment layout.
    """
    from .policy import (
        _heuristic_mxscale_bmm_kid,
        _validate_mxscale_bmm_group_size,
        mxscale_bmm_kid_block,
        mxscale_bmm_kid_runs_m,
        mxscale_bmm_kid_takes_b_layout,
        mxscale_bmm_kid_takes_plain_scales,
    )

    _validate_mxscale_bmm_group_size(group_size)
    block = f"{group_size}x{group_size}"
    gfx, cu_num = _device_arch_and_cu(x.device)
    scope = {"gfx": gfx, "cu_num": cu_num}
    m, g, k = map(int, x.shape)
    n = int(wo_a.shape[1])
    Y = out if out is not None else torch.empty((m, g, n), dtype=dtype, device=x.device)

    # A stale tuned row may name a different layout, scale block or M alignment.
    # Discard its splitK along with the id before choosing a row-major fallback.
    if kernelId is not None and not (
        mxscale_bmm_kid_takes_b_layout(int(kernelId), False, **scope)
        and mxscale_bmm_kid_takes_plain_scales(int(kernelId), **scope)
        and mxscale_bmm_kid_block(int(kernelId), **scope) == block
        and mxscale_bmm_kid_runs_m(int(kernelId), m, **scope)
    ):
        kernelId = splitK = None
    if kernelId is None:
        kernelId = _heuristic_mxscale_bmm_kid(
            g, m, n, k, group_size=group_size, **scope
        )

    return _launch_bmm_a8w8_mxscale_opus(
        x, wo_a, x_scale, w_scale, Y, kid=int(kernelId), split_k=splitK
    )


def bmm_a8w8_mxscale_opus_bpreshuffle(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
    kernelId: int | None = None,
    splitK: int | None = None,
    *,
    group_size: int = 128,
    group_n: int | None = None,
) -> Tensor:
    """Run OPUS MXFP8 BMM with an already preshuffled weight.

    ``wo_a`` [G, N, K] must come from ``shuffle_weight(w, layout=(16, 16))``;
    this entry does not shuffle it. ``x`` is [M, G, K], ``x_scale`` is
    [M, G, K/group_size], and ``w_scale`` is
    [G, N/group_n, K/group_size]. Scales keep their ordinary E8M0 layout.
    ``group_n`` defaults to ``group_size``; supported weight-scale blocks are
    32x32, 128x128 and 1x32 (``group_n=1, group_size=32``).

    Returns ``out`` [M, G, N], allocating it with ``dtype`` when omitted.
    ``kernelId=None`` selects a compatible preshuffled kernel. An incompatible
    tuned id falls back to one and drops its splitK. ``splitK=None``, 0 and 1
    all mean no split.
    """
    from .policy import (
        _heuristic_mxscale_bmm_bpreshuffle_kid,
        mxscale_bmm_groups_of_block,
        mxscale_bmm_kid_block,
        mxscale_bmm_kid_runs_m,
        mxscale_bmm_kid_takes_b_layout,
        mxscale_bmm_kid_takes_plain_scales,
    )

    group_n = group_size if group_n is None else group_n
    block = f"{group_n}x{group_size}"
    mxscale_bmm_groups_of_block(block)
    gfx, cu_num = _device_arch_and_cu(x.device)
    scope = {"gfx": gfx, "cu_num": cu_num}
    m, g, k = map(int, x.shape)
    n = int(wo_a.shape[1])
    Y = out if out is not None else torch.empty((m, g, n), dtype=dtype, device=x.device)

    # The preshuffled entry accepts only matching B and ordinary scale layouts.
    # A padded-M tuned row can also require an alignment the real M lacks.
    if kernelId is not None and not (
        mxscale_bmm_kid_takes_b_layout(int(kernelId), True, **scope)
        and mxscale_bmm_kid_takes_plain_scales(int(kernelId), **scope)
        and mxscale_bmm_kid_block(int(kernelId), **scope) == block
        and mxscale_bmm_kid_runs_m(int(kernelId), m, **scope)
    ):
        kernelId = splitK = None
    if kernelId is None:
        kernelId = _heuristic_mxscale_bmm_bpreshuffle_kid(
            g,
            m,
            n,
            k,
            group_size=group_size,
            group_n=group_n,
            output_dtype=Y.dtype,
            **scope,
        )
        if kernelId is None:
            raise ValueError(
                f"no preshuffled-B kid runs (g={g}, m={m}, n={n}, k={k}, "
                f"group_size={group_size}): the tuned row is absent or "
                f"unusable and no fallback tile divides this N and K "
                f"for weight scale block {block}."
            )

    return _launch_bmm_a8w8_mxscale_opus(
        x, wo_a, x_scale, w_scale, Y, kid=int(kernelId), split_k=splitK
    )


def _launch_bmm_a8w8_mxscale_opus(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor,
    *,
    kid: int,
    split_k: int | None,
) -> Tensor:
    """Allocate split-K workspace and launch the entry's already selected kid."""
    split_k = int(split_k if split_k is not None else 1)
    if split_k == 0:  # Public no-split convention; launchers require one.
        split_k = 1
    _opus_gemm_a8w8_mxscale_bmm_launch_raw(
        x,
        wo_a,
        Y,
        x_scale,
        w_scale,
        workspace=_mxscale_bmm_workspace(x, wo_a, Y, kid, split_k),
        kid=kid,
        split_k=split_k,
    )
    return Y


def _mxscale_bmm_workspace(
    x: Tensor, wo_a: Tensor, Y: Tensor, kid: int, split_k: int
) -> Tensor | None:
    """The FP32 split-K workspace kid needs on mmajor ``x`` [M, G, K], or None."""
    if split_k <= 1:
        return None
    m, g, k = map(int, x.shape)
    arch, cu_num = _device_arch_and_cu(x.device)
    spec = _get_cached_a8w8_mxscale_bmm_plan(
        arch, kid, Y.dtype, m, g, int(wo_a.shape[1]), k, split_k, cu_num
    ).workspace_spec
    if spec is None:
        return None
    return torch.empty(spec.shape, dtype=spec.dtype, device=x.device)


__all__ = [
    "bmm_a8w8_mxscale_opus",
    "bmm_a8w8_mxscale_opus_bpreshuffle",
    "gemm_a8w8_blockscale_opus",
    "opus_gemm_a8w8_blockscale_bpreshuffle_tune",
]
