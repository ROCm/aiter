# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# MXFP8 x MXFP4 GEMM (a8w4). A (activation) is mxfp8 (e4m3, 1 byte/elem); B
# (weight) is mxfp4 (e2m1, 2 elems/byte). Both operands carry OCP MX e8m0 block
# scales (block=32).
# gfx1250: ASM, kernarg preload mode. The tuned CSV selects kernel and split
# count; misses use the .cu heuristic. See csrc/py_itfs_cu/asm_mxfp8fp4gemm.cu.
# gfx950: the FlyDSL mxscale preshuffle GEMM (flydsl_mxpsh_*_F8_F4_*); its own
# tuned CSV (a8w4_mxscale_bpreshuffle_tuned_gemm) selects the kernelName, misses
# use the FlyDSL heuristic tile.

import functools

import pandas as pd
import torch
from torch import Tensor

from aiter import logger

from ..jit.core import AITER_CONFIGS, AITER_LOG_TUNED_CONFIG, compile_ops
from ..jit.utils.asm_guard import require_gfx1250_asm
from ..jit.utils.chip_info import get_cu_num, get_gfx_runtime
from ..utility import dtypes
from .gemm_op_a8w8 import (
    _mxfp8fp4_gemm_validate,
    _reduce_mxfp8_partials,
    _resolve_mxfp8_gemm_config,
)
from .gemm_op_common import get_padded_m, warm_up_tuned_shape
from .mxfp8fp4gemm_common import mxfp8_compile_guard


@compile_ops(
    "module_mxfp8fp4gemm_asm",
    fc_name="mxfp8_mxfp4_gemm_asm",
    ffi_type="ctypes",
)
def _mxfp8_mxfp4_gemm_asm(
    A: Tensor,  # A:[M, K]   mxfp8 e4m3 (preshuffled if a_preshuffle=1)
    B: Tensor,  # B:[N, K/2] mxfp4 e2m1 (always preshuffled)
    ScaleA: Tensor,  # ScaleA:[M, K/32] e8m0 (shuffled)
    ScaleB: Tensor,  # ScaleB:[N, K/32] e8m0 (shuffled)
    out: Tensor,  # BF16 [M, N], or [splitk, M, N] for partial outputs
    kernelName: str | None = None,
    a_preshuffle: int = 1,
    splitk: int = 1,
) -> None:
    """Write compact BF16 [splitk, M, N] partials (or [M, N] for splitk=1).

    ``out`` must be contiguous with at least splitk*M*N elements. A workspace
    slice may have a nonzero storage offset. Only the first splitk*M*N elements
    from out.data_ptr() are written; extra capacity is untouched. The output
    shape does not set row/plane strides, and padded/strided views are unsupported.
    """


_A8W4_MXSCALE_TUNED_KEYS = ["gfx", "cu_num", "M", "N", "K"]


def _load_a8w4_mxscale_tuned(tuned_file: str) -> dict:
    """{(gfx, cu_num, M, N, K): row} of the gfx950 a8w4 tuned CSV."""
    try:
        df = pd.read_csv(tuned_file).drop_duplicates()
    except (OSError, pd.errors.EmptyDataError):
        return {}  # no tuned shapes on this install
    return df.set_index(_A8W4_MXSCALE_TUNED_KEYS).to_dict("index")


@functools.lru_cache(maxsize=1024)
def _a8w4_mxscale_kernel_name_gfx950(M: int, N: int, K: int) -> str | None:
    """The tuned row's kernelName at M or a padded M (a row that cannot run the
    real M is skipped), else the FlyDSL heuristic tile; None if no tile fits."""
    from .flydsl.mxscale_preshuffle_kernels import (
        a8w4_kernel_fits,
        pick_a8w4_kernel_name_gfx950,
    )

    tuned_file = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W4_MXSCALE_BPRESHUFFLE_FILE
    warm_up_tuned_shape(tuned_file, N, K)
    gfx, cu_num = get_gfx_runtime(), get_cu_num()
    rows = _load_a8w4_mxscale_tuned(tuned_file)
    for gl in (None, 0, 1):
        padded_m = M if gl is None else get_padded_m(M, N, K, gl)
        row = rows.get((gfx, cu_num, padded_m, N, K))
        if (
            row is not None
            and row["libtype"] == "flydsl"
            and a8w4_kernel_fits(row["kernelName"], M, N, K)
        ):
            if AITER_LOG_TUNED_CONFIG:
                logger.info(
                    f"shape is M:{M}, N:{N}, K:{K}, found padded_M: {padded_m} tuned "
                    f"on cu_num = {cu_num} in {tuned_file}, kernel name is "
                    f"{row['kernelName']}!"
                )
            return str(row["kernelName"])
    name = pick_a8w4_kernel_name_gfx950(M, N, K)
    logger.warning(
        f"[gfx950] gemm_a8w4_mxfp8 untuned M={M}, N={N}, K={K}; falling back to "
        f"flydsl kernel '{name}'."
    )
    return name


def _gemm_a8w4_mxfp8_gfx950(A, B, ScaleA, ScaleB, Y, a_preshuffle, kernelName, splitk):
    """gfx950: the FlyDSL a8w4 mxpsh GEMM into ``Y``. A is row-major
    (``a_preshuffle`` must be False); B is shuffle_weight(., (16, 16)); ScaleA /
    ScaleB are the e8m0 scales through aiter.ops.shuffle.shuffle_scale. The
    split count is the kernelName's ``_sk``: an explicit ``splitk`` must agree."""
    from .flydsl.mxscale_preshuffle_kernels import (
        a8w4_launch_params,
        run_gemm_a8w4_gfx950,
    )

    if a_preshuffle:
        raise NotImplementedError(
            "gfx950 a8w4 MXFP8xMXFP4 GEMM reads a row-major A: pass a_preshuffle=False"
        )
    M, K = A.shape
    N = B.shape[0]
    if not kernelName:
        kernelName = _a8w4_mxscale_kernel_name_gfx950(M, N, K)
        if kernelName is None:
            raise NotImplementedError(
                f"gfx950 a8w4 MXFP8xMXFP4 GEMM: no FlyDSL tile for M={M}, N={N}, "
                f"K={K}"
            )
    params = a8w4_launch_params(kernelName, M, N, K)
    if params is not None and splitk is not None and int(splitk) != params[-1]:
        raise ValueError(
            f"gfx950 a8w4 MXFP8xMXFP4 GEMM: splitk={splitk} disagrees with "
            f"{kernelName!r}"
        )
    return run_gemm_a8w4_gfx950(A, B, ScaleA, ScaleB, Y, kernelName)


def _gemm_a8w4_mxfp8_fake(
    A: Tensor,
    B: Tensor,
    ScaleA: Tensor,
    ScaleB: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    a_preshuffle: bool | None = None,
    kernelName: str = "",
    splitk: int | None = None,
    out: Tensor | None = None,
) -> Tensor:
    if out is not None:
        return out
    return torch.empty((A.shape[0], B.shape[0]), dtype=dtype, device=A.device)


@mxfp8_compile_guard(mutates_args=["out"], gen_fake=_gemm_a8w4_mxfp8_fake)
def gemm_a8w4_mxfp8(
    A: Tensor,  # A:[M, K]   mxfp8 e4m3
    B: Tensor,  # B:[N, K/2] mxfp4 e2m1
    ScaleA: Tensor,  # ScaleA:[M, K/32] e8m0
    ScaleB: Tensor,  # ScaleB:[N, K/32] e8m0
    dtype: torch.dtype = dtypes.bf16,
    a_preshuffle: bool | None = None,
    kernelName: str = "",
    splitk: int | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """MXFP8 (activation) x MXFP4 (weight) GEMM (a8w4). D[M,N] = A @ B^T with
    e8m0 block scales; returns ``out`` (a contiguous [M, N]) or a new tensor of
    ``dtype``, as gemm_a8w8_mxfp8_bpreshuffle does. ``a_preshuffle=None`` is
    the arch's layout: False on gfx950, True on gfx1250.

    gfx950 runs the FlyDSL mxscale preshuffle GEMM: A row-major, B
    shuffle_weight(., (16, 16)), ScaleA / ScaleB the [M, K/32] / [N, K/32] e8m0
    scales through aiter.ops.shuffle.shuffle_scale, N % 32 == 0, a bf16 or fp16
    output. ``kernelName`` is a ``flydsl_mxpsh_*_F8_F4_*`` name; without one,
    the gfx950 row of a8w4_mxscale_bpreshuffle_tuned_gemm at M (or a padded M)
    picks it, else the FlyDSL heuristic. The split count is the kernelName's:
    an explicit ``splitk`` must agree with it.

    gfx1250 (below) runs the ASM kernels into a bf16 output. Select kernel and split count from
    ``b_intype=mxfp4`` rows in the shared tuned CSV unless overridden.
    Try exact M first, then get_padded_m at granularity levels 0 and 1; all other
    key fields must match exactly. Reuse a row only if its saved and actual shapes
    satisfy the kernel guards. Lookup does not pad inputs or change output shape.
    Missing CSVs and invalid tuned rows are logged and discarded as config misses.
    A miss uses the native heuristic and preserves an explicit ``splitk``;
    otherwise it defaults to one split. Explicit kernels bypass the CSV and
    default to one split. A CSV kernel incompatible with an explicit split count
    is skipped; an invalid explicit kernel/count combination raises before
    output allocation.

    Split counts are literal counts, not log2 values. The 256x256_4x4 and
    64x512_4x1 kernels support power-of-two splits with K/splitk a multiple
    of 128 and at least 512 or 768, respectively, subject to
    splitk * ceil(M/tile_m) * ceil(N/tile_n) <= 256. The shared FlyDSL reducer
    accumulates BF16 partials in FP32 and writes the public BF16 [M,N] output.
    Each partial is rounded before reduction, so results can differ from ``splitk=1``.

    K is taken from A (mxfp8, ``A.shape[1] == K``); B is packed mxfp4 with
    ``B.shape == [N, K/2]``."""
    require_gfx1250_asm("gemm_a8w4_mxfp8")
    M = A.shape[0]
    N = B.shape[0]
    K = A.shape[1]
    if out is not None:
        if tuple(out.shape) != (M, N) or not out.is_contiguous():
            raise ValueError(
                f"a8w4 MXFP8xMXFP4 GEMM: out must be a contiguous {(M, N)}, got "
                f"{tuple(out.shape)} stride {tuple(out.stride())}"
            )
        dtype = out.dtype
    # gfx950 also writes fp16; gfx1250 narrows to bf16 below.
    if dtype not in (dtypes.bf16, dtypes.fp16):
        raise NotImplementedError(
            f"gfx1250 a8w4 MXFP8xMXFP4 GEMM: unsupported output dtype {dtype}"
        )
    if K % 128 != 0:  # A (m/2,k/128) preshuffle
        raise NotImplementedError(
            f"gfx1250 a8w4 MXFP8xMXFP4 GEMM requires K%128==0, got K={K}"
        )
    if N % 16 != 0:  # B 16x16 preshuffle
        raise NotImplementedError(
            f"gfx1250 a8w4 MXFP8xMXFP4 GEMM requires N%16==0, got N={N}"
        )
    if M == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup and the preshuffle guard below, which is moot for M=0.
        if dtype != dtypes.bf16 and get_gfx_runtime() != "gfx950":
            raise NotImplementedError(
                f"gfx1250 a8w4 MXFP8xMXFP4 GEMM: unsupported output dtype {dtype}"
            )
        return (
            out
            if out is not None
            else torch.empty((0, N), dtype=dtype, device=A.device)
        )
    if get_gfx_runtime() == "gfx950":
        Y = torch.empty((M, N), dtype=dtype, device=A.device) if out is None else out
        return _gemm_a8w4_mxfp8_gfx950(
            A, B, ScaleA, ScaleB, Y, a_preshuffle, kernelName, splitk
        )
    if dtype != dtypes.bf16:
        raise NotImplementedError(
            f"gfx1250 a8w4 MXFP8xMXFP4 GEMM: unsupported output dtype {dtype}"
        )
    if a_preshuffle is None:
        a_preshuffle = True
    if a_preshuffle and M % 2 != 0:  # A (m/2,k/128) preshuffle
        raise NotImplementedError(
            f"gfx1250 a8w4 MXFP8xMXFP4 GEMM a_preshuffle requires M%2==0, got M={M}"
        )
    kernelName, splitk = _resolve_mxfp8_gemm_config(
        M, N, K, a_preshuffle, dtype, kernelName, splitk, b_intype="mxfp4"
    )
    if splitk > 1:
        _mxfp8fp4_gemm_validate(
            A, B, kernelName or None, "mxfp4", int(bool(a_preshuffle)), splitk
        )
    allocate = torch.zeros if splitk > 1 else torch.empty
    raw = allocate(
        (splitk, M, N) if splitk > 1 else (M, N), dtype=dtype, device=A.device
    )
    _mxfp8_mxfp4_gemm_asm(
        A,
        B,
        ScaleA,
        ScaleB,
        raw,
        kernelName if kernelName else None,
        int(bool(a_preshuffle)),
        splitk,
    )
    result = _reduce_mxfp8_partials(raw) if splitk > 1 else raw
    if out is None:
        return result
    # The ASM writes its own buffer; a caller's out receives a copy.
    return out.copy_(result)
