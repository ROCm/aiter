# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# MXFP8 x MXFP4 GEMM (a8w4). A (activation) is mxfp8 (e4m3, 1 byte/elem); B
# (weight) is mxfp4 (e2m1, 2 elems/byte). Both operands carry OCP MX e8m0 block
# scales (block=32).
# gfx1250: ASM, kernarg preload mode. The tuned CSV selects kernel and split
# count; misses use the .cu heuristic. See csrc/py_itfs_cu/asm_mxfp8fp4gemm.cu.
# gfx950: the FlyDSL mxscale preshuffle GEMM (flydsl_mxpsh_*_F8_F4_*); its own
# tuned CSV (a8w4_mxscale_bpreshuffle_tuned_gemm) selects the kernelName, misses
# use the FlyDSL heuristic tile. gemm_a4w8_mxfp8 is the same GEMM with an fp4 A
# and an fp8 B (flydsl_mxpsh_*_F4_F8_*), gfx950 only; no a4w8 tuned table ships
# yet, so it takes the heuristic tile unless AITER_CONFIG_GEMM_A4W8_MXSCALE_BPRESHUFFLE
# names one. Both take the DeepGEMM layouts nt / nn / tn / tt and plain or
# preshuffled activation scales; prepare_a8w4_weight / prepare_a4w8_weight bring
# a weight into the one layout the kernel reads, once at load.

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


@functools.cache
def _load_mxscale_tuned(tuned_file: str) -> dict:
    """{(gfx, cu_num, M, N, K): row} of a gfx950 a8w4 / a4w8 tuned CSV, read once
    per file (the tuner clears it after writing rows)."""
    try:
        df = pd.read_csv(tuned_file).drop_duplicates()
    except (OSError, pd.errors.EmptyDataError):
        return {}  # no tuned shapes on this install
    return df.set_index(_A8W4_MXSCALE_TUNED_KEYS).to_dict("index")


@functools.lru_cache(maxsize=2048)
def _mxscale_kernel_name_gfx950(
    tag: str, M: int, N: int, K: int, splitk: int | None = None
) -> str | None:
    """gemm_{tag}_mxfp8's kernelName for a shape: the tuned row's at M or a padded
    M (a row that cannot run the real M, or of a split count other than an
    explicit ``splitk``, is skipped), else the FlyDSL heuristic tile (of
    ``splitk`` splits when given); None if no tile fits."""
    mk = _mxscale_kernels()
    if tag == "a4w8":
        tuned_file = AITER_CONFIGS.AITER_CONFIG_GEMM_A4W8_MXSCALE_BPRESHUFFLE_FILE
        launch_params, pick = mk.a4w8_launch_params, mk.pick_a4w8_kernel_name_gfx950
    else:
        tuned_file = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W4_MXSCALE_BPRESHUFFLE_FILE
        launch_params, pick = mk.a8w4_launch_params, mk.pick_a8w4_kernel_name_gfx950
    warm_up_tuned_shape(tuned_file, N, K)
    gfx, cu_num = get_gfx_runtime(), get_cu_num()
    rows = _load_mxscale_tuned(tuned_file)
    for gl in (None, 0, 1):
        padded_m = M if gl is None else get_padded_m(M, N, K, gl)
        row = rows.get((gfx, cu_num, padded_m, N, K))
        params = (
            launch_params(row["kernelName"], M, N, K)
            if row is not None and row["libtype"] == "flydsl"
            else None
        )
        if params is not None and (splitk is None or params[-1] == splitk):
            if AITER_LOG_TUNED_CONFIG:
                logger.info(
                    f"shape is M:{M}, N:{N}, K:{K}, found padded_M: {padded_m} tuned "
                    f"on cu_num = {cu_num} in {tuned_file}, kernel name is "
                    f"{row['kernelName']}!"
                )
            return str(row["kernelName"])
    name = pick(M, N, K, splitk)
    logger.warning(
        f"[gfx950] gemm_{tag}_mxfp8 untuned M={M}, N={N}, K={K}"
        f"{'' if splitk is None else f', splitk={splitk}'}; falling back to "
        f"flydsl kernel '{name}'."
    )
    return name


_LAYOUTS = ("nt", "nn", "tn", "tt")
_FP8_E4M3 = frozenset({torch.float8_e4m3fn})
_FP4_PACKED = frozenset({torch.uint8, dtypes.fp4x2})
_E8M0 = frozenset({torch.uint8, dtypes.fp8_e8m0})


def _e8m0_bytes(scale):
    """An e8m0 scale as its uint8 bytes, which every path reads alike. Inductor's
    post-grad pass skips a node reading a float8_e8m0fnu tensor unless it is a
    view / copy, so the auto_functionalized_v2 around an op mutating out would
    be left in the graph ("auto_functionalized_v2 was not removed")."""
    return scale.view(torch.uint8) if scale.dtype == dtypes.fp8_e8m0 else scale


def _check_layout(layout):
    if layout not in _LAYOUTS:
        raise ValueError(f"layout must be one of {_LAYOUTS}, got {layout!r}")


def _fp4_transpose_packed(x: Tensor) -> Tensor:
    """[R, C/2] fp4 codes packed along C (low nibble first) -> [C, R/2] packed
    along R: the transpose of the logical [R, C] matrix, repacked. R must be even."""
    u = x.view(torch.uint8)
    codes = torch.stack((u & 0xF, u >> 4), dim=-1).reshape(u.shape[0], -1)
    t = codes.t().contiguous()
    return (t[:, 0::2] | (t[:, 1::2] << 4)).contiguous()


def _a_mk(A: Tensor, layout: str, a_fp4: bool) -> Tensor:
    """A as the kernel reads it: [M, K] (fp8) / [M, K/2] (fp4) row-major. A ``t``
    layout passes A as [K, M] / [K, M/2] and costs a transposed copy a call."""
    if layout[0] == "n":
        return A
    return _fp4_transpose_packed(A) if a_fp4 else A.t().contiguous()


def _logical_mk(A: Tensor, layout: str, a_fp4: bool) -> tuple[int, int]:
    """(M, K) of the logical A for a layout."""
    rows, cols = int(A.shape[0]), int(A.shape[1])
    if layout[0] == "n":
        return rows, cols * (2 if a_fp4 else 1)
    return cols * (2 if a_fp4 else 1), rows


def _prepare_weight(B, ScaleB, layout, b_fp4, w_scale_preshuffled):
    from .shuffle import shuffle_scale, shuffle_weight

    what = f"prepare_{'a8w4' if b_fp4 else 'a4w8'}_weight"
    _check_layout(layout)
    if B.dim() != 2 or B.dtype not in (_FP4_PACKED if b_fp4 else _FP8_E4M3):
        raise ValueError(
            f"{what}: B must be a 2D "
            f"{'fp4 packed two a byte (uint8 / float4_e2m1fn_x2)' if b_fp4 else 'fp8 e4m3fn'}"
            f" tensor, got {B.dtype} shape {tuple(B.shape)}"
        )
    # A t layout passes B as [N, K], an n layout as [K, N]; fp4 packs along the
    # stored rows' minor dimension.
    rows, cols = B.shape
    cols *= 2 if b_fp4 else 1
    N, K = (cols, rows) if layout[1] == "n" else (rows, cols)
    if K % 32:
        raise ValueError(f"{what}: K must be a multiple of 32, got K={K}")
    # Checked before any reinterpretation or padding: shuffle_scale pads a short
    # scale with 1.0 and would hide a missing row or group.
    want = (
        ((N + 255) // 256 * 256, (K // 32 + 7) // 8 * 8)
        if w_scale_preshuffled
        else (N, K // 32)
    )
    if ScaleB.dtype not in _E8M0 or tuple(ScaleB.shape) != want:
        raise ValueError(
            f"{what}: ScaleB must be an e8m0 (float8_e8m0fnu / uint8) "
            f"{'shuffle_scale' if w_scale_preshuffled else 'plain [N, K/32]'} tensor of "
            f"shape {want} for N={N}, K={K}, got {ScaleB.dtype} {tuple(ScaleB.shape)}"
        )
    if w_scale_preshuffled and not ScaleB.is_contiguous():
        raise ValueError(f"{what}: a preshuffled ScaleB must be contiguous")
    if layout[1] == "n":  # B passed as [K, N] (fp4: [K, N/2], packed along N)
        B = _fp4_transpose_packed(B) if b_fp4 else B.t().contiguous()
    B = shuffle_weight(B.view(torch.uint8) if b_fp4 else B, layout=(16, 16))
    if not w_scale_preshuffled:
        ScaleB = shuffle_scale(ScaleB.view(dtypes.fp8_e8m0))
    return B, ScaleB


def prepare_a8w4_weight(
    B: Tensor, ScaleB: Tensor, layout: str = "nt", w_scale_preshuffled: bool = False
) -> tuple[Tensor, Tensor]:
    """gemm_a8w4_mxfp8's weight and its scale as the gfx950 kernel reads them, once
    at load: B fp4 [N, K/2] (``layout`` ``nt`` / ``tt``) or [K, N/2] packed along N
    (``nn`` / ``tn``) -> shuffle_weight(., (16, 16)) of [N, K/2]; ScaleB the [N,
    K/32] e8m0 scale in any layout -> shuffle_scale (unless already preshuffled)."""
    return _prepare_weight(B, ScaleB, layout, True, w_scale_preshuffled)


def prepare_a4w8_weight(
    B: Tensor, ScaleB: Tensor, layout: str = "nt", w_scale_preshuffled: bool = False
) -> tuple[Tensor, Tensor]:
    """``prepare_a8w4_weight`` for gemm_a4w8_mxfp8's fp8 weight: B [N, K] (``nt``
    / ``tt``) or [K, N] (``nn`` / ``tn``) -> shuffle_weight(., (16, 16)) of [N, K]."""
    return _prepare_weight(B, ScaleB, layout, False, w_scale_preshuffled)


def _quant_prepare_weight(W, layout, b_fp4):
    from .flydsl.kernels.mx_quant_preshuffle_weight import (
        build_mx_quant_preshuffle_weight,
    )
    from .flydsl.kernels.tensor_shim import (
        _run_compiled,
        current_stream_arg,
        ptr_arg,
    )

    tag = "a8w4" if b_fp4 else "a4w8"
    _check_layout(layout)
    gfx = get_gfx_runtime()
    if gfx != "gfx950":
        raise NotImplementedError(
            f"quant_prepare_{tag}_weight runs on gfx950, got {gfx}"
        )
    if W.device.type != "cuda":
        raise ValueError(
            f"quant_prepare_{tag}_weight: W must be on a GPU, got {W.device}"
        )
    if W.dtype != dtypes.bf16 or W.dim() != 2 or not W.is_contiguous():
        raise ValueError(
            f"quant_prepare_{tag}_weight: W must be a contiguous 2D bf16 tensor, got "
            f"{W.dtype} shape {tuple(W.shape)} stride {tuple(W.stride())}"
        )
    kn = layout[1] == "n"
    K, N = W.shape if kn else W.shape[::-1]
    # shuffle_weight's 16-row x 32-byte tiles; a 16-row tile of fp4 codes is K / 2 bytes.
    if N % 16 or K % 64:
        raise NotImplementedError(
            f"quant_prepare_{tag}_weight needs N % 16 == 0 and K % 64 == 0, got N={N}, K={K}"
        )
    if 2 * N * K >= 1 << 31:  # 32-bit buffer offsets
        raise NotImplementedError(f"quant_prepare_{tag}_weight: {N}x{K} is too large")
    kg_pad = (K // 32 + 7) // 8 * 8
    n_pad = (N + 255) // 256 * 256
    # One block a 32-row x 8-group scale tile: gfx9 launches at most 65536 along y.
    if kg_pad // 8 > 1 << 16:
        raise NotImplementedError(
            f"quant_prepare_{tag}_weight: K={K} needs {kg_pad // 8} blocks along the "
            f"launch grid's y, past its 65536"
        )
    B = torch.empty(
        (N, K // 2 if b_fp4 else K),
        dtype=torch.uint8 if b_fp4 else dtypes.fp8,
        device=W.device,
    )
    ScaleB = torch.empty((n_pad, kg_pad), dtype=torch.uint8, device=W.device)
    if N and K:  # an empty weight launches no (zero-block) grid
        with torch.cuda.device(W.device):
            _run_compiled(
                build_mx_quant_preshuffle_weight(b_fp4, kn),
                ptr_arg(W),
                ptr_arg(B),
                ptr_arg(ScaleB),
                N,
                K,
                n_pad // 32,
                kg_pad // 8,
                current_stream_arg(W.device),
            )
    return B, ScaleB.view(dtypes.fp8_e8m0)


def quant_prepare_a8w4_weight(W: Tensor, layout: str = "nt") -> tuple[Tensor, Tensor]:
    """gemm_a8w4_mxfp8's B and ScaleB from a bf16 weight in one gfx950 FlyDSL pass,
    for weights re-prepared every training step: byte for byte
    ``prepare_a8w4_weight(*per_1x32_mx_quant_hip(W_nk, quant_dtype=fp4x2), "nt")``,
    with W_nk the logical [N, K] weight. ``layout`` ``nt`` / ``tt`` takes W as
    [N, K], ``nn`` / ``tn`` as [K, N] (read in place, no transposed copy).
    N % 16 == 0 and K % 64 == 0; the GEMM itself also needs N % 32 and K % 128."""
    return _quant_prepare_weight(W, layout, True)


def quant_prepare_a4w8_weight(W: Tensor, layout: str = "nt") -> tuple[Tensor, Tensor]:
    """``quant_prepare_a8w4_weight`` for gemm_a4w8_mxfp8's fp8 weight: byte for byte
    ``prepare_a4w8_weight(*per_group_quant_hip(W_nk, quant_dtype=fp8, group_size=32,
    scale_type=fp8_e8m0), "nt")``."""
    return _quant_prepare_weight(W, layout, False)


def _check_operand_dtypes(tag, A, B, ScaleA, ScaleB, a_fp4):
    """The gfx950 kernels read raw bytes: an operand of another dtype (an int8 A,
    say) would be read as fp8 / fp4 codes without an error."""
    a_ok, b_ok = (_FP4_PACKED, _FP8_E4M3) if a_fp4 else (_FP8_E4M3, _FP4_PACKED)
    if (
        A.dtype in a_ok
        and B.dtype in b_ok
        and ScaleA.dtype in _E8M0
        and ScaleB.dtype in _E8M0
    ):
        return
    fp8, fp4 = "fp8 e4m3fn", "fp4 packed two a byte (uint8 / float4_e2m1fn_x2)"
    e8m0 = "e8m0 (float8_e8m0fnu / uint8)"
    for name, t, ok, want in (
        ("A", A, a_ok, fp4 if a_fp4 else fp8),
        ("B", B, b_ok, fp8 if a_fp4 else fp4),
        ("ScaleA", ScaleA, _E8M0, e8m0),
        ("ScaleB", ScaleB, _E8M0, e8m0),
    ):
        if t.dtype not in ok:
            raise ValueError(f"gfx950 {tag} GEMM: {name} must be {want}, got {t.dtype}")


@functools.cache
def _mxscale_kernels():
    from .flydsl import mxscale_preshuffle_kernels

    return mxscale_preshuffle_kernels


@functools.cache
def _plain_kernels():
    from .flydsl import mxscale_plain_kernels

    return mxscale_plain_kernels


def _check_plain_flags(tag, a_scale_preshuffled, splitk):
    """The flags a plain B (b_preshuffled=False) takes, checked before any shape
    answer, an empty one included."""
    if a_scale_preshuffled:
        # Whether passed or left at its default, a True flag names a
        # shuffle_scale'd ScaleA, which this path does not read.
        raise ValueError(
            f"gfx950 {tag} GEMM: a plain B (b_preshuffled=False) reads a plain "
            f"[M, K/32] ScaleA: pass a_scale_preshuffled=False"
        )
    if splitk not in (None, 1):
        raise NotImplementedError(
            f"gfx950 {tag} GEMM: a plain B runs one split, got splitk={splitk}"
        )


def _gemm_mxscale_plain_gfx950(
    tag,
    A,
    B,
    ScaleA,
    ScaleB,
    out,
    dtype,
    kernelName,
    splitk,
    layout,
    a_scale_preshuffled,
):
    """gfx950 with ``b_preshuffled=False``: the FlyDSL GEMM on plain quantized
    operands (A and B in the layout's orientation as a quantizer writes them) and
    plain [M, K/32] / [N, K/32] e8m0 scales, read in place."""
    _check_plain_flags(tag, a_scale_preshuffled, splitk)
    return _plain_kernels().run_plain_gemm_gfx950(
        tag, A, B, ScaleA, ScaleB, out, layout, kernelName, dtype=dtype
    )


def _gemm_mxscale_gfx950(
    tag,
    A,
    B,
    ScaleA,
    ScaleB,
    out,
    dtype,
    kernelName,
    splitk,
    layout,
    a_scale_preshuffled,
    M,
    K,
):
    """gfx950: the FlyDSL a8w4 / a4w8 mxpsh GEMM into ``Y``. A comes in the
    layout's orientation and is transposed to [M, K] for a ``t`` layout; B is
    the prepare_*_weight output; ScaleA is shuffle_scale's [M, K/32] e8m0, or
    the plain one shuffle_scale'd here when not ``a_scale_preshuffled``. The
    split count is the kernelName's ``_sk``: an explicit ``splitk`` must agree
    with an explicit kernelName and selects the tuned row / heuristic tile
    otherwise. (M, K) are the logical A's. Every check runs before A or ScaleA is
    converted or the output allocated, on A's GPU, whichever GPU is current."""
    mk = _mxscale_kernels()
    a_fp4 = tag == "a4w8"
    mk.check_same_gpu(tag, A, B=B, ScaleA=ScaleA, ScaleB=ScaleB, out=out)
    _check_operand_dtypes(tag, A, B, ScaleA, ScaleB, a_fp4)
    N = B.shape[0]
    mk.check_operand_extent(tag, M, N, K, a_fp4)
    shuffled_b = ((N + 255) // 256 * 256, (K + 255) // 256 * 8)
    if ScaleB.shape != shuffled_b:
        raise ValueError(
            f"gfx950 {tag} GEMM: ScaleB is prepare_{tag}_weight's shuffle_scale "
            f"{shuffled_b}, got {tuple(ScaleB.shape)}"
        )
    splitk = None if splitk is None else int(splitk)
    with torch.cuda.device(A.device):
        return _gemm_mxscale_gfx950_run(
            tag,
            mk,
            A,
            B,
            ScaleA,
            ScaleB,
            out,
            dtype,
            kernelName,
            splitk,
            layout,
            a_scale_preshuffled,
            M,
            N,
            K,
        )


def _gemm_mxscale_gfx950_run(
    tag,
    mk,
    A,
    B,
    ScaleA,
    ScaleB,
    out,
    dtype,
    kernelName,
    splitk,
    layout,
    a_scale_preshuffled,
    M,
    N,
    K,
):
    a_fp4 = tag == "a4w8"
    if a_scale_preshuffled:
        # shuffle_scale pads rows to 256 and K/32 to 8: a plain [M, K/32] ScaleA
        # has this shape only when M % 256 == 0 and K % 256 == 0.
        shuffled = ((M + 255) // 256 * 256, (K + 255) // 256 * 8)
        if ScaleA.shape != shuffled:
            raise ValueError(
                f"gfx950 {tag} GEMM: a preshuffled ScaleA is shuffle_scale's "
                f"{shuffled}, got {tuple(ScaleA.shape)}; pass a plain [M, K/32] "
                f"ScaleA with a_scale_preshuffled=False"
            )
    elif tuple(ScaleA.shape) != (M, K // 32):
        raise ValueError(
            f"gfx950 {tag} GEMM: a plain ScaleA must be [M, K/32] = "
            f"{(M, K // 32)}, got {tuple(ScaleA.shape)}"
        )
    launch_params = mk.a4w8_launch_params if a_fp4 else mk.a8w4_launch_params
    run = mk.run_gemm_a4w8_gfx950 if a_fp4 else mk.run_gemm_a8w4_gfx950
    if not kernelName:
        kernelName = _mxscale_kernel_name_gfx950(tag, M, N, K, splitk)
        if kernelName is None:
            raise NotImplementedError(
                f"gfx950 {tag} GEMM: no FlyDSL tile for M={M}, N={N}, K={K}"
                f"{'' if splitk is None else f', splitk={splitk}'}"
            )
    params = launch_params(kernelName, M, N, K)
    if params is not None and splitk is not None and splitk != params[-1]:
        raise ValueError(
            f"gfx950 {tag} GEMM: splitk={splitk} disagrees with {kernelName!r}"
        )
    if params is None:
        raise ValueError(
            f"gfx950 {tag} GEMM: {kernelName!r} is not an {tag} mxpsh kernel that can "
            f"launch M={M}, N={N}, K={K} (a malformed name, another combo, or a tile, "
            f"split or launch grid the shape does not allow)"
        )
    if layout[0] == "t":
        A = _a_mk(A, layout, a_fp4)
    if not a_scale_preshuffled:
        from .shuffle import shuffle_scale

        ScaleA = shuffle_scale(ScaleA.view(dtypes.fp8_e8m0))
    Y = torch.empty((M, N), dtype=dtype, device=A.device) if out is None else out
    return run(A, B, ScaleA, ScaleB, Y, kernelName)


def _gemm_a8w4_mxfp8_new_fake(
    A: Tensor,
    B: Tensor,
    ScaleA: Tensor,
    ScaleB: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    a_preshuffle: bool | None = None,
    kernelName: str = "",
    splitk: int | None = None,
    layout: str = "nt",
    a_scale_preshuffled: bool = True,
    b_preshuffled: bool = True,
) -> Tensor:
    M = A.shape[0] if layout[0] == "n" else A.shape[1]
    N = B.shape[0] if b_preshuffled or layout[1] == "t" else 2 * B.shape[1]
    return torch.empty((M, N), dtype=dtype, device=A.device)


# The custom ops behind the public wrappers: one returns a new tensor, the other
# writes into ``out`` and returns None. A registered op returning its mutated
# argument would lose the alias under torch.compile (the compiled graph returns
# a copy), so the wrapper returns the caller's ``out`` itself.
# Registered as torch.ops.aiter.gemm_a8w4_mxfp8, the op's name and leading
# arguments before this PR; the public function below takes the module name.
@mxfp8_compile_guard(mutates_args=[], gen_fake=_gemm_a8w4_mxfp8_new_fake)
def gemm_a8w4_mxfp8(
    A: Tensor,
    B: Tensor,
    ScaleA: Tensor,
    ScaleB: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    a_preshuffle: bool | None = None,
    kernelName: str = "",
    splitk: int | None = None,
    layout: str = "nt",
    a_scale_preshuffled: bool = True,
    b_preshuffled: bool = True,
) -> Tensor:
    return _gemm_a8w4_impl(
        A,
        B,
        ScaleA,
        ScaleB,
        dtype,
        a_preshuffle,
        kernelName,
        splitk,
        None,
        layout,
        a_scale_preshuffled,
        b_preshuffled,
    )


_gemm_a8w4_mxfp8_new = gemm_a8w4_mxfp8


@mxfp8_compile_guard(mutates_args=["out"], gen_fake=lambda *args, **kwargs: None)
def _gemm_a8w4_mxfp8_out(
    A: Tensor,
    B: Tensor,
    ScaleA: Tensor,
    ScaleB: Tensor,
    out: Tensor,
    a_preshuffle: bool | None = None,
    kernelName: str = "",
    splitk: int | None = None,
    layout: str = "nt",
    a_scale_preshuffled: bool = True,
    b_preshuffled: bool = True,
) -> None:
    _gemm_a8w4_impl(
        A,
        B,
        ScaleA,
        ScaleB,
        out.dtype,
        a_preshuffle,
        kernelName,
        splitk,
        out,
        layout,
        a_scale_preshuffled,
        b_preshuffled,
    )


def gemm_a8w4_mxfp8(
    A: Tensor,  # A:[M, K]   mxfp8 e4m3
    B: Tensor,  # B:[N, K/2] mxfp4 e2m1
    ScaleA: Tensor,  # ScaleA:[M, K/32] e8m0
    ScaleB: Tensor,  # ScaleB:[N, K/32] e8m0
    dtype: torch.dtype = dtypes.bf16,
    a_preshuffle: bool | None = None,
    kernelName: str = "",
    splitk: int | None = None,
    *,
    out: Tensor | None = None,
    layout: str = "nt",
    a_scale_preshuffled: bool = True,
    b_preshuffled: bool = True,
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
    picks it, else the FlyDSL heuristic. The split count is the kernelName's.
    An explicit ``splitk`` must agree with an explicit ``kernelName``; without
    one, tuned rows of another split count are skipped and the heuristic picks
    a tile of ``splitk`` splits, as gfx1250 skips CSV kernels incompatible with
    it. ``out``, ``layout``, ``a_scale_preshuffled`` and ``b_preshuffled`` are
    keyword-only.

    gfx950 also takes the DeepGEMM layouts (``layout``; the default ``nt`` is
    the above). The first letter is A's: ``t`` (``tn`` / ``tt``) passes A as [K,
    M]; it is transposed to [M, K] on every call, a copy of A that ``nt`` does
    not pay (measured +4-7 us on MI350X). The second letter is B's, ``n``
    (``nn`` / ``tn``) meaning B is [K, N]: B and ScaleB come from
    ``prepare_a8w4_weight(B, ScaleB, layout)`` at load, after which every layout
    runs the nt kernel at the nt cost.

    Two uses, two B forms. Inference (the default ``b_preshuffled=True``): B and
    ScaleB come from ``prepare_*_weight`` (or ``quant_prepare_*_weight``) once at
    load, the fastest path; its timings here, and the prepared-B layout cases of
    op_tests/test_gemm_a8w4_mxscale_preshuffle.py, exclude that preparation.
    Training (``b_preshuffled=False``, gfx950): A and B are the quantized operands
    of ``layout`` as a quantizer writes them (A [M, K] or [K, M], B [N, K] or [K,
    N], fp4 two codes a byte along the last dim) and the scales plain e8m0 [M,
    K/32] / [N, K/32], any strides (the transpose of a [K/32, rows] tensor
    included). A separate kernel reads them in place, a transposed operand
    through LDS transposing reads, so no call transposes, repacks or shuffles an
    operand or a scale: wgrad's B, the activation, changes every step. That path
    takes ``a_scale_preshuffled=False`` (a True flag, passed or default, is
    rejected rather than ignored), one split, N % 64 == 0, and a ``t`` layout's
    M % 16 (fp8 A) / M % 32 (fp4 A); its ``kernelName`` is a
    ``flydsl_mxplain_*`` name.

    ``a_scale_preshuffled`` defaults to True (ScaleA already shuffle_scale'd, as
    gfx1250's asm has always taken it), the opposite of the same-named argument
    of gemm_a8w8_mxfp8_bpreshuffle, whose default reads a plain scale. A plain
    [M, K/32] e8m0 ScaleA, as a quantizer writes it, needs
    ``a_scale_preshuffled=False``; it is then shuffle_scale'd on every call,
    measured +9-10 us a call on MI350X (e.g. 4.7 -> 13.4 us at 64x512x1024), so
    latency-bound callers should pass preshuffled scales. With True, gfx950
    takes only shuffle_scale's shape, [ceil(M/256)*256, ceil(K/256)*8], and
    rejects a plain scale; but when M % 256 == 0 and K % 256 == 0 the two
    layouts have the same shape and a plain scale would be read in the wrong
    order without an error, so callers should always pass the argument
    explicitly. ScaleA is [M, K/32] logically in every layout.

    gfx1250 (below) runs the ASM kernels into a bf16 output, ``layout="nt"``
    with preshuffled scales only. Select kernel and split count from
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
    if out is None:
        return _gemm_a8w4_mxfp8_new(
            A,
            B,
            ScaleA,
            ScaleB,
            dtype,
            a_preshuffle,
            kernelName,
            splitk,
            layout,
            a_scale_preshuffled,
            b_preshuffled,
        )
    _gemm_a8w4_mxfp8_out(
        A,
        B,
        _e8m0_bytes(ScaleA),
        _e8m0_bytes(ScaleB),
        out,
        a_preshuffle,
        kernelName,
        splitk,
        layout,
        a_scale_preshuffled,
        b_preshuffled,
    )
    return out


def _gemm_a8w4_impl(
    A,
    B,
    ScaleA,
    ScaleB,
    dtype,
    a_preshuffle,
    kernelName,
    splitk,
    out,
    layout,
    a_scale_preshuffled,
    b_preshuffled=True,
):
    require_gfx1250_asm("gemm_a8w4_mxfp8")
    _check_layout(layout)
    if not b_preshuffled:
        _check_plain_flags("a8w4", a_scale_preshuffled, splitk)
    M, K = _logical_mk(A, layout, False)
    N = B.shape[0] if b_preshuffled else _plain_kernels().logical_n(B, layout, True)
    if out is not None:
        _check_out(out, A, M, N, "a8w4 MXFP8xMXFP4 GEMM")
        dtype = out.dtype
    # gfx950 also writes fp16; gfx1250 narrows to bf16 below.
    if dtype not in (dtypes.bf16, dtypes.fp16):
        raise NotImplementedError(
            f"a8w4 MXFP8xMXFP4 GEMM: unsupported output dtype {dtype}"
        )
    if K % 128 != 0 or K <= 0:  # gfx1250: A (m/2,k/128) preshuffle; gfx950: 128-K steps
        raise NotImplementedError(
            f"a8w4 MXFP8xMXFP4 GEMM requires K > 0 and K%128==0, got K={K}"
        )
    if N % 16 != 0:  # B 16x16 preshuffle
        raise NotImplementedError(f"a8w4 MXFP8xMXFP4 GEMM requires N%16==0, got N={N}")
    if M == 0 or N == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup and the preshuffle guard below, which is moot for M=0. An empty
        # N likewise launches nothing.
        if dtype != dtypes.bf16 and get_gfx_runtime() != "gfx950":
            raise NotImplementedError(
                f"gfx1250 a8w4 MXFP8xMXFP4 GEMM: unsupported output dtype {dtype}"
            )
        return (
            out
            if out is not None
            else torch.empty((M, N), dtype=dtype, device=A.device)
        )
    if get_gfx_runtime() == "gfx950":
        _mxscale_kernels().check_mfma_tile_n("a8w4", N)
        if a_preshuffle:
            raise NotImplementedError(
                "gfx950 a8w4 MXFP8xMXFP4 GEMM reads a row-major A: pass a_preshuffle=False"
            )
        if not b_preshuffled:
            return _gemm_mxscale_plain_gfx950(
                "a8w4",
                A,
                B,
                ScaleA,
                ScaleB,
                out,
                dtype,
                kernelName,
                splitk,
                layout,
                a_scale_preshuffled,
            )
        return _gemm_mxscale_gfx950(
            "a8w4",
            A,
            B,
            ScaleA,
            ScaleB,
            out,
            dtype,
            kernelName,
            splitk,
            layout,
            a_scale_preshuffled,
            M,
            K,
        )
    if layout != "nt" or not a_scale_preshuffled or not b_preshuffled:
        raise NotImplementedError(
            "gfx1250 a8w4 MXFP8xMXFP4 GEMM: layout 'nt' with preshuffled scales "
            "and B only"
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


def _check_out(out, A, M, N, what):
    if tuple(out.shape) != (M, N) or not out.is_contiguous():
        raise ValueError(
            f"{what}: out must be a contiguous {(M, N)}, got "
            f"{tuple(out.shape)} stride {tuple(out.stride())}"
        )
    if out.device != A.device:
        raise ValueError(f"{what}: out is on {out.device}, A on {A.device}")


def _gemm_a4w8_mxfp8_new_fake(
    A: Tensor,
    B: Tensor,
    ScaleA: Tensor,
    ScaleB: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    kernelName: str = "",
    splitk: int | None = None,
    layout: str = "nt",
    a_scale_preshuffled: bool = True,
    b_preshuffled: bool = True,
) -> Tensor:
    M = A.shape[0] if layout[0] == "n" else 2 * A.shape[1]
    N = B.shape[0] if b_preshuffled or layout[1] == "t" else B.shape[1]
    return torch.empty((M, N), dtype=dtype, device=A.device)


@mxfp8_compile_guard(mutates_args=[], gen_fake=_gemm_a4w8_mxfp8_new_fake)
def _gemm_a4w8_mxfp8_new(
    A: Tensor,
    B: Tensor,
    ScaleA: Tensor,
    ScaleB: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    kernelName: str = "",
    splitk: int | None = None,
    layout: str = "nt",
    a_scale_preshuffled: bool = True,
    b_preshuffled: bool = True,
) -> Tensor:
    return _gemm_a4w8_impl(
        A,
        B,
        ScaleA,
        ScaleB,
        dtype,
        kernelName,
        splitk,
        None,
        layout,
        a_scale_preshuffled,
        b_preshuffled,
    )


@mxfp8_compile_guard(mutates_args=["out"], gen_fake=lambda *args, **kwargs: None)
def _gemm_a4w8_mxfp8_out(
    A: Tensor,
    B: Tensor,
    ScaleA: Tensor,
    ScaleB: Tensor,
    out: Tensor,
    kernelName: str = "",
    splitk: int | None = None,
    layout: str = "nt",
    a_scale_preshuffled: bool = True,
    b_preshuffled: bool = True,
) -> None:
    _gemm_a4w8_impl(
        A,
        B,
        ScaleA,
        ScaleB,
        out.dtype,
        kernelName,
        splitk,
        out,
        layout,
        a_scale_preshuffled,
        b_preshuffled,
    )


def gemm_a4w8_mxfp8(
    A: Tensor,  # A:[M, K/2] mxfp4 e2m1 (layout "t*": [K, M/2], packed along M)
    B: Tensor,  # B:[N, K]   mxfp8 e4m3, prepare_a4w8_weight's
    ScaleA: Tensor,  # ScaleA:[M, K/32] e8m0
    ScaleB: Tensor,  # ScaleB:[N, K/32] e8m0, prepare_a4w8_weight's
    dtype: torch.dtype = dtypes.bf16,
    *,
    kernelName: str = "",
    splitk: int | None = None,
    out: Tensor | None = None,
    layout: str = "nt",
    a_scale_preshuffled: bool = True,
    b_preshuffled: bool = True,
) -> Tensor:
    """MXFP4 (activation) x MXFP8 (weight) GEMM (a4w8), gfx950 only: D[M,N] = A @
    B^T with e8m0 block scales, the FlyDSL mxscale preshuffle GEMM on an fp4 A and
    an fp8 B. Everything else is gemm_a8w4_mxfp8's gfx950 path: ``layout``,
    ``a_scale_preshuffled``, ``out`` / ``dtype``, N % 32 == 0, and a
    ``flydsl_mxpsh_*_F4_F8_*`` ``kernelName`` or the gfx950 row of the table
    AITER_CONFIG_GEMM_A4W8_MXSCALE_BPRESHUFFLE names (none ships yet), else the
    FlyDSL heuristic. A ``t``
    layout's A is [K, M/2], two codes a byte along M (low nibble first); it is
    repacked along K on every call, measured +21-24 us a call on MI350X (e.g.
    4.4 -> 25.7 us at 64x512x1024): latency-bound callers should pass a K-major
    A (``nt`` / ``nn``). B and ScaleB come from ``prepare_a4w8_weight`` at
    load. Arguments after ``dtype`` are keyword-only. ``splitk`` and
    ``a_scale_preshuffled`` behave as gemm_a8w4_mxfp8's on gfx950: in particular
    ``a_scale_preshuffled`` defaults to True, the opposite of
    gemm_a8w8_mxfp8_bpreshuffle, and should always be passed explicitly.
    ``b_preshuffled=False`` reads plain quantized operands and scales in place, as
    gemm_a8w4_mxfp8's does: A's repack above and prepare_a4w8_weight then fall
    away."""
    if out is None:
        return _gemm_a4w8_mxfp8_new(
            A,
            B,
            ScaleA,
            ScaleB,
            dtype,
            kernelName,
            splitk,
            layout,
            a_scale_preshuffled,
            b_preshuffled,
        )
    _gemm_a4w8_mxfp8_out(
        A,
        B,
        _e8m0_bytes(ScaleA),
        _e8m0_bytes(ScaleB),
        out,
        kernelName,
        splitk,
        layout,
        a_scale_preshuffled,
        b_preshuffled,
    )
    return out


def _gemm_a4w8_impl(
    A,
    B,
    ScaleA,
    ScaleB,
    dtype,
    kernelName,
    splitk,
    out,
    layout,
    a_scale_preshuffled,
    b_preshuffled=True,
):
    _check_layout(layout)
    if not b_preshuffled:
        _check_plain_flags("a4w8", a_scale_preshuffled, splitk)
    M, K = _logical_mk(A, layout, True)
    N = B.shape[0] if b_preshuffled else _plain_kernels().logical_n(B, layout, False)
    if out is not None:
        _check_out(out, A, M, N, "a4w8 MXFP4xMXFP8 GEMM")
        dtype = out.dtype
    if dtype not in (dtypes.bf16, dtypes.fp16):
        raise NotImplementedError(
            f"a4w8 MXFP4xMXFP8 GEMM: unsupported output dtype {dtype}"
        )
    if K % 128 != 0 or K <= 0:
        raise NotImplementedError(
            f"a4w8 MXFP4xMXFP8 GEMM requires K > 0 and K%128==0, got K={K}"
        )
    _mxscale_kernels().check_mfma_tile_n("a4w8", N)
    if M == 0 or N == 0:
        return (
            out
            if out is not None
            else torch.empty((M, N), dtype=dtype, device=A.device)
        )
    gfx = get_gfx_runtime()
    if gfx != "gfx950":
        raise NotImplementedError(
            f"a4w8 MXFP4xMXFP8 GEMM runs on gfx950 only, got {gfx}"
        )
    if not b_preshuffled:
        return _gemm_mxscale_plain_gfx950(
            "a4w8",
            A,
            B,
            ScaleA,
            ScaleB,
            out,
            dtype,
            kernelName,
            splitk,
            layout,
            a_scale_preshuffled,
        )
    return _gemm_mxscale_gfx950(
        "a4w8",
        A,
        B,
        ScaleA,
        ScaleB,
        out,
        dtype,
        kernelName,
        splitk,
        layout,
        a_scale_preshuffled,
        M,
        K,
    )
