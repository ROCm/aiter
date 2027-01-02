# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""W4A16 MoE for gfx11 (RDNA3 / RDNA3.5) on the FlyDSL WMMA kernels in
``kernels/moe_w4a16_rdna.py``.

``aiter.fused_moe`` runs it on gfx11 for symmetric int4 (``dtypes.i4x2``)
weights packed by ``aiter.ops.shuffle.shuffle_weight_a16wi4_gfx11``, through
``fused_moe_a16wi4_gfx11``. The kernels themselves take int4 with a group size
that is a multiple of 16, with or without zero points, packed by
``pack_w4a16_weights``. Activations are bfloat16 or float16.
"""

import functools
import os

import torch

from aiter.jit.utils.chip_info import (
    get_gfx_runtime,
    get_gfx_runtime_for_device,
    is_gfx11,
)
from aiter.ops.flydsl.kernels.moe_w4a16_rdna import (
    A16WI4_GFX11_LAYOUT,
    BLOCK_M,
    MAX_REDUCE_ROWS,
    ROW_PATH_MAX_TOKENS,
    TILE_N,
    TOPK_SUM_COLS,
    _build_gemm,
    _build_gemm_reduce,
    _build_gemm_row,
    _build_topk_sum,
    _check_coef,
    _check_w,
    _expert_stride_dwords,
    _require,
    _tile_stride,
    _w_tile_dwords,
    gate_up_tile_order,
    lds_capacity_bytes,
    pack_w4a16_weights,
    pad_expert_stride,
    reduce_lds_bytes,
    row_lds_bytes,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

__all__ = [
    "BLOCK_M",
    "MAX_REDUCE_ROWS",
    "ROW_PATH_MAX_TOKENS",
    "TILE_N",
    "flydsl_rdna_moe_gemm",
    "flydsl_rdna_moe_gemm_reduce",
    "flydsl_rdna_moe_supported",
    "fused_moe_a16wi4_gfx11",
    "gate_up_tile_order",
    "moe_align_block_size_rows",
    "pack_w4a16_weights",
    "pad_expert_stride",
    "topk_weighted_sum",
]


def _target_arch() -> str:
    """FlyDSL's compile target, which also sizes the LDS budget."""
    from flydsl.runtime.device import get_rocm_arch

    return get_rocm_arch()


def _arches(device: torch.device | None = None) -> tuple[str, str]:
    """(arch of ``device`` or the current device, FlyDSL target), "unknown"
    without a GPU or target; errors of an existing device propagate. In the
    entry points the current device is that of the inputs."""
    gfx = target = "unknown"
    if os.getenv("AITER_AOT_REPLAY") == "1":  # no GPU, GPU_ARCHS stands in
        try:
            gfx = get_gfx_runtime()
        except (RuntimeError, KeyError):
            pass
    elif torch.version.hip is not None and torch.cuda.is_available():
        gfx = get_gfx_runtime_for_device(device)
    try:
        target = _target_arch()
    except RuntimeError:  # no GPU found and no FLYDSL_GPU_ARCH
        pass
    return gfx, target


def flydsl_rdna_moe_supported() -> bool:
    """The current device is supported and FlyDSL compiles for its arch (not
    so with another GPU first in the system or an override such as
    FLYDSL_GPU_ARCH). Queries the device, so it initializes the GPU runtime."""
    gfx, target = _arches()
    return is_gfx11(gfx) and target == gfx


# Buffer offsets are 32-bit, so a tensor must span less than this.
_MAX_SPAN_BYTES = 2**31


# Arch of each GPU index that passed _check_arch, which a call then need not
# query again.
_ARCH_OK: dict = {}


def _check_arch(device: torch.device | None = None) -> str:
    """The arch of GPU ``device`` (otherwise: of the current device), after
    checking it. Cached for a given GPU."""
    index = device.index if device is not None and device.type == "cuda" else None
    gfx = _ARCH_OK.get(index)
    if gfx is not None:
        return gfx
    gfx, target = _arches(None if index is None else device)
    if not is_gfx11(gfx) or target != gfx:
        raise ValueError(
            "the RDNA FlyDSL MoE needs a gfx11 device and the same FlyDSL "
            f"target, not {gfx} / {target}"
        )
    if index is not None:
        _ARCH_OK[index] = gfx
    return gfx


def _check_act(out: torch.Tensor, x: torch.Tensor) -> None:
    """The kernels store the activation dtype without a conversion and read
    ``x`` in 16 B vectors."""
    _require(x.dtype in (torch.bfloat16, torch.float16), "bf16 or fp16 activations")
    _require(out.dtype == x.dtype, "output dtype must match the activations")
    _require(x.data_ptr() % 16 == 0, "x must be 16 B aligned")


def _check_dense(device: torch.device, *tensors) -> None:
    """The kernels index raw data pointers: contiguous tensors on one GPU."""
    _require(device.type == "cuda", "tensors must be on the GPU")
    for t in tensors:
        if t.device != device or not t.is_contiguous() or t.nbytes >= _MAX_SPAN_BYTES:
            _require(t.device == device, "tensors must be on one device")
            _require(t.is_contiguous(), "tensors must be contiguous")
            _require(False, "tensor too large")


def _check_packed(
    device: torch.device,
    w: torch.Tensor,
    coef: torch.Tensor,
    K: int,
    n_cols: int,
    group: int,
    pairs: bool,
) -> None:
    """``w`` / ``coef`` packed for ``[E, n_cols, K]`` weights: ``[E, tiles,
    tile stride]``, dense within an expert, on ``device``. Weights are read in
    16 B vectors, coefficients in halves or dwords."""
    _check_shape(K, n_cols, group)
    _check_w(w, K)
    _check_coef(coef, K, group, pairs)
    _require(w.size(1) * TILE_N == n_cols, "packed weights do not match the width")
    _require(coef.shape[:2] == w.shape[:2], "weights and coefficients do not match")
    for t, align in ((w, 16), (coef, 4)):
        _require(t.device == device, "tensors must be on one device")
        _require(
            t.dim() == 3 and t.stride(2) == 1 and t.stride(1) == t.size(2),
            "packed layout",
        )
        _require(t.stride(0) >= t.size(1) * t.size(2), "packed layout")
        _require(
            t.stride(0) * t.element_size() % align == 0 and t.data_ptr() % align == 0,
            f"packed weights must be {align} B aligned",
        )
        span = t.size(0) * t.stride(0) * t.element_size()
        _require(span < _MAX_SPAN_BYTES, "packed weights too large")


# Weight checks passed, keyed by everything they depend on. The weights of a
# layer do not change between calls, so the MoE checks them once.
_PACKED_OK: dict = {}


def _packed_key(t: torch.Tensor) -> tuple:
    return (t.data_ptr(), t.shape, t.stride(), t.dtype)


def _check_packed_cached(device, w, coef, K, n_cols, group, pairs) -> tuple:
    """Check once per layer; returns the byte ranges of ``w`` and ``coef``."""
    key = (device, *_packed_key(w), *_packed_key(coef), K, n_cols, group, pairs)
    ranges = _PACKED_OK.get(key)
    if ranges is None:
        _check_packed(device, w, coef, K, n_cols, group, pairs)
        if len(_PACKED_OK) >= 4096:
            _PACKED_OK.clear()
        ranges = _PACKED_OK[key] = (_byte_range(w), _byte_range(coef))
    return ranges


def _check_route(*tensors) -> None:
    for t in tensors:
        _require(t.dtype == torch.int32, "routing tensors must be int32")


def _check_shape(K: int, N: int, group: int) -> None:
    _require(
        group > 0 and group % 16 == 0 and K % group == 0 and N % TILE_N == 0,
        "group size a multiple of 16 dividing K, N a multiple of 64",
    )


def _overlaps(a: torch.Tensor, b: torch.Tensor, b_bytes: int) -> bool:
    a0, b0 = a.data_ptr(), b.data_ptr()
    return a0 < b0 + b_bytes and b0 < a0 + a.numel() * a.element_size()


def _byte_range(t: torch.Tensor) -> tuple[int, int]:
    """``[first, last + 1)`` bytes a strided tensor addresses."""
    if t.numel() == 0:
        return (t.data_ptr(), t.data_ptr())
    last = sum((n - 1) * st for n, st in zip(t.shape, t.stride()))
    return (t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size())


def _dense_range(t: torch.Tensor) -> tuple[int, int]:
    """``_byte_range`` of a contiguous tensor."""
    p = t.data_ptr()
    return (p, p + t.numel() * t.element_size())


def _check_disjoint(written, read) -> None:
    """A kernel writing ``written`` byte ranges while reading ``read`` ones
    races if they overlap."""
    for w0, w1 in written:
        for r0, r1 in read:
            if w0 < r1 and r0 < w1:
                raise ValueError("outputs must not overlap the inputs")


def _check_out(out: torch.Tensor, *inputs) -> None:
    _check_disjoint(
        [_byte_range(out)], [_byte_range(t) for t in inputs if t is not None]
    )


def _on_input_device(fn):
    """Run ``fn`` with the device of its first tensor argument current: FlyDSL
    and the aiter alignment op launch on the current device."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        tensors = (a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor))
        t = next(tensors, None)
        if t is None or not t.is_cuda or t.get_device() == torch.cuda.current_device():
            return fn(*args, **kwargs)
        with torch.cuda.device(t.device):
            return fn(*args, **kwargs)

    return wrapper


def _launch(launch, *args) -> None:
    """Run a ``@flyc.jit`` launcher through a compiled handle cached per
    device and tensor dtype, rank and unit-stride axis. The kernels read only
    the data pointers of their tensors."""
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    key = (tensors[0].device,) + tuple(
        (t.dtype, t.dim(), t.stride(-1) == 1) for t in tensors
    )
    stream = current_stream_arg(tensors[0].device)
    _run_compiled(launch, *args, stream, specialization_key=key)


# The functions with a leading underscore launch without checks; the public
# ones validate their arguments first.


def _align(topk_ids, block_size, num_experts):
    from aiter.ops.moe_op import moe_align_block_size

    numel = topk_ids.numel()
    max_blocks = -(-(numel + num_experts * (block_size - 1)) // block_size)
    device = topk_ids.device
    sorted_ids = torch.full(
        (max_blocks * block_size,), numel, dtype=torch.int32, device=device
    )
    expert_ids = torch.full((max_blocks,), -1, dtype=torch.int32, device=device)
    token_nums = torch.empty((max_blocks,), dtype=torch.int32, device=device)
    num_valid = torch.empty((1,), dtype=torch.int32, device=device)
    moe_align_block_size(
        topk_ids, num_experts, block_size, sorted_ids, expert_ids, token_nums, num_valid
    )
    return sorted_ids, expert_ids, num_valid


@_on_input_device
def moe_align_block_size_rows(
    topk_ids: torch.Tensor, block_size: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group the routed rows ``r = token * top_k + k`` by expert into blocks of
    ``block_size`` rows: ``(sorted_ids, expert_ids, num_valid)``.

    Padding rows hold ``topk_ids.numel()`` and blocks past the last expert
    hold expert -1. ``topk_ids`` must be int32 in ``[0, num_experts)``: the
    alignment kernel indexes per-expert arrays with them (not checked, as that
    would need a device sync).
    """
    _require(topk_ids.is_cuda and topk_ids.is_contiguous(), "contiguous GPU ids")
    _require(topk_ids.dtype == torch.int32, "routing tensors must be int32")
    # One thread per expert in a single workgroup.
    _require(0 < num_experts <= 1024, "num_experts must be in 1..1024")
    _require(block_size > 0, "block_size must be positive")
    return _align(topk_ids, block_size, num_experts)


def _gemm_reduce(out, x, w, coef, expert_ids, weights, group_size, coef_pairs):
    n_tokens, top_k = weights.shape
    if n_tokens == 0:
        return
    launch = _build_gemm_reduce(
        x.shape[1],
        out.shape[1],
        group_size,
        top_k,
        _expert_stride_dwords(w),
        _expert_stride_dwords(coef),
        coef_pairs,
        x.dtype == torch.float16,
    )
    _launch(launch, out, x, w, coef, expert_ids, weights, n_tokens, 32)


@_on_input_device
def flydsl_rdna_moe_gemm_reduce(
    out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    coef: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    group_size: int,
    coef_pairs: bool | None = None,
) -> None:
    """GEMM2 with the top-k sum: ``out[t] = sum_e weights[t, e] *
    W[expert_ids[t * top_k + e]] @ x[t * top_k + e]``.

    ``weights`` is float32 ``[tokens, top_k]`` with at most
    ``MAX_REDUCE_ROWS`` experts per token. Routes with expert id -1 get
    weight 0, so their ``x`` rows must be finite. ``coef_pairs`` (required)
    is whether the weights were packed with zero points.
    """
    _check_arch()
    _require(coef_pairs is not None, "coef_pairs is required")
    _require(out.dim() == 2 and x.dim() == 2, "out and x must be 2-D")
    _check_dense(out.device, out, x, expert_ids, weights)
    _check_packed(out.device, w, coef, x.shape[1], out.size(1), group_size, coef_pairs)
    _check_route(expert_ids)
    _check_act(out, x)
    _require(weights.dtype == torch.float32, "top-k weights must be float32")
    n_tokens = weights.size(0)
    _require(out.size(0) == n_tokens, "one output row per token")
    _require(x.size(0) == expert_ids.numel() == weights.numel(), "routed rows")
    _check_out(out, x, w, coef, expert_ids, weights)
    _gemm_reduce(out, x, w, coef, expert_ids, weights, group_size, coef_pairs)


def _gemm(
    out,
    x,
    w,
    coef,
    sorted_ids,
    expert_ids,
    num_valid,
    x_row_div,
    group_size,
    silu_mul,
    coef_pairs,
):
    n_rows, N = out.shape
    if n_rows == 0:
        return
    if silu_mul:
        N *= 2
    build_args = (
        x.shape[1],
        N,
        x_row_div,
        group_size,
        silu_mul,
        _expert_stride_dwords(w),
        _expert_stride_dwords(coef),
        coef_pairs,
        x.dtype == torch.float16,
    )
    if sorted_ids is None:
        launch = _build_gemm_row(*build_args)
        _launch(launch, out, x, w, coef, expert_ids, expert_ids.numel())
        return
    launch = _build_gemm(*build_args)
    _launch(
        launch,
        out,
        x,
        w,
        coef,
        sorted_ids,
        expert_ids,
        num_valid,
        n_rows,
        expert_ids.numel(),
    )


@_on_input_device
def flydsl_rdna_moe_gemm(
    out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    coef: torch.Tensor,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_valid: torch.Tensor | None,
    x_row_div: int,
    group_size: int,
    silu_mul: bool = False,
    coef_pairs: bool | None = None,
) -> None:
    """Run ``out[r] = W[expert(r)] @ x[r // x_row_div]`` for all routed rows.

    ``sorted_ids`` / ``expert_ids`` / ``num_valid`` come from
    ``moe_align_block_size`` with block size ``BLOCK_M`` over exactly
    ``out.size(0)`` routed rows: padding rows hold that count, and rows at or
    above ``out.size(0)`` are not computed; negative rows are invalid (not
    checkable here). When ``sorted_ids`` is None, ``expert_ids[r]`` is the
    expert of row ``r`` and no grouping is needed; this is the cheap routing
    for a few rows with distinct experts.

    With ``silu_mul`` the weights are in ``gate_up_tile_order`` and ``out``
    receives ``silu(gate) * up``, half as many columns as the weights have.
    ``coef_pairs`` (required) is whether the weights were packed with zero
    points.
    """
    _check_arch()
    _require(coef_pairs is not None, "coef_pairs is required")
    route = [t for t in (sorted_ids, expert_ids, num_valid) if t is not None]
    _require(out.dim() == 2 and x.dim() == 2, "out and x must be 2-D")
    _check_dense(out.device, out, x, *route)
    n_rows, N = out.shape
    if silu_mul:
        N *= 2
    _check_packed(out.device, w, coef, x.shape[1], N, group_size, coef_pairs)
    _check_route(*route)
    _check_act(out, x)
    _require(x_row_div >= 1, "x_row_div must be positive")
    _require(-(-n_rows // x_row_div) <= x.size(0), "x has too few rows")
    if sorted_ids is None:
        _require(expert_ids.numel() == n_rows, "one expert id per row")
    else:
        _require(sorted_ids.numel() == expert_ids.numel() * BLOCK_M, "sorted ids")
        _require(num_valid is not None and num_valid.numel() >= 1, "num_valid")
    _check_out(out, x, w, coef, sorted_ids, expert_ids, num_valid)
    _gemm(
        out,
        x,
        w,
        coef,
        sorted_ids,
        expert_ids,
        num_valid,
        x_row_div,
        group_size,
        silu_mul,
        coef_pairs,
    )


def _topk_sum(out, rows, topk_weights, topk_ids):
    M, top_k = topk_weights.shape
    if M == 0:
        return
    K = out.size(1)
    weights = topk_weights.float().contiguous()
    launch = _build_topk_sum(top_k, out.dtype == torch.float16, topk_ids is not None)
    _launch(
        launch,
        out,
        rows,
        weights,
        weights if topk_ids is None else topk_ids,
        K,
        out.stride(0),
        rows.stride(0),
        -(-K // TOPK_SUM_COLS),
        M,
    )


@_on_input_device
def topk_weighted_sum(
    out: torch.Tensor,
    rows: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor | None = None,
) -> None:
    """``out[t] = sum_k topk_weights[t, k] * rows[t * top_k + k]``, in f32.
    With ``topk_ids`` (int32), routes with a negative id are left out, even if
    their row or weight is not finite. ``out`` and ``rows`` are bf16 or fp16
    with 16 B aligned rows of a multiple of 8 elements."""
    _check_arch()
    _require(
        out.dim() == rows.dim() == topk_weights.dim() == 2,
        "out, rows and topk_weights must be 2-D",
    )
    M, top_k = topk_weights.shape
    _require(
        rows.stride(1) == 1 and out.stride(1) == 1,
        "rows and out need unit column stride",
    )
    _require(
        out.is_cuda
        and rows.device == topk_weights.device == out.device
        and (topk_ids is None or topk_ids.device == out.device),
        "tensors must be on one GPU",
    )
    # Rows must not alias each other (an expanded out would race), and the
    # kernel's offsets are 32-bit.
    _require(
        (out.size(0) <= 1 or out.stride(0) >= out.size(1))
        and (rows.size(0) <= 1 or rows.stride(0) >= rows.size(1)),
        "rows and out need distinct rows",
    )
    _require(
        max(r1 - r0 for r0, r1 in (_byte_range(out), _byte_range(rows)))
        < _MAX_SPAN_BYTES,
        "tensor too large",
    )
    _require(out.size(0) == M, "one output row per token")
    _require(rows.size(0) == M * top_k and rows.size(1) >= out.size(1), "rows shape")
    _require(
        topk_ids is None or topk_ids.shape == topk_weights.shape, "top-k ids shape"
    )
    _check_act(out, rows)
    _require(
        topk_ids is None
        or (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()),
        "routing tensors must be int32",
    )
    # The kernel moves 8 elements (16 B) per lane.
    _require(
        out.size(1) >= 8
        and out.size(1) % 8 == 0
        and all(t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0 for t in (out, rows)),
        "rows of 16 B multiples, 16 B aligned",
    )
    _check_out(out, rows, topk_weights, topk_ids)
    _topk_sum(out, rows, topk_weights, topk_ids)


def _row_path_max_tokens(N: int, gfx: str | None = None) -> int:
    """Most tokens the row and fused-reduce kernels take before the grouped
    GEMM is faster. Measured on a gfx1150 Radeon 890M at 2.2 GHz (hidden
    2048/2816, top 8): the grouped GEMM wins from 4 tokens at intermediate
    sizes 704 and 768 (3-5% at 4 tokens, 2-10% at 5), while at 512 the row
    path stays 0-17% faster up to 5 tokens. Other sizes above 512 are
    assumed to follow 704/768."""
    if N > 512 and (gfx or _arches()[0]) == "gfx1150":
        return 3
    return ROW_PATH_MAX_TOKENS


def _moe_path(
    M: int, K: int, N: int, top_k: int, group_size: int, weights_dtype
) -> str:
    """Kernels ``_flydsl_rdna_moe`` runs: ``"reduce"`` (row GEMM1, GEMM2 with
    the top-k sum), ``"row"`` (row GEMMs, ``topk_weighted_sum``) or
    ``"grouped"``. The row and reduce kernels need their operands in LDS.
    Decided for the current device."""
    return _path(M, K, N, top_k, group_size, weights_dtype, _check_arch())


def _path(M, K, N, top_k, group_size, weights_dtype, gfx: str) -> str:
    lds = lds_capacity_bytes()
    if M > _row_path_max_tokens(N, gfx) or row_lds_bytes(K, group_size) > lds:
        return "grouped"
    if (
        top_k <= MAX_REDUCE_ROWS
        and weights_dtype == torch.float32
        and reduce_lds_bytes(N, top_k) <= lds
    ):
        return "reduce"
    return "row" if row_lds_bytes(N, group_size) <= lds else "grouped"


def _flydsl_rdna_moe(
    output: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    coef1: torch.Tensor,
    w2: torch.Tensor,
    coef2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    workspace: torch.Tensor,
    group_size: int,
    num_experts: int,
    N: int,
    activation=None,
    w1_pairs: bool | None = None,
    w2_pairs: bool | None = None,
) -> None:
    """``output[t] = sum_e topk_weights[t, e] * (W2[e] @ act(W1[e] @ x[t]))``.

    ``w1`` / ``w2`` and their coefficients are in the ``pack_w4a16_weights``
    layout. ``activation(out, gate_up)`` is applied between the GEMMs; when
    it is None, ``w1`` is in ``gate_up_tile_order`` and GEMM1 applies
    SiLU-and-multiply itself. ``N`` is the width of the activation output.
    Routes with expert id -1 contribute nothing; other ids must be below
    ``num_experts``. ``workspace`` holds the intermediates, ``M * top_k *
    (N + K)`` elements of the activation dtype, plus ``M * top_k * gate_up``
    with an ``activation``. ``w1_pairs`` /
    ``w2_pairs`` (required) are whether ``w1`` / ``w2`` were packed with zero
    points, and ``group_size`` must be the group they were packed with: the
    packed layouts of group g without and of group 2 g with zero points have the
    same size, and so can small K at different groups, so neither can be checked.
    ``output`` may alias ``x`` but neither may overlap the used workspace.
    """
    gfx = _check_arch(output.device)
    _require(w1_pairs is not None and w2_pairs is not None, "w1/w2_pairs required")
    silu_mul = activation is None
    _require(x.dim() == 2, "x must be [M, K]")
    _require(topk_ids.dim() == 2, "top-k ids [M, top_k]")
    _require(
        topk_ids.dtype in (torch.int32, torch.int64), "top-k ids must be int32 or int64"
    )
    _require(w1.dim() == 3 and w2.dim() == 3, "packed layout")
    M, K = x.shape
    top_k = topk_ids.size(1)
    gate_up = w1.size(1) * TILE_N
    rows = M * top_k
    widths = (gate_up, N, K)
    # GEMM1 output, activation output, GEMM2 output; fused SiLU writes the
    # activation output directly.
    sizes = [0 if silu_mul else rows * gate_up, rows * N, rows * K]
    # Everything is checked here, before GEMM1; the kernels are then launched
    # without the checks of the public GEMM functions.
    device = output.device
    _check_dense(device, output, x, topk_weights, topk_ids)
    _require(workspace.device == device, "tensors must be on one device")
    _require(workspace.is_contiguous(), "tensors must be contiguous")
    # The top-k sum moves 16 B per lane.
    _require(
        output.data_ptr() % 16 == 0 and workspace.data_ptr() % 16 == 0,
        "output and workspace must be 16 B aligned",
    )
    _check_act(output, x)
    _require(workspace.dtype == x.dtype, "workspace dtype must match the activations")
    _require(output.shape == x.shape, "output shape must match x")
    _require(topk_weights.shape == topk_ids.shape, "top-k weights and ids shape")
    _require(topk_ids.size(0) == M, "top-k ids [M, top_k]")
    _require(top_k >= 1, "top_k must be at least 1")
    _require(workspace.numel() >= sum(sizes), "workspace too small")
    _require(w1.size(0) == w2.size(0) == num_experts, "expert count")
    # The alignment op of the grouped path runs one thread per expert.
    _require(0 < num_experts <= 1024, "num_experts must be in 1..1024")
    _require(not silu_mul or gate_up == 2 * N, "fused SiLU needs gate_up = 2 N")
    ranges1 = _check_packed_cached(device, w1, coef1, K, gate_up, group_size, w1_pairs)
    ranges2 = _check_packed_cached(device, w2, coef2, N, K, group_size, w2_pairs)
    widest = rows * max(widths) * workspace.element_size()
    _require(widest < _MAX_SPAN_BYTES, "too many tokens for 32-bit offsets")
    used = sum(sizes) * workspace.element_size()
    _require(
        not _overlaps(output, workspace, used) and not _overlaps(x, workspace, used),
        "output and x must not overlap the used workspace",
    )
    # The kernels write output and the workspace while reading the weights
    # and the routing tensors. output may alias x: GEMM1 has read all of x
    # before anything writes output.
    ws0 = workspace.data_ptr()
    _check_disjoint(
        (_dense_range(output), (ws0, ws0 + used)),
        (*ranges1, *ranges2, _dense_range(topk_weights), _dense_range(topk_ids)),
    )
    if M == 0:
        return
    ids = topk_ids.to(torch.int32)
    path = _path(M, K, N, top_k, group_size, topk_weights.dtype, gfx)
    base = workspace.storage_offset()

    def carve(i):
        """Intermediate i of the workspace; only the ones used are made."""
        return workspace.as_strided(
            (rows, widths[i]), (widths[i], 1), base + sum(sizes[:i])
        )

    act_out = carve(1)
    if path != "grouped":
        # Few tokens seldom share an expert, so every row is its own block
        # and the alignment kernel is not needed.
        route = (None, ids.view(-1), None)
    else:
        # The alignment indexes per-expert arrays with the ids: send routes
        # without an expert (-1) to expert 0; the top-k sum drops them.
        route = _align(ids.clamp(min=0), BLOCK_M, num_experts)
    gemm1_out = act_out if silu_mul else carve(0)
    _gemm(
        gemm1_out,
        x,
        w1,
        coef1,
        *route,
        top_k,
        group_size,
        silu_mul,
        w1_pairs,
    )
    if not silu_mul:
        activation(act_out, gemm1_out)
    if path == "reduce":
        # GEMM2 also does the weighted sum over the experts of a token.
        _gemm_reduce(
            output, act_out, w2, coef2, route[1], topk_weights, group_size, w2_pairs
        )
        return
    down_out = carve(2)
    _gemm(down_out, act_out, w2, coef2, *route, 1, group_size, False, w2_pairs)
    # Rows are in routing order, so the top-k sum needs no permutation.
    _topk_sum(output, down_out, topk_weights, ids)


def _packed_i32(w: torch.Tensor, K: int) -> torch.Tensor:
    """The int32 ``[E, tiles, tile stride]`` view the kernels take of a
    ``shuffle_weight_a16wi4_gfx11`` weight (``[E, N, K // 2]`` i4x2, whose
    expert stride and data pointer are what matter). Kept on ``w``."""
    p = getattr(w, "_a16wi4_gfx11_i32", None)
    if p is not None and p.data_ptr() == w.data_ptr():
        return p
    _require(w.dim() == 3, "w1 / w2 must be [E, N, K // 2]")
    E, N, half_k = w.shape
    _require(
        half_k * 2 == K
        and N % TILE_N == 0
        and w.storage_offset() % 4 == 0
        and w.stride(0) % 4 == 0,
        "w1 / w2 are not in the shuffle_weight_a16wi4_gfx11 layout",
    )
    stride = _tile_stride(_w_tile_dwords(K))
    p = torch.empty(0, dtype=torch.int32, device=w.device).set_(
        w.untyped_storage(),
        w.storage_offset() // 4,
        (E, N // TILE_N, stride),
        (w.stride(0) // 4, stride, 1),
    )
    w._a16wi4_gfx11_i32 = p
    return p


def _max_chunk_tokens(top_k: int, N: int, K: int, element_size: int) -> int:
    """Most tokens per launch: the kernels' offsets into the widest
    intermediate (``2 N`` gate/up columns, or ``K``) are 32-bit."""
    return max(1, (_MAX_SPAN_BYTES - 1) // (top_k * max(2 * N, K) * element_size))


@_on_input_device
def fused_moe_a16wi4_gfx11(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    group_size: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """``aiter.fused_moe``'s gfx11 a16wi4 backend: SiLU-and-multiply MoE of
    bf16 / fp16 ``hidden_states`` ``[M, K]`` with symmetric int4 weights.

    ``w1`` / ``w1_scale`` (rows gate then up) and ``w2`` / ``w2_scale`` come
    from ``shuffle_weight_a16wi4_gfx11`` with ``group_size``. Routes with
    expert id -1 contribute nothing; other ids must be below the expert count
    (not checked: it would need a device sync). Calls with more tokens than
    32-bit offsets reach run in chunks. Returns ``output``, or a new tensor of
    the activation dtype.
    """
    w1_tag, w2_tag = (group_size, True), (group_size, False)
    if not (
        getattr(w1, A16WI4_GFX11_LAYOUT, None) == w1_tag
        and getattr(w1_scale, A16WI4_GFX11_LAYOUT, None) == w1_tag
        and getattr(w2, A16WI4_GFX11_LAYOUT, None) == w2_tag
        and getattr(w2_scale, A16WI4_GFX11_LAYOUT, None) == w2_tag
    ):
        raise ValueError(
            "w1 / w2 and their scales must come from shuffle_weight_a16wi4_gfx11 "
            f"with group {group_size}, gate_up True for w1 and False for w2"
        )
    _require(hidden_states.dim() == 2, "hidden_states must be [M, K]")
    x = hidden_states.contiguous()
    M, K = x.shape
    _require(w2.dim() == 3, "w2 must be [E, K, N // 2]")
    N = w2.size(2) * 2
    out = torch.empty_like(x) if output is None else output
    # Checked here too: the chunks below would hide a mismatch.
    _require(
        topk_ids.dim() == 2
        and topk_ids.size(0) == M
        and topk_weight.shape == topk_ids.shape
        and out.shape == x.shape,
        "hidden_states [M, K], output [M, K], top-k ids and weights [M, top_k]",
    )
    top_k = topk_ids.size(1)
    w1_i32, w2_i32 = _packed_i32(w1, K), _packed_i32(w2, N)
    chunk = _max_chunk_tokens(top_k, N, K, x.element_size())
    workspace = torch.empty(
        min(M, chunk) * top_k * (N + K), dtype=x.dtype, device=x.device
    )
    parts = [(out, x, topk_weight, topk_ids)]
    if M > chunk:
        # Each chunk checks only its own slices. A chunk's output may be its
        # own input, but not a later chunk's.
        _check_out(out, topk_weight, topk_ids)
        _require(
            out.data_ptr() == x.data_ptr() or not _overlaps(out, x, x.nbytes),
            "output must be hidden_states or not overlap it",
        )
        parts = zip(*(t.split(chunk) for t in parts[0]))
    for o, xs, tw, ids in parts:
        _flydsl_rdna_moe(
            o,
            xs,
            w1_i32,
            w1_scale,
            w2_i32,
            w2_scale,
            tw,
            ids,
            workspace,
            group_size,
            w1.size(0),
            N,
            None,
            False,
            False,
        )
    return out
