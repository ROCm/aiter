# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Torch launch wrapper for the gfx1250 BF16/FP16 TDM GEMM."""

import functools
import json
from pathlib import Path

import torch

from aiter.utility.graph_alloc import persistent_alloc

from .aot_launch import aot_factory

EDGE_ROWS = 7744  # 32 tiles of 256 rows that overlap by 16, in 4 strips
EDGE4_ROWS = 976  # 4 tiles of 256 rows that overlap by 16, the tiles of one cluster
TUNED_CONFIG = Path(__file__).parent / "configs/gemm/gemm_a16w16_tdm_tuned_gfx1250.json"


@aot_factory("gemm_a16w16_tdm_gfx1250")
@functools.lru_cache(maxsize=128)
def _tdm_launcher(device: torch.device, *config):
    """``build_gemm_gfx1250(*config)`` for ``device``. The device keeps one
    launcher per device on the JIT path; an AOT entry serves every device."""
    from .kernels.gemm_a16w16_tdm_gfx1250 import build_gemm_gfx1250

    return build_gemm_gfx1250(*config, device_id=device.index)


@aot_factory("gemm_a16w16_tdm_ring_gfx1250")
@functools.cache  # an evicted launcher would break the CUDA graphs that captured it
def _tdm_ring_launcher(device: torch.device, *config):
    """``build_gemm_tdm_ring_gfx1250(*config)`` for ``device``, as in ``_tdm_launcher``."""
    from .kernels.gemm_a16w16_tdm_gfx1250 import build_gemm_tdm_ring_gfx1250

    return build_gemm_tdm_ring_gfx1250(*config, device_id=device.index)


@aot_factory("gemm_a16w16_tdm_direct_gfx1250")
@functools.cache  # an evicted launcher would break the CUDA graphs that captured it
def _tdm_direct_launcher(device: torch.device, *config):
    """``build_gemm_tdm_direct_gfx1250(*config)`` for ``device``, as in ``_tdm_launcher``."""
    from .kernels.gemm_a16w16_direct_gfx1250 import build_gemm_tdm_direct_gfx1250

    return build_gemm_tdm_direct_gfx1250(*config, device_id=device.index)


@aot_factory("gemm_a16w16_tdm_split_gfx1250")
@functools.cache  # an evicted launcher would break the CUDA graphs that captured it
def _tdm_split_launcher(device: torch.device, *config):
    """``build_gemm_tdm_split_gfx1250(*config)`` for ``device``, as in ``_tdm_launcher``."""
    from .kernels.gemm_a16w16_split_gfx1250 import build_gemm_tdm_split_gfx1250

    return build_gemm_tdm_split_gfx1250(*config, device_id=device.index)


@aot_factory("gemm_a16w16_tdm_splitk_gfx1250")
@functools.cache  # an evicted launcher would break the CUDA graphs that captured it
def _tdm_splitk_launcher(device: torch.device, *config):
    """``build_gemm_tdm_splitk_gfx1250(*config)`` for ``device``, as in ``_tdm_launcher``."""
    from .kernels.gemm_a16w16_tdm_gfx1250 import build_gemm_tdm_splitk_gfx1250

    return build_gemm_tdm_splitk_gfx1250(*config, device_id=device.index)


SUMS_RING_BYTES = 256 << 20
_sums_rings = {}  # (device, stream) -> [buffer, next free element]
_old_sums_rings = []  # CUDA graphs may still use a ring that was too small


def _sums_workspace(size: int, device: torch.device) -> torch.Tensor:
    """The next ``size`` bytes of a ring for the FP32 sums of a split-K launch.

    Lines that a recent launch wrote and read are still in the caches of its CUs,
    stores to them run at 5 TB/s. Lines that have left the caches take 14 TB/s.
    Launches of other streams may still run, so every stream has its own ring.
    """
    count = -(-size // 4096) * 1024
    key = device, torch.cuda.current_stream(device).cuda_stream
    ring = _sums_rings.get(key)
    if ring is None or ring[0].numel() < count:
        elements = max(SUMS_RING_BYTES // 4, count)
        with persistent_alloc(device):
            buffer = torch.empty(elements, dtype=torch.float32, device=device)
        _old_sums_rings.append(ring)
        ring = _sums_rings[key] = [buffer, 0]
    if ring[1] + count > ring[0].numel():
        ring[1] = 0
    ring[1] += count
    return ring[0][ring[1] - count : ring[1]]


@functools.lru_cache(maxsize=128)
def _splitk_workspace_bytes(*config):
    """Workspace bytes of a split-K plan, 0 if the shape has no plan."""
    from .kernels.gemm_a16w16_tdm_gfx1250 import TdmSplitKPlan

    try:
        return TdmSplitKPlan(*config).workspace
    except ValueError:
        return 0


@functools.lru_cache(maxsize=1024)
def _has_ring_plan(*config, opts=(), gated=False):
    """A tile tuned for BF16 can lack a schedule for FP32 or residual output."""
    from .kernels.gemm_a16w16_tdm_gfx1250 import TdmRingPlan

    try:
        TdmRingPlan(*config, opts=opts, gated=gated)
    except ValueError:
        return False
    return True


@functools.lru_cache(maxsize=1024)
def _few_rows_plan(kind, *config):
    """The plan of a kernel for few rows, None if there is none for the shape."""
    if kind == "direct":
        from .kernels.gemm_a16w16_direct_gfx1250 import DirectPlan as Plan
    else:
        from .kernels.gemm_a16w16_split_gfx1250 import SplitPlan as Plan
    try:
        return Plan(*config)
    except ValueError:
        return None


def _ring_options(options, m, n, tile, output, tuned, gated=False):
    """The options of a ring plan that hold for this call, in one order for the launcher key.

    An option is a faster schedule for the same result. One that needs something the call does not have is left out:
    ``single`` a CU for every tile, ``early`` a plain output. ``edge`` makes windows overlap, so that they cover fewer
    rows: exactly four strips of 240 new rows per window, else ``edge4``, 976 rows per cluster, else no overlap, always
    with the row clusters of the plain tile.
    """
    tile_m, tile_n, cluster_m, cluster_n = tile
    options = set(options)
    if tuned:
        options |= {"wave", "edge"} if output == "bf16" else {"wave", "single"}
    row_clusters = -(-m // (tile_m * cluster_m))
    groups = row_clusters * cluster_m * (-(-n // (tile_n * cluster_n)) * cluster_n)
    if groups > 256:
        options.discard("single")
    if options & {"edge", "edge4"}:
        options -= {"edge", "edge4"}
        plain = output == "bf16" and not gated and "single" not in options
        if tile == (256, 224, 4, 4) and plain:
            if row_clusters == 8 and m <= EDGE_ROWS:
                options.add("edge")
            elif row_clusters == -(-m // EDGE4_ROWS):
                options.add("edge4")
    if output == "residual":
        options.discard("early")
    return tuple(sorted(options))


@functools.cache
def _tuned_tile(m, n, k, output, ldy):
    """Tile of the tuned large-M schedule, None if it does not cover the call."""
    # a residual output is one of four column slices of a wider matrix
    if m < 7680 or m % 2 or ldy != (4 * n if output == "residual" else n):
        return None
    rows = json.loads(TUNED_CONFIG.read_text()).get(f"{n},{k},{output}", ())
    return next((tuple(r[1:]) for r in rows if m <= r[0]), None)


def gemm_a16w16_tdm_ring(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor | None,
    dtype: torch.dtype | None,
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    split_k: int = 1,
    phases: int = 1,
    pairs: bool = False,
    add_residual: bool = False,
    tuned: bool = False,
    options: tuple[str, ...] = (),
    gated: tuple[float, float] | None = None,
) -> torch.Tensor | None:
    """Y[M,N] = X[M,K] @ W[N,K]^T (Y += with ``add_residual``), or None if the
    call does not fit the kernel.

    It takes contiguous BF16 inputs with K % 128 == 0 and a row-major BF16 or
    FP32 output (BF16 for a residual) on all 256 CUs. The rows of the output may
    be padded. One workgroup of tile_m x tile_n runs on every CU, and
    cluster_m x cluster_n of them share their tensor loads.

    split_k > 1 selects the split-K plan for small M: a workgroup of tile_m rows
    keeps a part of X in registers and streams W, split_k workgroups of a cluster
    share K and add up their FP32 sums, with ``pairs`` two waves share their rows
    and split K once more. It needs an unpadded output.

    ``tuned`` takes the schedule and the tile of the tuned config instead, for the
    shapes and the M that it lists. Other calls run as without it.

    ``options`` are the schedules of a ring plan (``RING_OPTS`` of the kernel).
    They change the time, not the result.

    ``gated`` (beta, linear_beta): the rows of W are pairs of 16 gate and 16 up
    rows, Y[M,N/2] BF16 is beta tanh(gate / beta) sigmoid(gate) * linear_beta
    tanh(up / linear_beta). It needs a ring plan without ``tuned``.
    """
    import flydsl.expr as fx

    from aiter.jit.utils.chip_info import get_gfx_runtime

    from .kernels.gemm_a16w16_tdm_gfx1250 import RING_CUS, RING_K, ring_workgroups
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    # Validate custom geometries before the first division in either plan.
    dims = (tile_m, tile_n, cluster_m, cluster_n, split_k, phases)
    if any(type(v) is not int or v <= 0 for v in dims) or pairs not in (0, 1):
        return None
    if not {cluster_m, cluster_n} <= {1, 2, 4}:  # the cluster shapes run on the GPU
        return None
    if split_k > 1:
        if tile_m not in (64, 128) or tile_n != 16:
            return None
    elif tile_m < 64 or tile_n < 32 or tile_m % 32 or tile_n % 32:
        return None

    m, k = x.shape
    n = w.shape[0]
    dtype = y.dtype if y is not None else dtype or x.dtype
    out = {torch.bfloat16: fx.BFloat16, torch.float32: fx.Float32}.get(dtype)
    width = n // 2 if gated else n
    ldy = width if y is None else y.stride(0)
    size = 4 if dtype is torch.float32 else 2
    if (
        out is None
        or x.dtype is not torch.bfloat16
        or w.dtype is not torch.bfloat16
        or (add_residual and (y is None or dtype is not torch.bfloat16))
        or (gated and (size != 2 or n % 32 or add_residual or tuned or split_k > 1))
        or n <= 0
        or k <= 0
        or w.shape[1] != k
        or w.device != x.device
        # the kernel writes all M rows of Y: a shorter or foreign Y is not ours to write
        or (y is not None and (y.shape != (m, width) or y.device != x.device))
        or (split_k > 1 and n % 16)
        or k % RING_K
        or width * size % 16
        or (
            split_k <= 1 and n > 256 * tile_n * cluster_n
        )  # 16-bit reciprocals of the ring tile order
        or ldy < width
        or ldy * size % 16
        or not 0 < m * ldy * size < 0xE0000000  # stores past it are dropped
        or get_gfx_runtime() != "gfx1250"
        or torch.cuda.get_device_properties(x.device).multi_processor_count != RING_CUS
    ):
        return None
    output = "residual" if add_residual else "f32" if size == 4 else "bf16"
    if tuned:
        tile = _tuned_tile(m, n, k, output, ldy) if split_k == 1 else None
        tuned = tile is not None
        if tuned:
            tile_m, tile_n, cluster_m, cluster_n = tile
    # Even padded rows form i32 offsets before the buffer bounds check.
    # Keep every tile in range and every RING_DROP plus local offset below 2^32.
    span_m, span_n = tile_m * cluster_m, tile_n * cluster_n
    rows = -(-m // span_m) * span_m
    cols = -(-n // span_n) * span_n
    local_rows = 16 if split_k > 1 else tile_m // 2
    if ((rows - 1) * ldy + cols) * size > 0xE0000000 or (
        (local_rows - 1) * ldy + tile_n
    ) * size > 0x20000000:
        return None
    if y is None:
        y = torch.empty((m, width), dtype=dtype, device=x.device)
    if (
        not x.is_contiguous()
        or not w.is_contiguous()
        or y.stride(1) != 1
        or any(t.data_ptr() % 16 for t in (x, w, y))
    ):
        return None
    if split_k > 1:
        groups_m = -(-m // tile_m)
        if add_residual or ldy != n or groups_m % cluster_m:
            return None
        cluster = (groups_m, tile_m, cluster_m, cluster_n, split_k, phases, bool(pairs))
        workspace = _splitk_workspace_bytes(n, k, *cluster, size)
        if not 0 < workspace < 1 << 32:
            return None
        with torch.cuda.device(x.device):
            sums = _sums_workspace(workspace, x.device)
            _run_compiled(
                _tdm_splitk_launcher.lazy(x.device, n, k, *cluster, size == 4),
                ptr_arg(x, fx.BFloat16),
                ptr_arg(w, fx.BFloat16),
                ptr_arg(y, out),
                ptr_arg(sums, fx.Float32),
                m,
                fx.Stream(torch.cuda.current_stream().cuda_stream),
            )
        return y
    tile = (tile_m, tile_n, cluster_m, cluster_n)
    opts = _ring_options(options, m, n, tile, output, tuned, bool(gated))
    gated = tuple(gated or ())
    plan = (n, k, *tile, size, add_residual, ldy)
    if not _has_ring_plan(*plan, opts=opts, gated=bool(gated)):
        return None
    config = (n, k, *tile, dtype is torch.float32, add_residual, ldy, opts, gated)
    with torch.cuda.device(x.device):
        _run_compiled(
            _tdm_ring_launcher.lazy(x.device, *config),
            ptr_arg(x, fx.BFloat16),
            ptr_arg(w, fx.BFloat16),
            ptr_arg(y, out),
            m,
            ring_workgroups(m, n, *tile),
            fx.Stream(torch.cuda.current_stream().cuda_stream),
        )
    return y


def gemm_a16w16_tdm_ring_plan(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor | None,
    dtype: torch.dtype | None,
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    split_k: int = 1,
    phases: int = 1,
    pairs: bool = False,
    add_residual: bool = False,
    tuned: bool = False,
    options: tuple[str, ...] = (),
):
    """``launch(x, w, y)`` for more calls like one that ``gemm_a16w16_tdm_ring`` has run.

    All checks of that function depend on the shapes, strides, dtypes and devices only,
    which the caller keeps equal. The alignment of the pointers is checked per launch:
    ``launch`` returns None if it does not fit. A split-K plan takes a workspace for
    every launch and has no plan here (None).
    """
    if split_k > 1:
        return None
    from .kernels.gemm_a16w16_tdm_gfx1250 import ring_workgroups

    (m, k), n = x.shape, w.shape[0]
    dtype = y.dtype if y is not None else dtype or x.dtype
    fp32 = dtype is torch.float32
    ldy = n if y is None else y.stride(0)
    output = "residual" if add_residual else "f32" if fp32 else "bf16"
    tile = (tile_m, tile_n, cluster_m, cluster_n)
    if tuned:
        tuned_tile = _tuned_tile(m, n, k, output, ldy)
        tile, tuned = tuned_tile or tile, tuned_tile is not None
    opts = _ring_options(options, m, n, tile, output, tuned)
    config = (n, k, *tile, fp32, add_residual, ldy, opts, ())
    launcher = _tdm_ring_launcher.lazy(x.device, *config)
    return _again(launcher, x.device, dtype, m, n, ring_workgroups(m, n, *tile))


def _again(launcher, device, dtype, m, n, *groups):
    """``launch(x, w, y)`` of a launcher with all other arguments bound."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    out = fx.Float32 if dtype is torch.float32 else fx.BFloat16

    def launch(x, w, y):
        px, pw = x.data_ptr(), w.data_ptr()
        if (px | pw) % 16 or (y is not None and y.data_ptr() % 16):
            return None
        if y is None:
            y = torch.empty((m, n), dtype=dtype, device=device)
        with torch.cuda.device(device):
            _run_compiled(
                launcher,
                flyc.from_c_void_p(fx.BFloat16, px),
                flyc.from_c_void_p(fx.BFloat16, pw),
                flyc.from_c_void_p(out, y.data_ptr()),
                m,
                *groups,
                current_stream_arg(device),
            )
        return y

    return launch


def gemm_a16w16_tdm_few_rows(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor | None,
    dtype: torch.dtype | None,
    kind: str,
    rows: int,
    part: int,
    share: int = 1,
    add_residual: bool = False,
) -> torch.Tensor | None:
    """``gemm_a16w16_tdm_ring`` for at most ``rows`` rows, with one pass over W.

    ``kind`` "direct": a workgroup makes ``part`` columns of all rows, without an exchange between workgroups. ``share``
    neighbours get X with one multicast.
    ``kind`` "split": ``part`` workgroups share K and add up their FP32 sums; it needs an unpadded output.
    """
    import flydsl.expr as fx

    from aiter.jit.utils.chip_info import get_gfx_runtime

    from .kernels.gemm_a16w16_tdm_gfx1250 import RING_CUS
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    m, k = x.shape
    n = w.shape[0]
    dtype = y.dtype if y is not None else dtype or x.dtype
    out = {torch.bfloat16: fx.BFloat16, torch.float32: fx.Float32}.get(dtype)
    ldy = n if y is None else y.stride(0)
    size = 4 if dtype is torch.float32 else 2
    if (
        out is None
        or kind not in ("direct", "split")
        or any(type(v) is not int or v <= 0 for v in (rows, part, share))
        or not 1 <= m <= rows  # more rows would alias the first ones
        or x.dtype is not torch.bfloat16
        or w.dtype is not torch.bfloat16
        or w.shape[1] != k
        or w.device != x.device
        or (add_residual and (y is None or dtype is not torch.bfloat16))
        or (
            y is not None
            and (y.shape != (m, n) or y.device != x.device or y.stride(1) != 1)
        )
        or ldy < n
        or ldy * size % 16
        or (rows * ldy + n) * size
        > 0x10000000  # a dropped store keeps its offset below 2^32
        or (kind == "split" and (add_residual or ldy != n))
        or not x.is_contiguous()
        or not w.is_contiguous()
        or any(t.data_ptr() % 16 for t in (x, w) + (() if y is None else (y,)))
        or get_gfx_runtime() != "gfx1250"
        or torch.cuda.get_device_properties(x.device).multi_processor_count != RING_CUS
    ):
        return None
    if kind == "direct":
        plan = _few_rows_plan(kind, n, k, rows, part, size, add_residual, ldy, share)
    else:
        plan = _few_rows_plan(kind, n, k, rows, part, size)
    if plan is None:
        return None
    if y is None:
        y = torch.empty((m, n), dtype=dtype, device=x.device)
    with torch.cuda.device(x.device):
        args = [ptr_arg(x, fx.BFloat16), ptr_arg(w, fx.BFloat16), ptr_arg(y, out)]
        if kind == "direct":
            launcher = _tdm_direct_launcher.lazy(
                x.device, n, k, rows, part, size == 4, add_residual, ldy, share
            )
        else:
            launcher = _tdm_split_launcher.lazy(x.device, n, k, rows, part, size == 4)
            args.append(ptr_arg(_sums_workspace(plan.workspace, x.device), fx.Float32))
        _run_compiled(
            launcher, *args, m, fx.Stream(torch.cuda.current_stream().cuda_stream)
        )
    return y


def gemm_a16w16_tdm_row(x, w, y, dtype, row, add_residual=False):
    """Run one ``TDM_RING`` row of a GEMM config, without its largest M: the numbers of the plan, then its options.

    ``[rows, cols, share, "direct"]`` and ``[rows, split_k, "split"]`` are the kernels for few rows, everything else is a ring or
    split-K plan.
    """
    plan = [v for v in row if not isinstance(v, str)]
    options = tuple(v for v in row if isinstance(v, str))
    if options in (("direct",), ("split",)):
        return gemm_a16w16_tdm_few_rows(
            x, w, y, dtype, *options, *plan, add_residual=add_residual
        )
    return gemm_a16w16_tdm_ring(
        x, w, y, dtype, *plan, add_residual=add_residual, options=options
    )


def gemm_a16w16_tdm_row_plan(x, w, y, dtype, row, add_residual=False):
    """``launch(x, w, y)`` for more calls like one that ``gemm_a16w16_tdm_row`` has run, None if the kernel takes a
    workspace for every launch."""
    plan = [v for v in row if not isinstance(v, str)]
    options = tuple(v for v in row if isinstance(v, str))
    if options == ("split",):
        return None
    if options != ("direct",):
        return gemm_a16w16_tdm_ring_plan(
            x, w, y, dtype, *plan, add_residual=add_residual, options=options
        )
    (m, k), n = x.shape, w.shape[0]
    rows, part, share = (*plan, 1)[:3]
    dtype = y.dtype if y is not None else dtype or x.dtype
    ldy = n if y is None else y.stride(0)
    config = (n, k, rows, part, dtype is torch.float32, add_residual, ldy, share)
    return _again(_tdm_direct_launcher.lazy(x.device, *config), x.device, dtype, m, n)


def gemm_a16w16_tdm(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    block_m: int = 256,
    block_n: int = 256,
    block_k: int = 128,
    stages: int = 2,
    m_waves: int = 4,
    n_waves: int = 4,
    group_m: int = 0,
    mma_m: int = 16,
    mma_n: int = 16,
    mma_k: int = 32,
    split_k: int = 1,
    stream: torch.cuda.Stream | None = None,
    layout: str = "nt",
    interleave: bool = False,
    swiglu_col: int | None = None,
    out2: torch.Tensor | None = None,
) -> torch.Tensor:
    """C = A[M,K] @ B[K,N]; FP16/BF16 output, optional bias.

    ``layout`` is ``nt`` or ``nn``. N means that dimension is contiguous
    (stride 1); T means the other dimension is contiguous. The other stride
    is the leading stride and may be larger than the contiguous size, so
    padded rows are allowed. C is always row-major. M and N may end on a
    partial tile; K must contain at least ``stages - 1`` complete tiles.
    No split-K tail: K must be divisible by split_k * block_k. split_k is the
    cluster size along the K split and must be in 1..9.
    ``interleave=True`` uses four quadrant tiles per wave and opposite serpentine
    orders on even/odd waves. It requires NT B and sufficiently large even wave
    tiles; the default schedule and split-K reduction semantics are unchanged.

    All split-K calls use FP32 partial workspace, one cluster barrier,
    and a fixed-order rank0 reduction. Output is rounded before bias.
    There are no atomic-policy arguments or completion counters.

    ``swiglu_col`` fuses a SwiGLU epilogue: B's columns from ``swiglu_col`` on are
    interleaved (gate, up) pairs, and ``silu(gate) * up`` of the rounded products
    goes to ``out2`` [M, (N - swiglu_col) / 2]. ``out`` is then [M, swiglu_col],
    or None at ``swiglu_col == 0``, where every column is activated.
    It requires interleave, split_k == 1, no bias and whole N tiles.
    """
    import flydsl.expr as fx

    from aiter.jit.utils.chip_info import get_gfx_runtime

    from .kernels.gemm_a16w16_tdm_gfx1250 import (
        GEMM_DTYPE_BF16,
        GEMM_DTYPE_FP16,
        validate_gemm_gfx1250_config,
    )
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected A[M,K] and B[K,N]")
    if a.dtype not in (torch.float16, torch.bfloat16) or b.dtype != a.dtype:
        raise ValueError("A and B must have the same FP16 or BF16 dtype")
    dtype_id = GEMM_DTYPE_FP16 if a.dtype is torch.float16 else GEMM_DTYPE_BF16
    if a.device != b.device or a.device.type != "cuda":
        raise ValueError("A and B must be on the same ROCm device")
    layout = layout.lower()
    if layout not in ("nn", "nt"):
        raise ValueError("layout must be 'nn' or 'nt'")
    m, k = a.shape
    n = b.shape[1]
    validate_gemm_gfx1250_config(
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        stages,
        m_waves,
        n_waves,
        group_m,
        dtype_id,
        mma_m,
        mma_n,
        mma_k,
        layout == "nt",
        split_k,
        interleave,
    )
    a_leading_stride = _leading_stride(
        a, 1, 0, k, f"A does not satisfy the {layout.upper()} layout"
    )
    if layout == "nt":
        b_leading_stride = _leading_stride(
            b, 0, 1, k, "B does not satisfy the NT layout"
        )
    else:
        b_leading_stride = _leading_stride(
            b, 1, 0, n, "B does not satisfy the NN layout"
        )
    swiglu = swiglu_col is not None
    all_activated = swiglu and swiglu_col == 0
    out_n = swiglu_col if swiglu else n
    if swiglu:
        if not interleave:
            raise ValueError("swiglu epilogue requires interleave=True")
        if split_k != 1:
            raise ValueError("swiglu epilogue requires split_k == 1")
        if bias is not None:
            raise ValueError("swiglu epilogue does not support bias")
        if n % block_n:
            raise ValueError("swiglu epilogue requires N to be a multiple of block_n")
        if not 0 <= swiglu_col < n:
            raise ValueError("swiglu_col out of range")
        if swiglu_col % block_n:
            raise ValueError("swiglu_col must be a multiple of block_n")
        if (out is None) != all_activated:
            raise ValueError(
                "out must be None at swiglu_col == 0 and required otherwise"
            )
        if out2 is None:
            raise ValueError("swiglu epilogue requires out2")
        if out2.shape != (m, (n - swiglu_col) // 2):
            raise ValueError("out2 must be [M, (N - swiglu_col) / 2]")
        if out2.dtype != a.dtype or out2.device != a.device:
            raise ValueError("out2 must match the input dtype and device")
    elif out2 is not None:
        raise ValueError("out2 requires swiglu_col")
    if all_activated:
        # No tile takes the plain path, so the kernel never writes through out.
        out = out2
        out_n = out2.shape[1]
    elif out is None:
        out = torch.empty((m, (n + 7) // 8 * 8), device=a.device, dtype=a.dtype)[:, :n]
    if out.shape != (m, out_n) or out.dtype != a.dtype or out.device != a.device:
        raise ValueError("out must be [M,N] with the input dtype and device")
    c_leading_stride = _leading_stride(out, 1, 0, out_n, "out must be row-major [M,N]")
    c2_leading_stride = (
        _leading_stride(out2, 1, 0, out2.shape[1], "out2 must be row-major")
        if swiglu
        else c_leading_stride
    )
    if bias is not None and (
        bias.shape != (n,)
        or bias.dtype != a.dtype
        or bias.device != a.device
        or not bias.is_contiguous()
    ):
        raise ValueError("bias must be contiguous [N] with the input dtype and device")
    tensors = [a, b, out] + ([] if bias is None else [bias])
    if swiglu and not all_activated:
        tensors.append(out2)
        if m * c2_leading_stride > (2**32 - 1) // 2:
            raise ValueError("tensor offsets exceed the supported 32-bit byte range")
        out2_lo, out2_hi = _storage_span(out2)
        if any(_overlaps(out2_lo, out2_hi, t) for t in (a, b, out)):
            raise ValueError("out2 must not overlap the inputs or out")
    if any(t.data_ptr() % 16 for t in tensors):
        raise ValueError("all pointers must be 16-byte aligned")
    b_rows = n if layout == "nt" else k
    if (
        max(m * a_leading_stride, b_rows * b_leading_stride, m * c_leading_stride)
        > (2**32 - 1) // 2
    ):
        raise ValueError("tensor offsets exceed the supported 32-bit byte range")
    out_lo, out_hi = _storage_span(out)
    if any(
        _overlaps(out_lo, out_hi, t) for t in [a, b] + ([] if bias is None else [bias])
    ):
        raise ValueError("out must not overlap the inputs")
    with torch.cuda.device(a.device):
        arch = get_gfx_runtime()
        if arch != "gfx1250":
            raise ValueError(f"TDM GEMM requires gfx1250, got {arch}")
        if stream is None:
            stream = torch.cuda.current_stream()
        if stream.device != a.device:
            raise ValueError("stream must belong to the input device")
        dtype = fx.Float16 if dtype_id == GEMM_DTYPE_FP16 else fx.BFloat16
        mn_tiles = ((m + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
        # Allocate on the selected launch stream (also during capture).
        # Each invocation/graph owns its FP32 partials; no cached counters.
        with torch.cuda.stream(stream):
            workspace = (
                out
                if split_k == 1
                else torch.empty(
                    mn_tiles * split_k * block_m * block_n,
                    device=a.device,
                    dtype=torch.float32,
                )
            )
        has_bias = bias is not None
        b_k_contiguous = layout == "nt"
        launch = _tdm_launcher.lazy(
            a.device,
            dtype_id,
            block_m,
            block_n,
            block_k,
            stages,
            m_waves,
            n_waves,
            group_m,
            has_bias,
            b_k_contiguous,
            mma_m,
            mma_n,
            mma_k,
            split_k,
            interleave,
            swiglu,
        )
        _run_compiled(
            launch,
            ptr_arg(a, dtype),
            ptr_arg(b, dtype),
            ptr_arg(out, dtype),
            ptr_arg(out if bias is None else bias, dtype),
            ptr_arg(workspace, dtype if split_k == 1 else fx.Float32),
            m,
            n,
            k,
            a_leading_stride,
            b_leading_stride,
            c_leading_stride,
            ptr_arg(out2 if swiglu else out, dtype),
            c2_leading_stride,
            swiglu_col if swiglu else 0,
            fx.Stream(stream.cuda_stream),
        )
        for tensor in tensors + [workspace]:
            tensor.record_stream(stream)
    return out


def _leading_stride(tensor, unit_dim, leading_dim, min_leading, message):
    unit, leading = tensor.stride(unit_dim), tensor.stride(leading_dim)
    if unit != 1 or leading < min_leading or leading * tensor.element_size() % 16 != 0:
        raise ValueError(
            f"{message}: expected stride({unit_dim}) == 1 and a 16-byte-aligned "
            f"leading stride({leading_dim}) >= {min_leading}; got stride={tuple(tensor.stride())}"
        )
    return int(leading)


def _storage_span(tensor):
    last = (tensor.shape[0] - 1) * tensor.stride(0) + (
        tensor.shape[1] - 1
    ) * tensor.stride(1)
    start = tensor.data_ptr()
    return start, start + (last + 1) * tensor.element_size()


def _overlaps(out_lo, out_hi, tensor):
    lo, hi = (
        _storage_span(tensor)
        if tensor.ndim == 2
        else (
            tensor.data_ptr(),
            tensor.data_ptr() + tensor.numel() * tensor.element_size(),
        )
    )
    return out_lo < hi and lo < out_hi


@aot_factory("gemm_a16w16_tdm_packed_k7168_gfx1250")
@functools.cache
def _packed_k7168_launcher(device: torch.device, *config):
    from .kernels.gemm_a16w16_packed_gfx1250 import build_gemm_tdm_splitk_gfx1250

    return build_gemm_tdm_splitk_gfx1250(*config, device_id=device.index)


def pack_bf16_k7168_weight(w: torch.Tensor) -> torch.Tensor:
    """Prepare a fixed [N,7168] BF16 matrix once, before capture.

    Returns a separate 9-D layout. Keep it alive for all graph replays and
    repack it if the original matrix changes.
    """
    if (
        w.ndim != 2
        or w.shape[0] not in (2048, 3072, 3584)
        or w.shape[1] != 7168
        or w.dtype is not torch.bfloat16
        or not w.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous BF16 weight with K=7168 and N in (2048,3072,3584)"
        )
    return (
        w.view(16, w.shape[0] // 512, 2, 16, 7, 32, 2, 2, 8)
        .permute(0, 4, 1, 2, 5, 6, 7, 3, 8)
        .contiguous()
    )


def gemm_bf16_packed_k7168(
    x: torch.Tensor, packed: torch.Tensor, y: torch.Tensor | None = None
):
    """Optional dense projection for M=9..16. Return None for the regular path on unsupported calls.

    The regular path is faster for M=1..8 and needs no packed copy.
    """
    import flydsl.expr as fx

    from aiter.jit.utils.chip_info import get_gfx_runtime

    from .kernels.tensor_shim import _run_compiled, ptr_arg

    if packed.ndim != 9 or packed.shape[2] not in (4, 6, 7):
        return None
    n = packed.shape[2] * 512
    if (
        x.ndim != 2
        or x.shape[1] != 7168
        or not 9 <= x.shape[0] <= 16
        or not x.is_cuda
        or packed.shape != (16, 7, n // 512, 2, 32, 2, 2, 16, 8)
        or (y is not None and y.shape != (x.shape[0], n))
    ):
        return None
    args = (x, packed) if y is None else (x, packed, y)
    if any(
        t.dtype is not torch.bfloat16
        or t.device != x.device
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t in args
    ):
        return None
    if y is not None:
        lo, hi = _storage_span(y)
        if any(_overlaps(lo, hi, t) for t in (x, packed)):
            return None
    m = x.shape[0]
    config = (n, 7168, 1, 64, 1, 2, 7, 2, False)
    with torch.cuda.device(x.device):
        if (
            get_gfx_runtime() != "gfx1250"
            or torch.cuda.get_device_properties(x.device).multi_processor_count != 256
        ):
            return None
        count = _splitk_workspace_bytes(*config, 2)
        if count != 5505024:
            return None
        if y is None:
            y = torch.empty((m, n), dtype=x.dtype, device=x.device)
        sums = _sums_workspace(count, x.device)
        _run_compiled(
            _packed_k7168_launcher.lazy(x.device, *config, False, 16),
            ptr_arg(x, fx.BFloat16),
            ptr_arg(packed, fx.BFloat16),
            ptr_arg(y, fx.BFloat16),
            ptr_arg(sums, fx.Float32),
            m,
            fx.Stream(torch.cuda.current_stream().cuda_stream),
        )
    return y
