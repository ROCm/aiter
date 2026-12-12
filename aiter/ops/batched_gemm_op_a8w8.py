# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

import pandas as pd
import torch
from torch import Tensor

from aiter import logger

from ..jit.core import (
    AITER_CONFIGS,
    AITER_LOG_TUNED_CONFIG,
    compile_ops,
)
from ..jit.utils.chip_info import get_cu_num
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..jit.utils.torch_guard import torch_compile_guard
from ..plugin import route as _route
from ..utility import dtypes
from .gemm_op_common import (
    mxscale_bmm_groups_of_block,
    mxscale_w_scale_block,
    warm_up_tuned_shape,
)
from .opus.policy import (
    resolve_a8w8_mxscale_bmm_plan as _resolve_a8w8_mxscale_bmm_plan,
)


def gen_batched_gemm_a8w8_fake_tensors(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
    bias: Tensor | None = None,
    splitK: int = 0,
) -> Tensor:
    return out


@compile_ops(
    "module_batched_gemm_a8w8",
    fc_name="batched_gemm_a8w8",
    gen_fake=gen_batched_gemm_a8w8_fake_tensors,
)
def batched_gemm_a8w8(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
    bias: Tensor | None = None,
    splitK: int = 0,
) -> Tensor: ...


@functools.lru_cache(maxsize=1024)
def compute_batched_gemm_SplitK(
    M: int, N: int, K: int, tile_m: int, tile_n: int, tile_k: int
):
    cu_num = get_cu_num()
    tile_num = ((M + tile_m - 1) // tile_m) * ((N + tile_n - 1) // tile_n)
    cusPerTile = cu_num / tile_num
    splitK = 0
    while cusPerTile >= pow(2, splitK + 1) and (pow(2, splitK + 1) * tile_k) < 2 * K:
        splitK += 1
    return splitK


@functools.lru_cache(maxsize=1024)
def get_CKBatchedGEMM_config(
    B: int,
    M: int,
    N: int,
    K: int,
):
    if not hasattr(get_CKBatchedGEMM_config, "ck_batched_gemm_dict"):
        print(
            "Loading CKBatchedGEMM config from:",
            AITER_CONFIGS.AITER_CONFIG_A8W8_BATCHED_GEMM_FILE,
        )
        ck_batched_gemm_dict = pd.read_csv(
            AITER_CONFIGS.AITER_CONFIG_A8W8_BATCHED_GEMM_FILE
        ).drop_duplicates()
        # Use (gfx, cu_num, B, M, N, K) key when the CSV has a gfx column (new schema).
        # Fall back to (cu_num, B, M, N, K) for old CSVs that pre-date the gfx column.
        if "gfx" in ck_batched_gemm_dict.columns:
            get_CKBatchedGEMM_config.ck_batched_gemm_dict = (
                ck_batched_gemm_dict.set_index(
                    ["gfx", "cu_num", "B", "M", "N", "K"]
                ).to_dict("index")
            )
            get_CKBatchedGEMM_config.has_gfx = True
        else:
            logger.warning(
                f"{AITER_CONFIGS.AITER_CONFIG_A8W8_BATCHED_GEMM_FILE} has no 'gfx' column; "
                "falling back to cu_num-only key. Re-run the tuner or migrate the CSV."
            )
            get_CKBatchedGEMM_config.ck_batched_gemm_dict = (
                ck_batched_gemm_dict.set_index(["cu_num", "B", "M", "N", "K"]).to_dict(
                    "index"
                )
            )
            get_CKBatchedGEMM_config.has_gfx = False
    gfx = get_gfx()
    cu_num = get_cu_num()
    key = (
        (gfx, cu_num, B, M, N, K)
        if get_CKBatchedGEMM_config.has_gfx
        else (cu_num, B, M, N, K)
    )
    config = get_CKBatchedGEMM_config.ck_batched_gemm_dict.get(key, None)
    if config is not None:
        if AITER_LOG_TUNED_CONFIG:
            logger.info(
                f"shape is B:{B}, M:{M}, N:{N}, K:{K}, is tuned on cu_num = {cu_num} in {AITER_CONFIGS.AITER_CONFIG_A8W8_BATCHED_GEMM_FILE}, kernel name is {config['kernelName']}, splitK is {config['splitK']}!"
            )
        mnk = config["kernelName"].split("_")[3].split("x")[1:]
        config["tile_m"] = int(mnk[0])
        config["tile_n"] = int(mnk[1])
        config["tile_k"] = int(mnk[2])
    else:
        logger.info(
            f"shape is B:{B}, M:{M}, N:{N}, K:{K}, not found tuned config in CKGEMM, will use default config!"
        )
    return config


def batched_gemm_a8w8_CK(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    bias: Tensor | None = None,
    dtype=dtypes.bf16,
    splitK: int | None = None,
):
    assert dtype in [
        dtypes.bf16,
        dtypes.fp16,
    ], f"Output {dtype=} is currently not supported in batched_gemm_a8w8"

    b = XQ.shape[0]
    m = XQ.shape[1]
    n = WQ.shape[1]
    k = XQ.shape[2]
    Y = torch.empty(b, m, n, dtype=dtype, device=XQ.device)
    if b == 0 or m == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup and the kernel launch below.
        return Y
    ck_config = get_CKBatchedGEMM_config(b, m, n, k)
    if splitK is None:
        if ck_config is not None:
            splitK = ck_config["splitK"]
        else:
            splitK = 0
    return batched_gemm_a8w8(XQ, WQ, x_scale, w_scale, Y, bias, splitK)


# ---------------------------------------------------------------------------
# gfx950 MXFP8 BMM high-level caller. Tuned-row and heuristic selection live
# in ``opus.policy``; this module owns only the hot launch cache,
# output allocation and split-one/workspace execution choice.
_TUNED_PERF_COLUMNS = ("us", "tflops", "bw", "errRatio")


def _mxscale_bmm_tuned_path(bpreshuffle: bool) -> str:
    """Tuned table for one weight layout; preshuffled rows live in their own CSV."""
    return (
        AITER_CONFIGS.AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE
        if bpreshuffle
        else AITER_CONFIGS.AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_FILE
    )


@functools.cache
def _get_mxscale_bmm_launchers():
    """Resolve the checked split-1 launcher and workspace planner once."""
    from .opus import opus_bmm
    from .opus.gemm_op_a8w8 import _opus_gemm_a8w8_mxscale_bmm_launch_raw

    return _opus_gemm_a8w8_mxscale_bmm_launch_raw, opus_bmm


# One implementation, in opus.policy: two lookups reading one table is exactly
# the drift that picks a kid for the wrong B layout. These names stay for the
# callers of this module.
def _load_mxscale_bmm_tuned(
    libtype: str | None = None, bpreshuffle: bool = False
) -> dict:
    """{(gfx,b,m,n,k,w_scale_block): row} from the mxscale BMM tuned CSV."""
    from .opus.policy import _load_mxscale_bmm_tuned as load

    return load(libtype, bpreshuffle)


def lookup_mxscale_bmm_config(
    b: int,
    m: int,
    n: int,
    k: int,
    *,
    w_scale_block: str = "128x128",
    libtype: str | None = None,
    bpreshuffle: bool = False,
    gfx: str | None = None,
    cu_num: int | None = None,
):
    """Exact tuned row for this shape and weight-scale block, else one at a
    padded M; None when no level hits. The row is shared: treat it as read-only."""
    from .opus.policy import lookup_mxscale_bmm_config as lookup

    return lookup(
        b,
        m,
        n,
        k,
        w_scale_block=w_scale_block,
        libtype=libtype,
        bpreshuffle=bpreshuffle,
        gfx=gfx,
        cu_num=cu_num,
    )


@functools.lru_cache(maxsize=64)
def _w_scale_block_of(w_scale_shape: tuple, n: int, k: int) -> str:
    return mxscale_w_scale_block(w_scale_shape, n, k)


@functools.lru_cache(maxsize=1024)
def _get_mxscale_bmm_launch_plan(
    g: int,
    m: int,
    n: int,
    k: int,
    w_scale_block: str = "128x128",
    gfx: str | None = None,
    cu_num: int | None = None,
) -> tuple[int, int]:
    return _resolve_a8w8_mxscale_bmm_plan(
        g, m, n, k, w_scale_block=w_scale_block, gfx=gfx, cu_num=cu_num
    )


def _batched_gemm_a8w8_mxscale_impl(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
) -> Tensor:
    # This body executes behind the public custom-op boundary, so real eager
    # tensors carry concrete integer dimensions here.  Avoid four redundant
    # Python int() conversions on every short BMM launch.
    m, g, k = x.shape
    n = wo_a.shape[1]
    Y = torch.empty((m, g, n), dtype=dtype, device=x.device)
    if m == 0 or g == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup and the kernel launch below.
        return Y
    raw_launch, opus_bmm = _get_mxscale_bmm_launchers()
    w_scale_block = _w_scale_block_of(tuple(w_scale.shape), n, k)
    from .opus._arch import _device_arch_and_cu

    gfx, cu = _device_arch_and_cu(x.device)
    kid, split_k = _get_mxscale_bmm_launch_plan(g, m, n, k, w_scale_block, gfx, cu)

    if split_k <= 1:
        # The shape resolver already returns a final local kid.
        # Enter the checked C++ launcher directly for the common no-workspace
        # path instead of repeating the unified public routing contract.  The
        # C++ boundary still validates dtype, shape, device, stride, arch and
        # exact kid.  Workspace cases retain the unified Python planner below.
        raw_launch(
            x,
            wo_a,
            Y,
            x_scale,
            w_scale,
            None,
            kid,
            max(1, split_k),
        )
        return Y
    opus_bmm(
        x.transpose(0, 1),
        wo_a,
        Y.transpose(0, 1),
        kid=kid,
        layout="mxscale_bmm",
        x_scale=x_scale.transpose(0, 1),
        w_scale=w_scale,
        split_k=split_k,
        family="a8w8_mxscale_bmm",
    )
    return Y


def _batched_gemm_a8w8_mxscale_fake(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
) -> Tensor:
    return torch.empty(
        (x.shape[0], x.shape[1], wo_a.shape[1]),
        dtype=dtype,
        device=x.device,
    )


@torch_compile_guard(mutates_args=[], gen_fake=_batched_gemm_a8w8_mxscale_fake)
@_route(op="batched_gemm_a8w8_mxscale", version=1)
def batched_gemm_a8w8_mxscale(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
) -> Tensor:
    """Run gfx950 E8M0 MXFP8 BMM and return token-major ``[M,G,N]``.

    The w_scale block (``[G, N/block, K/block]``, 128x128 or 32x32) picks the
    tuned row and the kernel, since a kernel built for the other block reads the
    scales at the wrong stride.
    """
    return _batched_gemm_a8w8_mxscale_impl(x, wo_a, x_scale, w_scale, dtype=dtype)


@functools.lru_cache(maxsize=1024)
def _opus_bpreshuffle_kid(
    g: int, m: int, n: int, k: int, w_scale_block: str, dtype, gfx: str, cu_num: int
) -> int | None:
    """OPUS's preshuffled kid for a shape, or None if none runs it. The pick
    depends on M, so each M is searched once; the kid is passed on, so OPUS
    does not search again."""
    from .opus.policy import _heuristic_mxscale_bmm_bpreshuffle_kid

    group_n, group_k = mxscale_bmm_groups_of_block(w_scale_block)
    return _heuristic_mxscale_bmm_bpreshuffle_kid(
        g,
        m,
        n,
        k,
        group_size=group_k,
        group_n=group_n,
        output_dtype=dtype,
        gfx=gfx,
        cu_num=cu_num,
    )


# (B, N, K, w_scale_block, gfx, cu_num) whose warm-up is settled: the entries
# below look their row up at every launch, which must not pay for the hook.
_WARMED_BPRESHUFFLE_SHAPES: set = set()
# The same for a shape the hook left open (the warm-up is off, or off for
# now: a tuner, a preload under COMPILE_ONLY), with the launches left until
# it is asked again: asking costs up to some microseconds.
_OPEN_BPRESHUFFLE_SHAPES: dict = {}
_ASK_AGAIN_AFTER = 1024


def _warm_up_bpreshuffle_shape(
    g: int, n: int, k: int, w_scale_block: str, gfx: str, cu_num: int
) -> None:
    """Build the FlyDSL AOT entries of a preshuffled shape's tuned rows, at
    every M, the first time this process launches it
    (``gemm_op_common.warm_up_tuned_shape``): both entries below, as the
    replay of a row covers the bf16 and the fused-quant one."""
    shape = (g, n, k, w_scale_block, gfx, cu_num)
    if shape in _WARMED_BPRESHUFFLE_SHAPES:
        return
    left = _OPEN_BPRESHUFFLE_SHAPES.get(shape, 0)
    if left:
        _OPEN_BPRESHUFFLE_SHAPES[shape] = left - 1
        return
    _OPEN_BPRESHUFFLE_SHAPES[shape] = _ASK_AGAIN_AFTER
    if warm_up_tuned_shape(
        _mxscale_bmm_tuned_path(True),
        n,
        k,
        gfx,
        cu_num,
        b=g,
        w_scale_block=w_scale_block,
    ):
        _WARMED_BPRESHUFFLE_SHAPES.add(shape)
        del _OPEN_BPRESHUFFLE_SHAPES[shape]


# Same family, preshuffled weight.
def _batched_gemm_a8w8_mxscale_bpreshuffle_impl(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
) -> Tensor:
    """Eager tuned-CSV lookup + libtype dispatch; returns token-major [M, G, N].

    The preshuffle table holds both backends' kernels -- each row names the
    faster of opus and flydsl for its shape and w_scale block -- so the row's
    libtype picks the backend. A shape without a row runs flydsl's heuristic,
    or for 1x32 on gfx950 OPUS's, when one of its kids runs the shape.
    gfx950's flydsl writes bf16 only, so another output runs OPUS there too.
    """
    m, g, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    n = int(wo_a.shape[1])
    if m == 0 or g == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup and the libtype dispatch below.
        return torch.empty((m, g, n), dtype=dtype, device=x.device)
    w_scale_block = _w_scale_block_of(tuple(w_scale.shape), n, k)
    from .opus._arch import _device_arch_and_cu

    gfx, cu_num = _device_arch_and_cu(x.device)

    _warm_up_bpreshuffle_shape(g, n, k, w_scale_block, gfx, cu_num)
    cfg = lookup_mxscale_bmm_config(
        g,
        m,
        n,
        k,
        w_scale_block=w_scale_block,
        bpreshuffle=True,
        gfx=gfx,
        cu_num=cu_num,
    )
    libtype = cfg["libtype"] if cfg is not None else "flydsl"
    kid = None
    if (
        libtype == "flydsl"
        and gfx == "gfx950"
        and (dtype != dtypes.bf16 or (cfg is None and w_scale_block == "1x32"))
    ):
        # OPUS where one of its kids runs the shape (N a multiple of 16, K of
        # 128, bf16 or fp32 out).
        kid = _opus_bpreshuffle_kid(g, m, n, k, w_scale_block, dtype, gfx, cu_num)
        if kid is not None:
            libtype, cfg = "opus", None
        elif dtype != dtypes.bf16:
            raise NotImplementedError(
                f"no preshuffled {w_scale_block} mxscale BMM writes {dtype} at "
                f"B:{g}, M:{m}, N:{n}, K:{k} on gfx950: no OPUS kid runs it, and "
                "flydsl writes bf16 only"
            )

    if libtype == "opus":
        from .opus.gemm_op_a8w8 import bmm_a8w8_mxscale_opus_bpreshuffle

        group_n, group_k = mxscale_bmm_groups_of_block(w_scale_block)

        # Whether the tuned kernel can run this M, whether it reads B in the
        # declared layout, and what to do when it cannot, is the backend's job.
        return bmm_a8w8_mxscale_opus_bpreshuffle(
            x,
            wo_a,
            x_scale,
            w_scale,
            None,
            dtype=dtype,
            kernelId=int(cfg["kernelId"]) if cfg is not None else kid,
            splitK=int(cfg["splitK"]) if cfg is not None else None,
            group_size=group_k,
            group_n=group_n,
        )

    if libtype == "flydsl":
        from .flydsl.batched_gemm_a8w8 import (
            bmm_a8w8_mxfp8_supported,
            run_bmm_a8w8_mxfp8,
        )

        if not bmm_a8w8_mxfp8_supported(w_scale_block):
            raise NotImplementedError(
                f"no preshuffled mxscale BMM kernel reads a {w_scale_block} w_scale "
                f"on {get_gfx()}"
            )
        return run_bmm_a8w8_mxfp8(
            x,
            wo_a,
            x_scale,
            w_scale,
            torch.empty((m, g, n), dtype=dtype, device=x.device),
            kernel_name=str(cfg["kernelName"]) if cfg is not None else None,
        )

    raise NotImplementedError(
        f"tuned row for B:{g}, M:{m}, N:{n}, K:{k} wants libtype {libtype!r}, "
        "which has no preshuffled-B batched GEMM; row-major rows are served by "
        "batched_gemm_a8w8_mxscale"
    )


def batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
) -> tuple[Tensor, Tensor]:
    """Like :func:`batched_gemm_a8w8_mxscale_bpreshuffle` but fuses the output
    group-32 MXFP8 quant into the GEMM epilogue, returning the ``(x, x_scale)``
    pair a downstream native-quant GEMM (e.g. ``wo_b``) reads directly -- so the
    standalone ``quantize_fp8`` of the bf16 output is removed.

    Returns ``(y_fp8 [M, G, N] e4m3, y_scale [M, (G*N)//32] e8m0)``, bit-identical
    to ``quantize_fp8`` of the unfused bf16 output. gfx1250 flydsl mxfp8_32 and
    gfx950 flydsl bmm or 4-wave (row-major x_scale); raises ``NotImplementedError``
    otherwise so a caller can fall back to the bf16 GEMM + ``quantize_fp8``.
    On both arches the shape's flydsl tuned row, the one the bf16 entry runs,
    picks the kernel; on gfx950 a ``flydsl_mxfp8_4w_*`` row runs the batched
    4-wave GEMM (``gemm_a8w8_mxfp8_4wave.flydsl_mxfp8_4wave_bmm``), which writes
    the codes and scales into one buffer, allocated here. An opus row, a gfx1250
    compute-kernel row or no row leaves the choice to the runner. A gfx950 row
    the fused epilogue would run slower
    (``_fused_quant_falls_back``) runs as bf16 plus the same quant instead.
    The quant is exact for the bf16 output of the kernel the fused call runs.
    Where that kernel or its K split differs from the bf16 entry's (an opus
    row, a split-K row run unsplit, the runner's own tile), the GEMM may
    differ from the bf16 entry's by an fp32 rounding, on gfx1250 as well.
    """
    from .flydsl.batched_gemm_a8w8 import (
        bmm_a8w8_mxfp8_fused_quant_supported,
        run_bmm_a8w8_mxfp8,
    )

    m, g, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    n = int(wo_a.shape[1])
    w_scale_block = _w_scale_block_of(tuple(w_scale.shape), n, k)
    if not bmm_a8w8_mxfp8_fused_quant_supported(w_scale_block):
        raise NotImplementedError(
            f"fused output quant unsupported for a {w_scale_block} w_scale on "
            f"{get_gfx()}; use batched_gemm_a8w8_mxscale_bpreshuffle + quantize_fp8"
        )
    from .opus._arch import _device_arch_and_cu

    gfx, cu_num = _device_arch_and_cu(x.device)
    _warm_up_bpreshuffle_shape(g, n, k, w_scale_block, gfx, cu_num)
    kernel_name = _fused_quant_tuned_kernel(g, m, n, k, w_scale_block, gfx, cu_num)
    if kernel_name is not None and gfx == "gfx950":
        from .flydsl.batched_gemm_a8w8_gfx950 import _fused_quant_falls_back

        if _fused_quant_falls_back(kernel_name):
            # The row's split-K bf16 kernel, then the group-32 quant the
            # epilogue applies (byte-identical), returned without a copy.
            from .quant import per_1x32_mx_quant_hip

            y = torch.empty((m, g, n), dtype=dtypes.bf16, device=x.device)
            run_bmm_a8w8_mxfp8(x, wo_a, x_scale, w_scale, y, kernel_name=kernel_name)
            q, s = per_1x32_mx_quant_hip(
                y.view(m, g * n), quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
            )
            return q.view(m, g, n), s
    if kernel_name is not None and kernel_name.startswith("flydsl_mxfp8_4w_"):
        # the 4-wave kernel writes the codes and the scales into one buffer
        nq = m * g * n
        buf = torch.empty(nq + nq // 32, dtype=torch.uint8, device=x.device)
        y8 = buf[:nq].view(dtypes.fp8).view(m, g, n)
        y_scale = buf[nq:].view(torch.float8_e8m0fnu).view(m, g * n // 32)
    else:
        y8 = torch.empty((m, g, n), dtype=dtypes.fp8, device=x.device)
        y_scale = torch.empty(
            (m, g * n // 32), dtype=torch.float8_e8m0fnu, device=x.device
        )
    run_bmm_a8w8_mxfp8(
        x,
        wo_a,
        x_scale,
        w_scale,
        y8,
        kernel_name=kernel_name,
        y_scale_out=y_scale.view(torch.uint8),
    )
    return y8, y_scale


@functools.lru_cache(maxsize=1024)
def _fused_quant_tuned_kernel(
    g: int, m: int, n: int, k: int, w_scale_block: str, gfx: str, cu_num: int
) -> str | None:
    """The kernelName of the preshuffle table's flydsl row for this shape, the
    row the bf16 entry runs, so both entries share the tuned tile, on gfx950
    and gfx1250 alike. None (the runner's own choice) when there is no row,
    the row is not a flydsl one, or it names a gfx1250 compute kernel (the
    fused entry does not run tuned compute rows yet; with no name the gfx1250
    runner picks the tile, the compute kernel for prefill-sized M). Any other
    name is passed through as is: a name the flydsl runner does not accept
    raises there, as it does for the bf16 entry."""
    cfg = lookup_mxscale_bmm_config(
        g,
        m,
        n,
        k,
        w_scale_block=w_scale_block,
        bpreshuffle=True,
        gfx=gfx,
        cu_num=cu_num,
    )
    if cfg is None or cfg["libtype"] != "flydsl":
        return None
    name = cfg["kernelName"]
    if gfx == "gfx950":
        return name
    from .flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import is_compute_wmma_kernel_name

    return None if is_compute_wmma_kernel_name(name) else name


def batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported(
    w_scale: tuple[int, ...], n: int, k: int
) -> bool:
    """Whether :func:`batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant` can run
    this shape (gfx1250 flydsl mxfp8_32, gfx950 flydsl bmm). Lets a caller choose the fused path
    once instead of catching ``NotImplementedError`` per call."""
    from .flydsl.batched_gemm_a8w8 import bmm_a8w8_mxfp8_fused_quant_supported

    return bmm_a8w8_mxfp8_fused_quant_supported(_w_scale_block_of(w_scale, n, k))


def _gate_up_silu_mxfp8_32_fake(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    swiglu_limit: float,
) -> tuple[Tensor, Tensor]:
    m, inter = XQ.shape[0], WQ.shape[0] // 2
    return (
        torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=XQ.device),
        torch.empty((m, inter // 32), dtype=dtypes.fp8_e8m0, device=XQ.device),
    )


# Functional: allocates and returns its outputs and writes no argument
# (mutates_args=[]). An E8M0 tensor in mutates_args leaves an
# auto_functionalized_v2 that Inductor does not remove.
@torch_compile_guard(mutates_args=[], gen_fake=_gate_up_silu_mxfp8_32_fake)
def gate_up_silu_mxfp8_32(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    swiglu_limit: float,
) -> tuple[Tensor, Tensor]:
    """gfx1250 gate_up GEMM with the SwiGLU activation and its MXFP8 quant
    fused, as a registered op that torch.compile can trace.

    Inputs as ``aiter.ops.flydsl.batched_gemm_a8w8_gfx1250.run_gate_up_silu_mxfp8_32_gfx1250``;
    returns ``(act [M, I] e4m3, act_scale [M, I//32] e8m0)``. The tile is
    picked inside the op from the runtime row count, so a compiled graph
    replayed for another M still runs that M's tile. Check
    ``gate_up_silu_supported(2*I, K)`` once (e.g. when the model is built)
    before routing through it. The op runs every M; past
    ``GATE_UP_SILU_MAX_ROWS`` it uses the largest bucket's tile, which is not
    measured there, so a caller that keeps an unfused path for those rows
    makes that split inside its own op, where the row count is real.
    """
    from .flydsl.batched_gemm_a8w8_gfx1250 import run_gate_up_silu_mxfp8_32_gfx1250

    act, act_scale = _gate_up_silu_mxfp8_32_fake(XQ, WQ, x_scale, w_scale, 0.0)
    run_gate_up_silu_mxfp8_32_gfx1250(
        XQ, WQ, x_scale, w_scale, act, act_scale, swiglu_limit
    )
    return act, act_scale


@torch_compile_guard(mutates_args=[], gen_fake=_batched_gemm_a8w8_mxscale_fake)
@_route(op="batched_gemm_a8w8_mxscale_bpreshuffle", version=1)
def batched_gemm_a8w8_mxscale_bpreshuffle(
    x: Tensor,
    wo_a: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
) -> Tensor:
    """fp8 e8m0 mxscale batched GEMM with a preshuffled weight.

    Same math as ``batched_gemm_a8w8_mxscale``, but ``wo_a`` was baked into the
    (16, 16) MFMA-fragment layout at load time. That is why it is a separate
    entry rather than a flag: the shuffled weight has the same shape, dtype and
    strides as the row-major one, so a mismatched kernel reads the right bytes in
    the wrong order and returns a plausible wrong answer instead of failing. The
    entry also picks the tuned CSV, so the two layouts cannot pull each other's
    rows.

    * ``x``       : [M, G, K] fp8 activation, token-major and contiguous.
    * ``wo_a``    : [G, N, K] fp8 weight, ``shuffle_weight(w, layout=(16, 16))``.
    * ``x_scale`` : [M, G, K/block] uint8 e8m0, row-major, i.e.
                    ``inverse_rope_group_quant(..., scale_layout="row")``; every
                    backend reads it that way.
    * ``w_scale`` : [G, N/group_n, K/group_k] uint8 e8m0.

    The arch and the w_scale block select the kernels:

    * gfx950, 1x32: weight scales [G,N,K/32] and activation scales
      [M,G,K/32]. The tuned row's libtype, opus or flydsl; OPUS off the table
      where one of its kids runs the shape (N a multiple of 16, K of 128),
      else flydsl's heuristic.
    * gfx950, 32x32 or 128x128: the tuned row's libtype, opus or flydsl,
      whichever was faster at that shape; flydsl's heuristic off the table.
      DeepSeek-V4.1's original wo_a weight (32x32) and V4's (128x128) both run
      as is.
    * gfx950, any block: flydsl writes bf16 only, so another output runs
      OPUS (bf16 or fp32 out), even over a tuned flydsl row, and raises
      NotImplementedError where no OPUS kid runs the shape.
    * gfx1250, 128x128: flydsl.
    * gfx1250, 32x32 or 1x32: flydsl's batched mxfp8_32 GEMM. A 32x32
      w_scale is read raw; a 1x32 one is [G, N, K/32] holding
      ``shuffle_scale_n32k4(w_scale, experts_cnt=G)`` bytes, the layout
      every gfx1250 mxfp8_32 GEMM reads. Requires N % 32 == 0 and K % 128 == 0;
      a 32x32 w_scale also runs K % 32 == 0 (a ragged last k-tile).

    Returns a fresh token-major [M, G, N]. A caller that must write into its own
    buffer calls a backend directly (both keep ``out=``): the arch's
    ``run_bmm_a8w8_mxfp8_*`` or ``aiter.ops.opus.gemm_op_a8w8.bmm_a8w8_mxscale_opus_bpreshuffle``.
    """
    return _batched_gemm_a8w8_mxscale_bpreshuffle_impl(
        x, wo_a, x_scale, w_scale, dtype=dtype
    )


def gen_batched_gemm_a8w8_tune_fake_tensors(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
    kernelId: int,
    splitK: int = 0,
) -> Tensor:
    return out


@compile_ops(
    "module_batched_gemm_a8w8_tune",
    fc_name="batched_gemm_a8w8_tune",
    gen_fake=gen_batched_gemm_a8w8_tune_fake_tensors,
)
def batched_gemm_a8w8_tune(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
    kernelId: int,
    splitK: int = 0,
) -> Tensor: ...
