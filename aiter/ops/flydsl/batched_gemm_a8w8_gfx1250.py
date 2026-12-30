# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 strided-batched mxfp8 GEMMs: mxfp8_128 and mxfp8_32.

mxfp8_128 (``run_bmm_a8w8_mxfp8_128_gfx1250``):

===========  ==========================  ===========================
operand      shape                       notes
===========  ==========================  ===========================
``XQ``       ``[M, B, K]`` fp8           M-outer, K-contiguous
``WQ``       ``[B, N, K]`` fp8           16x16 preshuffled (ops.shuffle.shuffle_weight)
``x_scale``  ``[M, B, K//128]`` e8m0     row-major, same as the 2-D op's contract
``w_scale``  ``[B, N//128, K//128]`` e8m0
``Out``      ``[M, B, N]`` bf16/fp16
===========  ==========================  ===========================

mxfp8_32 (``run_bmm_a8w8_mxfp8_32_gfx1250``): same XQ / WQ / Out, a row-major
``[M, B, K//32]`` e8m0 x_scale (``inverse_rope_group_quant(..., scale_layout=
"row")``), and either w_scale layout:

* 1x32: ``[B, N, K//32]`` e8m0 holding ``shuffle_scale_n32k4(raw, experts_cnt=B)``
  bytes (the n32k4 layout every gfx1250 mxfp8_32 GEMM reads), or
* 32x32: the raw row-major ``[B, N//32, K//32]`` e8m0 block scale, read as is.
  A 32x32 block is a 1x32 scale repeated over its 32 rows, so the kernel loads
  one word per 32 output columns -- no expansion, at load or per call.
"""

from __future__ import annotations

import csv
import functools
import os
import re
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from aiter.jit.utils.chip_info import (
    get_cu_num,
    get_gfx,
    get_gfx_runtime,
    get_gfx_runtime_device,
    get_lds_capacity_bytes,
)

from .kernels.gemm_common_gfx1250 import (
    COMPUTE_A8W8_PROFILES,
    cluster_dims_valid,
    compute_kernel_k_pair,
    compute_l2_prefetch_cfg_valid,
    gemm_a8w8_k_pipe_valid,
    gemm_a8w8_pipelined_valid,
)
from .mxfp8_bpreshuffle_gemm_gfx1250 import (
    BASE_NAME_SUFFIX_RE,
    MX32_COMPUTE_WMMA_NAME_PREFIX,
    compute_kernel_k_tiles_class,
    gemm_a8w8_launcher,
    is_compute_wmma_kernel_name,
    n_grid_ok,
    parse_mxfp8_32_wmma_kernel_name,
    resolve_cluster_m,
    run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250,
)

BLOCK_K = 128
BLOCK_N = 128
BMM_WMMA_NAME_PREFIX = "flydsl_bmm_mxfp8_128_wmma"
MX32_BLOCK_K = 32
BMM_MX32_WMMA_NAME_PREFIX = "flydsl_bmm_mxfp8_32_wmma"

_OUT_DTYPE_NAME = {torch.bfloat16: "bf16", torch.float16: "f16"}
_PRELOAD_MIN_TILE_M = 128
_MAX_HEURISTIC_TILE_M = 128
_LDS_BYTES = get_lds_capacity_bytes("gfx1250")
_SUFFIX_RE = BASE_NAME_SUFFIX_RE
_BMM_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(BMM_WMMA_NAME_PREFIX)}_{_SUFFIX_RE}(?P<preload>_pre)?$"
)
# mxfp8_32 has no whole-K scale preload: its scale panels are 4x (A) and 32x
# (n32k4 B) the mxfp8_128 ones. A trailing ``_pl`` selects the software-
# pipelined K loop (see check_pipelined_k_loop); without it the kernel keeps
# the single-fence loop. ``_pl`` takes no cluster, ``_pd`` or ``_bnt``.
_BMM_MX32_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(BMM_MX32_WMMA_NAME_PREFIX)}_{_SUFFIX_RE}"
    r"(?:_pd(?P<k_pipe>\d+))?(?P<b_nt>_bnt)?(?P<pipelined>_pl)?$"
)

_run_compiled = None
_ptr_arg = None
_check_e8m0 = None
_fx = None


def _lazy_import():
    global _run_compiled, _ptr_arg, _check_e8m0, _fx
    if _run_compiled is not None:
        return
    import flydsl.expr as fx_mod

    from .kernels.tensor_shim import _run_compiled as run_compiled
    from .kernels.tensor_shim import check_e8m0, ptr_arg

    _run_compiled = run_compiled
    _ptr_arg = ptr_arg
    _check_e8m0 = check_e8m0
    _fx = fx_mod


def parse_bmm_kernel_name(name: str) -> dict[str, int] | None:
    """Parse a tuned batched kernelName, or ``None`` if it is not one of ours."""
    match = _BMM_KERNEL_NAME_RE.fullmatch(name)
    if match is None:
        return None
    groups = match.groupdict()
    preload = groups.pop("preload")
    cfg = {key: int(value) for key, value in groups.items()}
    cfg["preload"] = int(preload is not None)
    return cfg


@functools.lru_cache(maxsize=1024)
def _parse_bmm_mx32_kernel_name_cached(
    name: str,
) -> tuple[dict[str, int] | None, str | None]:
    match = _BMM_MX32_KERNEL_NAME_RE.fullmatch(name)
    if match is None:
        return None, f"[FlyDSL gfx1250 bmm] unrecognised kernelName: {name!r}"
    groups = match.groupdict()
    k_pipe = groups.pop("k_pipe")
    b_nt = groups.pop("b_nt")
    pipelined = groups.pop("pipelined")
    cfg = {key: int(value) for key, value in groups.items()}
    cfg["preload"] = 0
    cfg["k_pipe"] = int(k_pipe) if k_pipe is not None else 0
    cfg["b_nt"] = int(b_nt is not None)
    cfg["pipelined"] = int(pipelined is not None)
    if cfg["split_k"] != 1:
        return (
            cfg,
            (
                "[FlyDSL gfx1250 bmm] split-K is not supported on the batched path, "
                f"got {name!r}"
            ),
        )
    if not cluster_dims_valid(cfg["cluster_m"], cfg["cluster_n"]):
        return (
            cfg,
            (
                "[FlyDSL gfx1250 bmm] invalid cluster "
                f"({cfg['cluster_m']}x{cfg['cluster_n']}) in {name!r}"
            ),
        )
    if (
        min(
            cfg["tile_m"],
            cfg["tile_n"],
            cfg["tile_k"],
            cfg["m_warp"],
            cfg["n_warp"],
            cfg["num_buffers"],
        )
        <= 0
    ):
        return (
            cfg,
            f"[FlyDSL gfx1250 bmm] non-positive tile, warp or buffer count in {name!r}",
        )
    if (
        cfg["tile_m"] % (cfg["m_warp"] * 16) != 0
        or cfg["tile_n"] % (cfg["n_warp"] * 16) != 0
    ):
        return (
            cfg,
            f"[FlyDSL gfx1250 bmm] invalid tile/warp dimensions in {name!r}",
        )
    if cfg["tile_n"] % 32:
        return cfg, f"[FlyDSL gfx1250 bmm] tile_n must be a multiple of 32 in {name!r}"
    if not gemm_a8w8_k_pipe_valid(
        cfg["tile_m"],
        cfg["tile_n"],
        cfg["tile_k"],
        cfg["m_warp"],
        cfg["n_warp"],
        cfg["k_pipe"],
    ):
        return (
            cfg,
            f"[FlyDSL gfx1250 bmm] invalid k_pipe={cfg['k_pipe']} for {name!r}",
        )
    if cfg["pipelined"] and not gemm_a8w8_pipelined_valid(
        cfg["tile_k"],
        cfg["cluster_m"] != 1 or cfg["cluster_n"] != 1,
        cfg["k_pipe"],
        cfg["b_nt"],
    ):
        return (
            cfg,
            (
                "[FlyDSL gfx1250 bmm] the pipelined K loop (_pl) needs "
                f"tile_k >= 256, no cluster and neither _pd nor _bnt, got {name!r}"
            ),
        )
    return cfg, None


def parse_bmm_mx32_kernel_name(name: str) -> dict[str, int] | None:
    """Parse a batched mxfp8_32 kernelName, or ``None`` if it is not one.

    Every launch parses its kernel name, so the regex result is cached per name;
    each caller gets its own copy of the dict."""
    cfg, _ = _parse_bmm_mx32_kernel_name_cached(name)
    return None if cfg is None else dict(cfg)


def _parse_placed_mx32_kernel_name(name: str) -> dict[str, int] | None:
    """The placed launcher also supports pipelined K=128 tiles, unlike stock."""
    if (
        not isinstance(name, str)
        or os.getenv("AITER_DSV41_PROFILE") not in ("tp4_c16", "dep4")
        or torch.version.hip is None
        or not torch.cuda.is_available()
        or get_gfx_runtime_device(torch.cuda.current_device()) != "gfx1250"
    ):
        return None
    cfg, err = _parse_bmm_mx32_kernel_name_cached(name.removesuffix("_pl"))
    if (
        err
        or cfg is None
        or cfg["pipelined"]
        or cfg["k_pipe"]
        or cfg["b_nt"]
        or (cfg["cluster_m"], cfg["cluster_n"]) != (1, 1)
    ):
        return None
    return dict(cfg, pipelined=int(name.endswith("_pl")))


def bmm_kernel_name(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    m_warp: int,
    n_warp: int,
    num_buffers: int,
    preload: bool = False,
) -> str:
    """Canonical tuned-CSV name for a batched config (split-K/cluster are fixed)."""
    return (
        f"{BMM_WMMA_NAME_PREFIX}_t{tile_m}x{tile_n}x{tile_k}"
        f"_mw{m_warp}_nw{n_warp}_nb{num_buffers}_sk1_cm1_cn1"
        f"{'_pre' if preload else ''}"
    )


def _align(value: int, to: int) -> int:
    return -(-value // to) * to


def preload_lds_bytes(c: dict[str, int], k: int) -> int:
    """LDS a config needs with the whole-K scale panels staged."""
    stage_a = _align(c["tile_m"] * (c["tile_k"] + 16), 16)
    stage_b = _align(c["tile_n"] * c["tile_k"], 16)
    pitch = _align(stage_a + stage_b, 1024)
    ks = k // BLOCK_K
    panel = _align(c["tile_m"] * ks, 16) + _align(
        max(1, c["tile_n"] // BLOCK_N) * ks, 16
    )
    c_pad = 8 if c["tile_n"] >= 128 else 0
    c_store = _align(c["tile_m"] * (c["tile_n"] + c_pad) * 2, 128)
    return max(pitch * c["num_buffers"] + panel, c_store)


def bmm_mx32_kernel_name(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    m_warp: int,
    n_warp: int,
    num_buffers: int,
) -> str:
    """Canonical name for a batched mxfp8_32 config."""
    return (
        f"{BMM_MX32_WMMA_NAME_PREFIX}_t{tile_m}x{tile_n}x{tile_k}"
        f"_mw{m_warp}_nw{n_warp}_nb{num_buffers}_sk1_cm1_cn1"
    )


def mx32_lds_bytes(c: dict[str, int], w_scale_32x32: bool = False) -> int:
    """LDS the mxfp8_32 kernel allocates for a config (its own arithmetic)."""
    tm, tn, tk = c["tile_m"], c["tile_n"], c["tile_k"]
    stage_a = _align(tm * (tk + 16 * -(-tk // 1024)), 16)
    stage_b = _align(tn * tk, 16)
    stage_sa = _align(tm * (tk // MX32_BLOCK_K), 16)
    stage_sb = _align((tn // 32) * (tk // 32 if w_scale_32x32 else tk), 16)
    pitch = _align(stage_a + stage_b + stage_sa + stage_sb, 1024)
    c_pad = 8 if tn >= 128 else 0
    c_store = _align(tm * (tn + c_pad) * 2, 128)
    return max(pitch * c["num_buffers"], c_store)


def bmm_candidates(
    b: int, m: int, n: int, k: int, n_block: int = BLOCK_N
) -> list[dict[str, int]]:
    """Every batched config that can legally run this shape, tuner-ordered.

    ``n_block``: the N granularity of the weight scale (``BLOCK_N`` for
    mxfp8_128, 32 for mxfp8_32)."""
    from .gemm_tune.flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common import (
        is_compute_kernel,
        kernel_fits_shape,
        kernels_list,
    )

    out = []
    for ki in kernels_list.values():
        if is_compute_kernel(ki) or ki.split_k != 1:
            continue
        if ki.cluster_m != 1 or ki.cluster_n != 1:
            continue
        if not kernel_fits_shape(ki, m, n, k, n_block):
            continue
        out.append(
            {
                "tile_m": ki.tile_m,
                "tile_n": ki.tile_n,
                "tile_k": ki.tile_k,
                "m_warp": ki.m_warp,
                "n_warp": ki.n_warp,
                "num_buffers": ki.num_buffers,
            }
        )
    return out


@functools.lru_cache(maxsize=1024)
def pick_bmm_kernel_name(b: int, m: int, n: int, k: int) -> str:
    """Heuristic config for a shape with no tuned row."""
    cands = bmm_candidates(b, m, n, k)
    if not cands:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] no batched mxfp8_128 kernel fits "
            f"B={b}, M={m}, N={n}, K={k}"
        )
    num_cu = get_cu_num() or 256
    want_tm = min(_MAX_HEURISTIC_TILE_M, max(16, 1 << (m - 1).bit_length()))

    def rank(c):
        wgs = -(-m // c["tile_m"]) * (n // c["tile_n"]) * b
        tail = -(-wgs // num_cu) * num_cu - wgs
        return (
            tail,
            abs(c["tile_m"] - want_tm),
            -c["tile_n"],
            -c["num_buffers"],
            -c["tile_k"],
        )

    c = min(cands, key=rank)
    preload = (
        c["tile_m"] >= _PRELOAD_MIN_TILE_M and preload_lds_bytes(c, k) <= _LDS_BYTES
    )
    return bmm_kernel_name(
        c["tile_m"],
        c["tile_n"],
        c["tile_k"],
        c["m_warp"],
        c["n_warp"],
        c["num_buffers"],
        preload=preload,
    )


@functools.lru_cache(maxsize=1024)
def _pick_bmm_mx32_kernel_name_exact(
    b: int, m: int, n: int, k: int, w_scale_32x32: bool = False
) -> str:
    """Heuristic batched mxfp8_32 config for a shape with no tuned row."""
    # A K that 128 does not divide (DeepSeek-V4.1's shared-expert down
    # projection has K = 576 at TP4) runs as a ragged last k-tile, so configs
    # are chosen for K rounded up to a whole block and must keep enough tiles.
    k_round = -(-k // BLOCK_K) * BLOCK_K
    cands = [
        c
        # 32-column weight-scale blocks: an N that 128 does not divide runs a
        # 32- or 64-wide tile instead of reading past the weight.
        for c in bmm_candidates(b, m, n, k_round, n_block=32)
        if c["tile_n"] % 32 == 0
        and mx32_lds_bytes(c, w_scale_32x32) <= _LDS_BYTES
        and (k == k_round or -(-k // c["tile_k"]) >= c["num_buffers"])
    ]
    if not cands:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] no batched mxfp8_32 kernel fits "
            f"B={b}, M={m}, N={n}, K={k}"
        )
    num_cu = get_cu_num() or 256

    def rank(c):
        # Waves times a workgroup's cost per K step: its MACs at ~128 per
        # operand byte, its operand bytes (tm + tn), and a fixed overhead.
        # Small M spreads the weight read over many workgroups; large M takes
        # the biggest tiles that fill whole waves. Ties: tile_k 512, three
        # buffers, fewer M warps. Fitted on MI455X over every candidate at
        # DeepSeek-V4.1's linear and wo_a shapes (M 1..8192, B 1/2/8).
        tm, tn = c["tile_m"], c["tile_n"]
        wgs = -(-m // tm) * (n // tn) * b
        cost = -(-wgs // num_cu) * (tm * tn / 128 + tm + tn + 256)
        return (
            cost,
            abs(c["tile_k"].bit_length() - 10),
            abs(c["num_buffers"] - 3),
            c["m_warp"],
        )

    c = min(cands, key=rank)
    return bmm_mx32_kernel_name(
        c["tile_m"],
        c["tile_n"],
        c["tile_k"],
        c["m_warp"],
        c["n_warp"],
        c["num_buffers"],
    )


@functools.cache
def _mx32_m_class_params() -> tuple[tuple[tuple[int, int | None], ...], bool]:
    """How M enters ``_pick_bmm_mx32_kernel_name_exact``.

    The pick reads M only through ``bmm_candidates`` -> ``kernel_fits_shape``
    on the non-compute, split-K 1, 1x1-cluster instances (M parity when an
    instance preshuffles A; ``ceil(M / tile_m)`` against ``_MAX_M_BLOCKS`` when
    ``tile_m < _LARGE_M_TILE_MIN``) and through its rank (``ceil(M / tile_m)``).
    So ``ceil(M / tile_m)`` per candidate tile_m -- saturated just past the
    block limit where that limit already rejects the tile -- plus the parity
    when it matters, determines the pick. Returns
    ``((tile_m, saturation or None), ...), parity_matters``.
    """
    from .gemm_tune.flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common import (
        _LARGE_M_TILE_MIN,
        _MAX_M_BLOCKS,
        is_compute_kernel,
        kernels_list,
    )

    tiles = set()
    parity = False
    for ki in kernels_list.values():
        if is_compute_kernel(ki) or ki.split_k != 1:
            continue
        if ki.cluster_m != 1 or ki.cluster_n != 1:
            continue
        tiles.add(ki.tile_m)
        parity = parity or bool(ki.a_preshuffle)
    params = tuple(
        (tm, _MAX_M_BLOCKS + 1 if tm < _LARGE_M_TILE_MIN else None)
        for tm in sorted(tiles)
    )
    return params, parity


# (b, n, k, w_scale_32x32, M class) -> kernel name. Prefill hands the GEMM a new
# M nearly every step; keying the heuristic on the M class instead of the exact
# M turns those into hits (a few hundred classes per weight shape vs. every M).
_MX32_PICK_BY_M_CLASS: dict = {}


def pick_bmm_mx32_kernel_name(
    b: int, m: int, n: int, k: int, w_scale_32x32: bool = False
) -> str:
    """Heuristic batched mxfp8_32 config for a shape with no tuned row.

    Same answer as ``_pick_bmm_mx32_kernel_name_exact(b, m, n, k, w_scale_32x32)``,
    memoised per M class (see ``_mx32_m_class_params``)."""
    params, parity = _mx32_m_class_params()
    m_class = tuple(
        (-(-m // tm) if sat is None else min(-(-m // tm), sat)) for tm, sat in params
    )
    key = (b, n, k, bool(w_scale_32x32), m_class, (m & 1) if parity else 0, m > 0)
    name = _MX32_PICK_BY_M_CLASS.get(key)
    if name is None:
        name = _pick_bmm_mx32_kernel_name_exact(b, m, n, k, w_scale_32x32)
        _MX32_PICK_BY_M_CLASS[key] = name
    return name


def _pick_bmm_mx32_cache_clear() -> None:
    _MX32_PICK_BY_M_CLASS.clear()
    _pick_bmm_mx32_kernel_name_exact.cache_clear()
    _mx32_m_class_params.cache_clear()


pick_bmm_mx32_kernel_name.cache_clear = _pick_bmm_mx32_cache_clear

# Untuned prefill-sized M runs the compute-bound 256x256 kernel: it fills the
# GPU with 256-row tiles, while decode-sized M keeps the generic batched kernel
# and its tuned rows. N%1024==0 uses cm1_cn4; other widths only
# switch to the compute kernel outside the short-K class if the grid fills two
# waves or an exact single wave (ctas >= 2*num_cu or ctas % num_cu == 0).
_BMM_MX32_COMPUTE_MIN_M = 1024  # exclusive
_BMM_MX32_COMPUTE_TILE_M = 256
_BMM_MX32_COMPUTE_TILE_N, _BMM_MX32_COMPUTE_TILE_K = 256, 128
_BMM_MX32_COMPUTE_CN = 4
_BMM_MX32_COMPUTE_CM = 4


def _bmm_mx32_compute_name(nb: int, cm: int, cn: int) -> str:
    return (
        f"{MX32_COMPUTE_WMMA_NAME_PREFIX}_t{_BMM_MX32_COMPUTE_TILE_M}"
        f"x{_BMM_MX32_COMPUTE_TILE_N}x{_BMM_MX32_COMPUTE_TILE_K}"
        f"_mw2_nw2_nb{nb}_sk1_cm{cm}_cn{cn}"
    )


def _bmm_grid_wave_ok(ctas: int, num_cu: int) -> bool:
    """Whether ``ctas`` fills at least two waves or an exact single wave."""
    return ctas >= 2 * num_cu or (ctas >= num_cu and ctas % num_cu == 0)


@functools.lru_cache(maxsize=1024)
def pick_bmm_mx32_compute_kernel_name(b: int, m: int, n: int, k: int) -> str | None:
    """Compute-bound kernelName for an untuned prefill-sized batched mxfp8_32
    shape, or None: M <= ``_BMM_MX32_COMPUTE_MIN_M`` (decode) and shapes the
    kernel cannot take keep the generic batched kernel."""
    if b < 1 or m <= _BMM_MX32_COMPUTE_MIN_M:
        return None
    tm, tn, tk = (
        _BMM_MX32_COMPUTE_TILE_M,
        _BMM_MX32_COMPUTE_TILE_N,
        _BMM_MX32_COMPUTE_TILE_K,
    )
    if n % tn or k % tk or k < 512:
        return None
    k_tiles = k // tk
    ctas = b * (-(-m // tm)) * (n // tn)
    num_cu = get_cu_num() or 256
    if n % (tn * _BMM_MX32_COMPUTE_CN) == 0:
        # Both stage four K tiles. Keep paired loads for short K or a grid
        # that fits in one CTA per CU. Larger long-K grids refill independently.
        nb = 4 if k_tiles >= 32 and ctas > num_cu else 2
        if k_tiles < nb or k_tiles % compute_kernel_k_pair(nb, tn, tm):
            return None
        return _bmm_mx32_compute_name(nb, 1, _BMM_MX32_COMPUTE_CN)
    if compute_kernel_k_tiles_class(k_tiles) == 0:
        return None
    if not _bmm_grid_wave_ok(ctas, num_cu):
        return None
    nb = 4
    if k_tiles < nb or k_tiles % compute_kernel_k_pair(nb, tn, tm):
        return None
    cn = next((c for c in (4, 2, 1) if n % (tn * c) == 0), 0)
    return _bmm_mx32_compute_name(nb, _BMM_MX32_COMPUTE_CM, cn) if cn else None


def _check_bmm_operands(
    tag: str, XQ: Tensor, WQ: Tensor, Out: Tensor, fused_fp8_out: bool = False
) -> tuple[int, int, int, int, str]:
    """Shared operand checks of the batched runners; returns (m, b, n, k, out).

    ``fused_fp8_out``: the GEMM quantizes its C tile to e4m3 in the epilogue, so
    ``Out`` is a 1-byte fp8 buffer. The returned out name stays ``bf16``: the
    quant reads values rounded to bf16, either from a bf16 C tile staged in LDS
    or, on the accumulator branch, from the accumulators rounded to bf16 in
    registers (no bf16 staging there).
    """
    if get_gfx() not in ("gfx1250", "gfx1250-strict"):
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] batched {tag} requires gfx1250, got {get_gfx()}"
        )
    if XQ.dim() != 3 or WQ.dim() != 3 or Out.dim() != 3:
        raise RuntimeError(
            "[FlyDSL gfx1250 bmm] XQ/WQ/Out must be 3-D, got "
            f"{tuple(XQ.shape)}, {tuple(WQ.shape)}, {tuple(Out.shape)}"
        )
    m, b, k = XQ.shape
    wb, n, wk = WQ.shape
    if (wb, wk) != (b, k):
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] WQ {tuple(WQ.shape)} does not match "
            f"XQ {tuple(XQ.shape)}; expected [{b}, N, {k}]"
        )
    if tuple(Out.shape) != (m, b, n):
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] Out must be [{m}, {b}, {n}], "
            f"got {tuple(Out.shape)}"
        )
    if XQ.element_size() != 1 or WQ.element_size() != 1:
        raise RuntimeError("[FlyDSL gfx1250 bmm] XQ/WQ must be 1-byte fp8 storage")
    if fused_fp8_out:
        if Out.element_size() != 1:
            raise RuntimeError(
                "[FlyDSL gfx1250 bmm] fused fp8 Out must be 1-byte e4m3 storage, "
                f"got {Out.dtype}"
            )
        out_dtype = "bf16"  # dtype the epilogue rounds C to before the e4m3 quant
    else:
        out_dtype = _OUT_DTYPE_NAME.get(Out.dtype)
        if out_dtype is None:
            raise RuntimeError(
                f"[FlyDSL gfx1250 bmm] unsupported out dtype {Out.dtype}; expected "
                "bf16/fp16"
            )
    if XQ.stride() != (b * k, k, 1):
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] XQ must be contiguous [M,B,K], got strides "
            f"{tuple(XQ.stride())}"
        )
    if Out.stride() != (b * n, n, 1):
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] Out must be contiguous [M,B,N], got strides "
            f"{tuple(Out.stride())}"
        )
    if not WQ.is_contiguous():
        raise RuntimeError("[FlyDSL gfx1250 bmm] WQ must be contiguous")
    return m, b, n, k, out_dtype


@functools.lru_cache(maxsize=1024)
def fused_quant_kernel_ok(
    name: str, n: int | None = None, *, w_scale_32x32: bool
) -> bool:
    """Whether :func:`run_bmm_a8w8_mxfp8_32_gfx1250` can run ``name`` with
    the fused quant (``y_scale_out``): a valid batched mxfp8_32 kernel with
    whole cluster columns when ``n`` is given, or an mxfp8_32 compute kernel in
    ``COMPUTE_A8W8_PROFILES`` with split_k 1, valid cluster, ``n_grid_ok``
    (including ``cluster_n_pads`` for 32x32 ``w_scale``) when ``n`` is given,
    no persistent tiles, power-of-two ``m_run_cap >= 1``, row-major A/A-scale,
    no ``_cv``/``_rn``/``_xcd``/``_nm``, and valid ``_l2pf`` when requested."""
    if is_compute_wmma_kernel_name(name):
        cfg = parse_mxfp8_32_wmma_kernel_name(name)
        return (
            cfg is not None
            and (
                cfg["tile_m"],
                cfg["tile_n"],
                cfg["tile_k"],
                cfg["m_warp"],
                cfg["n_warp"],
                cfg["num_buffers"],
            )
            in COMPUTE_A8W8_PROFILES
            and cfg["split_k"] == 1
            and cluster_dims_valid(cfg["cluster_m"], cfg["cluster_n"])
            and (
                n is None
                or n_grid_ok(
                    n,
                    cfg["tile_n"],
                    cfg["cluster_n"],
                    cfg["split_k"],
                    cfg["persistent_n_tiles"],
                    w_scale_32x32,
                )
            )
            and cfg["persistent_n_tiles"] == 1
            and cfg["m_run_cap"] >= 1
            and (cfg["m_run_cap"] & (cfg["m_run_cap"] - 1)) == 0
            and not cfg["a_preshuffle"]
            and not cfg["a_scale_preshuffled"]
            and not cfg["c_vmem_store"]
            and not cfg["rotate_n"]
            and not cfg["xcd_swizzle"]
            and not cfg["n_major"]
            and (
                not cfg["l2_prefetch"]
                or compute_l2_prefetch_cfg_valid(
                    cfg["tile_m"],
                    w_scale_32x32=w_scale_32x32,
                    a_preshuffle=cfg["a_preshuffle"],
                    persistent_n_tiles=cfg["persistent_n_tiles"],
                    split_k=cfg["split_k"],
                    n_major=cfg["n_major"],
                )
            )
        )
    cfg, err = _parse_bmm_mx32_kernel_name_cached(name)
    return err is None and (n is None or n_grid_ok(n, cfg["tile_n"], cfg["cluster_n"]))


_placed_launcher = None


def _run_placed_projection(
    XQ,
    WQ,
    x_scale,
    w_scale,
    Out,
    y_scale_out,
    stock,
    output,
    *,
    gate=False,
    act_limit=10.0,
):
    """Try the decode-only JIT without changing the stock launcher or its ABI."""
    global _placed_launcher
    profile = os.getenv("AITER_DSV41_PROFILE")
    if (
        profile not in ("tp4_c16", "dep4")
        or not XQ.is_cuda
        or torch.version.hip is None
    ):
        return False
    m, b, k = XQ.shape
    shape = tuple(WQ.shape)
    if len(shape) != 3 or shape[0] != b or shape[2] != k:
        return False
    if (
        any(t.device != XQ.device for t in (WQ, Out, x_scale, w_scale))
        or (y_scale_out is not None and y_scale_out.device != XQ.device)
        or get_gfx_runtime_device(XQ.device.index) != "gfx1250"
    ):
        return False
    n = shape[1]
    fused = y_scale_out is not None
    c16 = profile == "tp4_c16"
    if c16:
        if gate or not 18 <= m <= 96 or os.getenv("AITER_C16_PHASE2", "1") != "1":
            return False
        from . import c16_phase2

        if not c16_phase2.active() or fused != (shape == (2, 1024, 4096)):
            return False
        entry = c16_phase2.attention_config(WQ, m)
        if entry is None:
            return False
        name, dist = entry
    else:
        if not 6 <= m <= 768 or os.getenv("AITER_DEP4_PHASE2", "1") != "1":
            return False
        from . import dep4

        # The full-model indexer (1,8192,1280) is not Flash's indexer.
        if (
            not dep4.active()
            or (shape == dep4._GATE) != gate
            or shape
            not in (
                dep4._Q,
                dep4._IDX_FLASH,
                dep4._O,
                dep4._A,
                dep4._QKV,
                dep4._DOWN,
                dep4._GATE,
            )
        ):
            return False
        name = dep4.projection_name(WQ, m, fused, stock, _parse_placed_mx32_kernel_name)
    if not name:
        return False

    cfg = _parse_placed_mx32_kernel_name(name)
    if not cfg or n % (2 * cfg["tile_n"]) or k % cfg["tile_k"]:
        return False
    partial = bool(n % (8 * cfg["tile_n"]))
    if gate and (
        not partial
        or act_limit <= 0.0
        or (cfg["tile_n"], cfg["tile_k"], cfg["n_warp"]) != (128, 256, 2)
    ):
        return False
    if partial and (c16 or tuple(WQ.shape) not in (dep4._QKV, dep4._GATE)):
        return False
    # Every tensor is passed as a byte pointer. The layer, M, strides, mask
    # and slot are runtime values, never part of the compiled specialization.
    if not c16:
        dist = dep4.prefetch_for(m, tuple(WQ.shape))
    spec = (
        (XQ.device.index, c16, b, name, output, fused, dist)
        if dist
        else (XQ.device.index, c16, b, name, output, fused)
    )
    if gate:
        spec += ("partial", True, float(act_limit))
    elif partial:
        spec += ("partial", False)
    preparing = c16_phase2.preparing() if c16 else dep4.preparing()
    launcher = _placed_launcher
    if not preparing and launcher is not None:
        # Match the per-device handle cache used by tensor_shim._run_compiled.
        from .kernels.tensor_shim import _launcher_on

        launcher = _launcher_on(launcher, XQ.device.index)
    handles = getattr(launcher, "_cf_by_specialization", {}) or {}
    if not preparing and handles.get(spec) is None:
        if c16:
            c16_phase2.projection_miss(XQ.device.index, name)
        else:
            dep4.note_fallback("uncompiled_spec", WQ.shape, m)
        return False
    if c16:
        placed = c16_phase2.attention_args(WQ, m, name, cfg)
        if placed is None:
            return False
        weight, mask, slot = placed
    else:
        placed = dep4.resolve(WQ, m, fused, stock, _parse_placed_mx32_kernel_name)
        if placed is None:
            return False
        _, weight, mask, slot = placed
    if _placed_launcher is None:
        from .kernels.gemm_a8w8_iod4_gfx1250 import launch_gemm_a8w8_iod4

        _placed_launcher = launch_gemm_a8w8_iod4
    if gate:
        extra_pf = (dist, partial, True, float(act_limit))
    elif partial:
        extra_pf = (dist, partial, False)
    else:
        extra_pf = (dist,) if dist else ()
    _run_compiled(
        _placed_launcher,
        _ptr_arg(Out),
        _ptr_arg(XQ),
        _ptr_arg(weight),
        _ptr_arg(x_scale),
        _ptr_arg(w_scale),
        m,
        _fx.Stream(torch.cuda.current_stream(device=XQ.device)),
        n,
        k,
        b * (k // MX32_BLOCK_K),
        b * k,
        n // 2 if gate else b * n,
        cfg["tile_m"],
        cfg["tile_n"],
        cfg["tile_k"],
        cfg["m_warp"],
        cfg["n_warp"],
        int(output == "f16"),
        cfg["num_buffers"],
        b,
        _ptr_arg(y_scale_out if fused else Out),
        fused,
        cfg.get("pipelined", 0),
        c16,
        mask,
        _ptr_arg(slot),
        *extra_pf,
        specialization_key=spec,
    )
    if not c16:
        dep4.note_hit(WQ.shape, m, dist)
    return True


def run_bmm_a8w8_mxfp8_32_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str | None = None,
    w_scale_32x32: bool = False,
    y_scale_out: Tensor | None = None,
) -> Tensor:
    """Run the batched mxfp8_32 GEMM; writes into ``Out`` and returns it.

    ``w_scale_32x32`` selects the raw ``[B, N//32, K//32]`` block scale; else
    w_scale is the n32k4-shuffled 1x32 ``[B, N, K//32]`` (see module doc).

    ``y_scale_out``: when given, the epilogue writes the output group-32
    MXFP8-quantized (e4m3) instead of bf16 -- ``Out`` is then the e4m3 ``[M,B,N]``
    buffer and ``y_scale_out`` the row-major ``[M, (B*N)//32]`` e8m0 scale, the
    ``(x, x_scale)`` pair a downstream native-quant GEMM reads. Bit-matches a
    standalone ATOM ``quantize_fp8`` of the bf16 output.

    Without ``kernel_name``, a prefill-sized M runs the compute-bound kernel
    (``pick_bmm_mx32_compute_kernel_name``), fused quant included.
    """
    fused = y_scale_out is not None
    m, b, n, k, out_dtype = _check_bmm_operands(
        "mxfp8_32", XQ, WQ, Out, fused_fp8_out=fused
    )
    if fused:
        gn32 = b * n // 32
        if y_scale_out.element_size() != 1 or y_scale_out.numel() != m * gn32:
            raise RuntimeError(
                f"[FlyDSL gfx1250 bmm] y_scale_out must be {m * gn32} e8m0 bytes "
                f"([M, (B*N)//32]), got {tuple(y_scale_out.shape)} {y_scale_out.dtype}"
            )
    _lazy_import()
    if n % 32 or k % MX32_BLOCK_K:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] mxfp8_32 needs N%32==0 and K%{MX32_BLOCK_K}==0, "
            f"got N={n}, K={k}"
        )
    if k % BLOCK_K and not w_scale_32x32:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] K={k} is not a multiple of {BLOCK_K}; a ragged "
            "last k-tile needs the row-major 32x32 w_scale (an n32k4 scale does "
            "not keep its leading K contiguous)"
        )
    k_blocks = k // MX32_BLOCK_K
    _check_e8m0(x_scale, "x_scale", "FlyDSL gfx1250 bmm", (m, b, k_blocks))
    w_shape = (b, n // 32, k_blocks) if w_scale_32x32 else (b, n, k_blocks)
    _check_e8m0(w_scale, "w_scale", "FlyDSL gfx1250 bmm", w_shape)

    name = (
        kernel_name
        or pick_bmm_mx32_compute_kernel_name(b, m, n, k)
        or pick_bmm_mx32_kernel_name(b, m, n, k, w_scale_32x32)
    )
    if w_scale_32x32 and WQ.is_cuda:
        profile = os.getenv("AITER_DSV41_PROFILE")
        if (profile == "tp4_c16" and 18 <= m <= 96) or (
            profile == "dep4" and 6 <= m <= 768
        ):
            with torch.cuda.device(WQ.device):
                if _run_placed_projection(
                    XQ, WQ, x_scale, w_scale, Out, y_scale_out, name, out_dtype
                ):
                    return Out
    if is_compute_wmma_kernel_name(name):
        if fused and not fused_quant_kernel_ok(name, w_scale_32x32=w_scale_32x32):
            raise ValueError(
                f"[FlyDSL gfx1250 bmm] compute kernel {name!r} has no fused quant "
                "epilogue (see fused_quant_kernel_ok: needs a supported profile, "
                "split_k 1, valid cluster, no persistent tiles, power-of-two "
                "_mr, row-major A/A-scale, no _cv/_rn/_xcd/_nm, and valid "
                "_l2pf if enabled); drop y_scale_out or pick another kernel"
            )
        if m:
            from aiter.utility import dtypes

            run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
                XQ[:, 0],
                WQ[0],
                x_scale[:, 0].view(dtypes.fp8_e8m0),
                w_scale[0].view(dtypes.fp8_e8m0),
                Out[:, 0],
                name,
                w_scale_32x32=w_scale_32x32,
                batch=b,
                y_scale_out=y_scale_out,
            )
        return Out
    cfg, err = _parse_bmm_mx32_kernel_name_cached(name)
    if err is not None:
        raise ValueError(err)
    tile_m, tile_n, tile_k = cfg["tile_m"], cfg["tile_n"], cfg["tile_k"]
    cm, cn = cfg["cluster_m"], cfg["cluster_n"]
    if m > 0 and cm > 1:
        cm = resolve_cluster_m(m, tile_m, cm) or 1
    k_tail = k % tile_k != 0
    if not n_grid_ok(n, tile_n, cn):
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] {name!r} needs N={n} to be a multiple of "
            f"tile_n*cluster_n={tile_n}*{cn}"
        )
    if k_tail and not w_scale_32x32:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] {name!r} needs K%{tile_k}==0 or a 32x32 "
            f"w_scale for a ragged K, got K={k}"
        )
    k_tiles = -(-k // tile_k)
    if k_tiles < cfg["num_buffers"]:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] {name!r} needs >= {cfg['num_buffers']} K-tiles, "
            f"got {k_tiles}"
        )
    if m == 0:
        return Out

    k_pipe = cfg["k_pipe"]
    b_nt = bool(cfg["b_nt"])
    out_is_f16 = 1 if out_dtype == "f16" else 0
    bmm_spec = (
        tile_m,
        tile_n,
        tile_k,
        cfg["m_warp"],
        cfg["n_warp"],
        out_is_f16,
        cfg["num_buffers"],
        cm,
        cn,
        True,  # is_mxscale
        MX32_BLOCK_K,
        1,  # split_k
        True,  # batched
        0,  # preload_ks
        False,  # a_preshuffle
        False,  # a_scale_preshuffled
        bool(w_scale_32x32),
        k_tail,
        fused,  # fuse_quant_out
        k_pipe,
        b_nt,
        cfg["pipelined"],
    )
    # Cached CompiledFunction per constexpr set; see _run_compiled.
    _run_compiled(
        gemm_a8w8_launcher.lazy(),
        _ptr_arg(Out),
        _ptr_arg(XQ),
        _ptr_arg(WQ),
        _ptr_arg(x_scale),
        _ptr_arg(w_scale),
        m,
        _fx.Stream(torch.cuda.current_stream(device=XQ.device)),
        n,
        k,
        b * k_blocks,  # stride_ascale_k: x_scale row stride, [M, B, K//32]
        b * k,  # lda: XQ is [M, B, K]
        b * n,  # ldc: Out is [M, B, N]
        tile_m,
        tile_n,
        tile_k,
        cfg["m_warp"],
        cfg["n_warp"],
        out_is_f16,
        cfg["num_buffers"],
        cm,
        cn,
        True,  # is_mxscale
        MX32_BLOCK_K,
        1,  # split_k
        True,  # batched
        0,  # preload_ks
        b,
        False,  # a_preshuffle
        False,  # a_scale_preshuffled
        bool(w_scale_32x32),
        k_tail,
        _ptr_arg(y_scale_out) if fused else _ptr_arg(Out),  # arg_scale_out
        fused,  # fuse_quant_out
        k_pipe,
        b_nt,
        False,  # gate_up
        0.0,  # swiglu_limit
        False,  # swiglu_oai
        False,  # fuse_act_mul
        0.0,  # act_limit
        cfg["pipelined"],
        specialization_key=bmm_spec,
    )
    return Out


def run_bmm_a8w8_mxfp8_128_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str | None = None,
) -> Tensor:
    """Run the batched mxfp8_128 GEMM; writes into ``Out`` and returns it."""
    m, b, n, k, out_dtype = _check_bmm_operands("mxfp8_128", XQ, WQ, Out)
    _lazy_import()
    if n % BLOCK_N or k % BLOCK_K:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] N/K must be multiples of {BLOCK_N}/{BLOCK_K}, "
            f"got N={n}, K={k}"
        )

    k_blocks = k // BLOCK_K
    _check_e8m0(x_scale, "x_scale", "FlyDSL gfx1250 bmm", (m, b, k_blocks))
    _check_e8m0(w_scale, "w_scale", "FlyDSL gfx1250 bmm", (b, n // BLOCK_N, k_blocks))

    name = kernel_name or pick_bmm_kernel_name(b, m, n, k)
    cfg = parse_bmm_kernel_name(name)
    if cfg is None:
        raise ValueError(f"[FlyDSL gfx1250 bmm] unrecognised kernelName: {name!r}")
    if cfg["split_k"] != 1 or cfg["cluster_m"] != 1 or cfg["cluster_n"] != 1:
        raise ValueError(
            f"[FlyDSL gfx1250 bmm] split-K / clusters are not supported on the "
            f"batched path, got {name!r}"
        )
    tile_n, tile_k = cfg["tile_n"], cfg["tile_k"]
    preload_ks = k_blocks if cfg["preload"] else 0
    if preload_ks:
        need = preload_lds_bytes(cfg, k)
        if need > _LDS_BYTES:
            raise RuntimeError(
                f"[FlyDSL gfx1250 bmm] {name!r} needs {need} B of LDS with the "
                f"K={k} scale panels, over the {_LDS_BYTES} B budget"
            )
    if n % tile_n or k % tile_k:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] {name!r} needs N%{tile_n}==0 and K%{tile_k}==0, "
            f"got N={n}, K={k}"
        )
    if k // tile_k < cfg["num_buffers"]:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] {name!r} needs >= {cfg['num_buffers']} K-tiles, "
            f"got {k // tile_k}"
        )

    bmm_spec = (
        cfg["tile_m"],
        tile_n,
        tile_k,
        cfg["m_warp"],
        cfg["n_warp"],
        1 if out_dtype == "f16" else 0,
        cfg["num_buffers"],
        1,  # cluster_m
        1,  # cluster_n
        True,  # is_mxscale
        BLOCK_K,
        1,  # split_k
        True,  # batched
        preload_ks,
        False,  # a_preshuffle
    )
    # Cached CompiledFunction per constexpr set; see _run_compiled.
    _run_compiled(
        gemm_a8w8_launcher.lazy(),
        _ptr_arg(Out),
        _ptr_arg(XQ),
        _ptr_arg(WQ),
        _ptr_arg(x_scale),
        _ptr_arg(w_scale),
        m,
        _fx.Stream(torch.cuda.current_stream(device=XQ.device)),
        n,
        k,
        b * k_blocks,  # stride_ascale_k: x_scale row stride, [M, B, K//128]
        b * k,  # lda: XQ is [M, B, K]
        b * n,  # ldc: Out is [M, B, N]
        cfg["tile_m"],
        tile_n,
        tile_k,
        cfg["m_warp"],
        cfg["n_warp"],
        1 if out_dtype == "f16" else 0,
        cfg["num_buffers"],
        1,  # cluster_m
        1,  # cluster_n
        True,  # is_mxscale
        BLOCK_K,
        1,  # split_k
        True,  # batched
        preload_ks,
        b,
        False,  # a_preshuffle
        False,  # a_scale_preshuffled
        False,  # b_scale_32x32
        False,  # k_tail
        _ptr_arg(Out),  # arg_scale_out
        specialization_key=bmm_spec,
    )
    return Out


_GFX1250_ARCHS = ("gfx1250", "gfx1250-strict")
_FP8_STORAGE = (torch.float8_e4m3fn, torch.uint8)
_E8M0_STORAGE = (torch.float8_e8m0fnu, torch.uint8)
_GATE_UP_COMPUTE_PROFILES = (
    (256, 256, 128, 2, 2, 4),
    (256, 256, 128, 2, 2, 2),
    (256, 128, 128, 2, 2, 4),
    (192, 128, 128, 2, 2, 3),
    (128, 128, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 3),
)
_GATE_UP_COMPUTE_HEURISTIC_PROFILES = (
    (128, 128, 128, 2, 2, 4),
    (192, 128, 128, 2, 2, 3),
    (128, 256, 128, 2, 2, 3),
    (256, 256, 128, 2, 2, 4),
)


def _gate_up_silu_tiles_shape(cfg: dict[str, int], n2: int, k: int) -> bool:
    """Whether a fused-epilogue config tiles a [n2, k] gate_up weight."""
    return (
        n2 > 0
        and n2 % 128 == 0
        and (n2 // 2) % (cfg["tile_n"] // 2) == 0
        and k > 0
        and k % cfg["tile_k"] == 0
        and k // cfg["tile_k"] >= cfg["num_buffers"]
    )


def _parse_gate_up_silu_kernel(name: str) -> tuple[bool, dict[str, int]] | None:
    """Parse a bmm or compute_wmma mxfp8_32 kernel name eligible for fused gate_up."""
    if is_compute_wmma_kernel_name(name):
        cfg = parse_mxfp8_32_wmma_kernel_name(name)
        if (
            cfg is not None
            and cfg["split_k"] == 1
            and cfg.get("persistent_n_tiles", 1) == 1
            and not cfg.get("a_preshuffle", False)
            and not cfg["l2_prefetch"]
            and cfg["tile_n"] % 64 == 0
            and (
                cfg["tile_m"],
                cfg["tile_n"],
                cfg["tile_k"],
                cfg["m_warp"],
                cfg["n_warp"],
                cfg["num_buffers"],
            )
            in _GATE_UP_COMPUTE_PROFILES
        ):
            return True, cfg
        return None
    cfg = parse_bmm_mx32_kernel_name(name)
    # A trailing ``_pl`` (software-pipelined K loop) does not combine with the
    # fused SwiGLU epilogue; see gemm_a8w8_pipelined_valid.
    if (
        cfg is not None
        and cfg["split_k"] == 1
        and cfg["cluster_m"] == 1
        and cfg["cluster_n"] == 1
        and cfg["tile_n"] % 64 == 0
        and not cfg["pipelined"]
    ):
        return False, cfg
    return None


def gate_up_silu_kernel_ok(name: str | None) -> bool:
    """Whether a bmm or compute_wmma mxfp8_32 kernelName can run the fused
    gate_up SwiGLU + MXFP8 epilogue."""
    if not isinstance(name, str) or not name:
        return False
    return _parse_gate_up_silu_kernel(name) is not None


@torch.compiler.assume_constant_result
def _gate_up_silu_device_ok() -> bool:
    try:
        return get_gfx_runtime() in _GFX1250_ARCHS
    except (RuntimeError, KeyError, AssertionError, ValueError):
        return False


def gate_up_silu_supported(n2: int, k: int) -> bool:
    """Whether the fused gate_up + SwiGLU + MXFP8 quant op supports a [2*I, K]
    weight on this device (gfx1250, 2*I % 128 == 0, K >= 256 and K % 128 == 0)."""
    if not _gate_up_silu_device_ok():
        return False
    return n2 > 0 and n2 % 128 == 0 and k >= 2 * BLOCK_K and k % BLOCK_K == 0


def _pick_gate_up_compute_heuristic(m: int, n2: int, k: int, num_cu: int) -> str | None:
    """Generic cluster-multicast compute_wmma heuristic for compute-bound M."""
    if m < 384 or k < 512 or n2 < 256:
        return None
    best = None
    for tm, tn, tk, mw, nw, nb in _GATE_UP_COMPUTE_HEURISTIC_PROFILES:
        if m < tm or n2 % tn != 0 or k % tk != 0 or k // tk < nb:
            continue
        gx = -(-m // tm)
        gy = n2 // tn
        cn = 1
        for cand_cn in (4, 3, 2, 1):
            if gy >= cand_cn and gy % cand_cn == 0:
                cn = cand_cn
                break
        else:
            for cand_cn in (4, 3, 2, 1):
                if gy >= cand_cn and (-(-gy // cand_cn) * cand_cn - gy) <= max(
                    1, gy // 8
                ):
                    cn = cand_cn
                    break
        cm = 1
        for cand_cm in (4, 2, 1):
            if cand_cm * cn <= 8 and gx >= cand_cm and gx % cand_cm == 0:
                cm = cand_cm
                break
        else:
            if 2 * cn <= 8 and gx >= 2:
                cm = 2
        wgs = (-(-gx // cm) * cm) * (-(-gy // cn) * cn)
        waves = -(-wgs // num_cu)
        mcast = (cm * cn) ** 0.5
        cost = waves * (tm * tn / 128.0 + (tm + tn) / mcast + 192.0)
        key = (cost, -tm * tn, -cm * cn)
        if best is None or key < best[0]:
            name = (
                f"{MX32_COMPUTE_WMMA_NAME_PREFIX}_t{tm}x{tn}x{tk}"
                f"_mw{mw}_nw{nw}_nb{nb}_sk1_cm{cm}_cn{cn}"
            )
            best = (key, name)
    return None if best is None else best[1]


@functools.lru_cache(maxsize=2048)
def _pick_gate_up_silu_heuristic(m: int, n2: int, k: int, num_cu: int) -> str:
    """Generic geometry heuristic for fused gate_up when no compatible tuned
    CSV row exists: compute_wmma for compute-bound M, else main's bmm wave-cost
    model restricted to tile_n % 64 == 0."""
    comp = _pick_gate_up_compute_heuristic(m, n2, k, num_cu)
    if comp is not None:
        return comp
    cands = [
        c
        for c in bmm_candidates(1, m, n2, k, n_block=64)
        if c["tile_n"] % 64 == 0
        and mx32_lds_bytes(c, True) <= _LDS_BYTES
        and k % c["tile_k"] == 0
        and k // c["tile_k"] >= c["num_buffers"]
    ]
    if not cands:
        raise RuntimeError(
            f"[FlyDSL gfx1250 gate_up silu] no kernel fits M={m}, N2={n2}, K={k}"
        )

    def rank(c):
        tm, tn = c["tile_m"], c["tile_n"]
        wgs = -(-m // tm) * (n2 // tn)
        cost = -(-wgs // num_cu) * (tm * tn / 128 + tm + tn + 256)
        return (
            cost,
            -c["tile_k"] if m <= 128 else abs(c["tile_k"].bit_length() - 10),
            abs(c["num_buffers"] - 3),
            -c["m_warp"] if m >= 32 else c["m_warp"],
        )

    c = min(cands, key=rank)
    return bmm_mx32_kernel_name(
        c["tile_m"],
        c["tile_n"],
        c["tile_k"],
        c["m_warp"],
        c["n_warp"],
        c["num_buffers"],
    )


_GATE_UP_SILU_CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "gate_up_silu_mxfp8_tuned_gemm.csv"
)


@functools.cache
def _load_gate_up_silu_tuned() -> tuple[dict, frozenset]:
    """Load dedicated fused gate_up tuned rows as ``({(gfx, cu, M, N, K, blk): row}, nk_set)``."""
    table: dict = {}
    if not _GATE_UP_SILU_CSV_PATH.is_file():
        return table, frozenset()
    with _GATE_UP_SILU_CSV_PATH.open("r", newline="") as f:
        for row in csv.DictReader(f):
            key = (
                row["gfx"].strip(),
                int(row["cu_num"]),
                int(row["M"]),
                int(row["N"]),
                int(row["K"]),
                row["w_scale_block"].strip(),
            )
            us = float(row.get("us", "inf") or "inf")
            prev = table.get(key)
            if prev is None or us < float(prev.get("us", "inf") or "inf"):
                table[key] = row
    nk_set = frozenset((k[0], k[1], k[3], k[4], k[5]) for k in table)
    return table, nk_set


def _gate_up_silu_dedicated_tuned(m: int, n2: int, k: int) -> str | None:
    """Look up a dedicated tuned row in ``gate_up_silu_mxfp8_tuned_gemm.csv``."""
    from aiter.jit.utils.build_targets import base_gfx_arch

    from ..gemm_op_common import find_padded_m_row

    table, nk_set = _load_gate_up_silu_tuned()
    if not table:
        return None
    gfx = get_gfx_runtime()
    cu_num = get_cu_num()
    if base_gfx_arch(gfx) != gfx and gfx not in {key[0] for key in nk_set}:
        gfx = base_gfx_arch(gfx)
    if (gfx, cu_num, n2, k, "32x32") not in nk_set:
        return None
    row, _ = find_padded_m_row(
        table,
        lambda pm: (gfx, cu_num, pm, n2, k, "32x32"),
        m,
        n2,
        k,
    )
    if row is None or row.get("libtype") != "flydsl":
        return None
    name = str(row["kernelName"]).strip()
    parsed = _parse_gate_up_silu_kernel(name)
    if parsed is None:
        return None
    is_compute, cfg = parsed
    if is_compute and m < cfg["tile_m"]:
        return None
    if not _gate_up_silu_tiles_shape(cfg, n2, k):
        return None
    return name


def _gate_up_silu_tuned_kernel(m: int, n2: int, k: int) -> str | None:
    """Pick a tuned fused gate_up kernel from the dedicated tuned CSV first,
    then fall back to main's tuned mxscale bpreshuffle CSV when compatible."""
    dedicated = _gate_up_silu_dedicated_tuned(m, n2, k)
    if dedicated is not None:
        return dedicated
    from ..gemm_op_a8w8 import get_mxscale_bpreshuffle_config

    row = get_mxscale_bpreshuffle_config(m, n2, k, "32x32")
    if row is None or row.get("libtype") != "flydsl":
        return None
    name = str(row["kernelName"])
    parsed = _parse_gate_up_silu_kernel(name)
    if parsed is None:
        return None
    _, cfg = parsed
    if not _gate_up_silu_tiles_shape(cfg, n2, k):
        return None
    return name


def gate_up_silu_kernel_for(m: int, n2: int, k: int) -> str | None:
    """Pick the fused gate_up kernelName for [m, k] x [n2, k]: reuses main's
    tuned mxscale bpreshuffle CSV row when compatible, else falls back to the
    generic geometry heuristic. Returns None if unsupported."""
    if m < 1 or not gate_up_silu_supported(n2, k):
        return None
    tuned = _gate_up_silu_tuned_kernel(m, n2, k)
    if tuned is not None:
        return tuned
    num_cu = get_cu_num() or 256
    return _pick_gate_up_silu_heuristic(m, n2, k, num_cu)


def gate_up_silu_limit(swiglu_limit: float) -> float:
    with np.errstate(over="ignore"):
        f = np.float32(swiglu_limit)
    if not f >= 0:
        raise ValueError(
            "[FlyDSL gfx1250 gate_up silu] swiglu_limit must be >= 0 "
            f"(0 = no clamp), got {swiglu_limit!r}"
        )
    if not (np.isfinite(f) and f > 0):
        return 0.0
    return float(swiglu_limit)


def _launch_gate_up_silu_mxfp8_32_kernel(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    y_scale_out: Tensor,
    limit: float,
    name: str,
    *,
    allow_placement: bool = False,
) -> Tensor:
    tag = "[FlyDSL gfx1250 gate_up silu]"
    m, k = XQ.shape
    n2 = WQ.shape[0]
    inter = n2 // 2
    parsed = _parse_gate_up_silu_kernel(name)
    if parsed is None:
        raise ValueError(f"{tag} unsupported kernel {name!r}")
    is_compute, cfg = parsed
    tile_n, tile_k = cfg["tile_n"], cfg["tile_k"]
    if not _gate_up_silu_tiles_shape(cfg, n2, k):
        raise RuntimeError(f"{tag} {name!r} does not tile I={inter}, K={k}")
    tensors = (XQ, WQ, x_scale, w_scale, Out, y_scale_out)
    if any(t.device != XQ.device for t in tensors):
        raise RuntimeError(f"{tag} all operands must be on {XQ.device}")
    if any(t.data_ptr() % 16 for t in tensors):
        raise RuntimeError(f"{tag} operand base pointers must be 16-byte aligned")
    gfx = get_gfx_runtime()
    if gfx not in _GFX1250_ARCHS:
        raise RuntimeError(f"{tag} requires gfx1250, got {gfx}")
    _lazy_import()
    k_blocks = k // MX32_BLOCK_K
    _check_e8m0(x_scale, "x_scale", "FlyDSL gfx1250 gate_up silu", (m, k_blocks))
    _check_e8m0(w_scale, "w_scale", "FlyDSL gfx1250 gate_up silu", (n2 // 32, k_blocks))
    if m == 0:
        return Out
    # Only the default, clamped DEP4 decode path may replace the validated
    # stock launch. The singleton batch views keep the original storage.
    if (
        allow_placement
        and limit > 0.0
        and XQ.is_cuda
        and 6 <= m <= 768
        and os.getenv("AITER_DSV41_PROFILE") == "dep4"
    ):
        from . import dep4

        if dep4.active() and (1, n2, k) == dep4._GATE:
            with torch.cuda.device(XQ.device):
                if _run_placed_projection(
                    XQ.unsqueeze(1),
                    WQ.unsqueeze(0),
                    x_scale,
                    w_scale,
                    Out,
                    y_scale_out,
                    name,
                    "bf16",
                    gate=True,
                    act_limit=limit,
                ):
                    return Out
    stream = _fx.Stream(torch.cuda.current_stream(device=XQ.device))
    if is_compute:
        from .mxfp8_bpreshuffle_gemm_gfx1250 import (
            _gemm_a8w8_compute_bound_launcher,
            resolve_cluster_m,
        )

        tile_m = cfg["tile_m"]
        cm_cfg = cfg["cluster_m"]
        cn = cfg["cluster_n"]
        cm = resolve_cluster_m(m, tile_m, cm_cfg) or cm_cfg
        use_cluster = cm * cn > 1
        k_tiles_class = compute_kernel_k_tiles_class(k // tile_k)
        m_run_cap = cfg.get("m_run_cap", 32)
        xcd_swizzle = cfg.get("xcd_swizzle", 0)
        n_major = bool(cfg.get("n_major", False))
        spec = (
            "gate_up_silu_compute",
            XQ.device.index,
            tile_m,
            tile_n,
            tile_k,
            cfg["m_warp"],
            cfg["n_warp"],
            0,  # out_is_f16
            cfg["num_buffers"],
            use_cluster,
            cn,
            MX32_BLOCK_K,
            1,  # split_k
            False,  # a_preshuffle
            1,  # persistent_n_tiles
            False,  # fused_splitk
            False,  # a_scale_preshuffled
            k_tiles_class,
            True,  # b_scale_32x32
            False,  # batched
            True,  # fuse_quant_out
            m_run_cap,
            False,  # c_vmem_store
            xcd_swizzle,
            False,  # rotate_n
            n_major,
            True,  # fuse_act_mul
            limit,
            False,  # l2_prefetch
        )
        _run_compiled(
            _gemm_a8w8_compute_bound_launcher.lazy(),
            _ptr_arg(Out),
            _ptr_arg(XQ),
            _ptr_arg(WQ),
            _ptr_arg(x_scale),
            _ptr_arg(w_scale),
            m,
            stream,
            n2,
            k,
            k_blocks,
            k,  # lda
            inter,  # ldc
            _ptr_arg(y_scale_out),
            cm,
            tile_m,
            tile_n,
            tile_k,
            cfg["m_warp"],
            cfg["n_warp"],
            0,  # out_is_f16
            cfg["num_buffers"],
            use_cluster,
            cn,
            MX32_BLOCK_K,
            1,  # split_k
            False,  # a_preshuffle
            1,  # persistent_n_tiles
            False,  # fused_splitk
            False,  # a_scale_preshuffled
            k_tiles_class,
            True,  # b_scale_32x32
            False,  # batched
            1,  # batch
            True,  # fuse_quant_out
            m_run_cap,
            False,  # c_vmem_store
            xcd_swizzle,
            False,  # rotate_n
            n_major,
            True,  # fuse_act_mul
            limit,
            False,  # l2_prefetch
            specialization_key=spec,
        )
        return Out
    k_pipe = cfg["k_pipe"]
    b_nt = bool(cfg["b_nt"])
    spec = (
        "gate_up_silu",
        XQ.device.index,
        cfg["tile_m"],
        tile_n,
        tile_k,
        cfg["m_warp"],
        cfg["n_warp"],
        cfg["num_buffers"],
        k_pipe,
        b_nt,
        limit,
    )
    _run_compiled(
        gemm_a8w8_launcher.lazy(),
        _ptr_arg(Out),
        _ptr_arg(XQ),
        _ptr_arg(WQ),
        _ptr_arg(x_scale),
        _ptr_arg(w_scale),
        m,
        stream,
        n2,
        k,
        k_blocks,
        k,  # lda
        inter,  # ldc
        cfg["tile_m"],
        tile_n,
        tile_k,
        cfg["m_warp"],
        cfg["n_warp"],
        0,  # out_is_f16
        cfg["num_buffers"],
        1,  # cluster_m
        1,  # cluster_n
        True,  # is_mxscale
        MX32_BLOCK_K,
        1,  # split_k
        True,  # batched (B = 1)
        0,  # preload_ks
        1,  # batch
        False,  # a_preshuffle
        False,  # a_scale_preshuffled
        True,  # b_scale_32x32
        False,  # k_tail
        _ptr_arg(y_scale_out),
        True,  # fuse_quant_out
        k_pipe,
        b_nt,
        False,  # gate_up
        0.0,  # swiglu_limit
        False,  # swiglu_oai
        True,  # fuse_act_mul
        limit,
        specialization_key=spec,
    )
    return Out


def run_gate_up_silu_mxfp8_32_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    y_scale_out: Tensor,
    swiglu_limit: float,
    kernel_name: str | None = None,
) -> Tensor:
    """gate_up GEMM with fused SwiGLU activation and group-32 MXFP8 quant."""
    tag = "[FlyDSL gfx1250 gate_up silu]"
    limit = gate_up_silu_limit(swiglu_limit)
    if XQ.dim() != 2 or WQ.dim() != 2:
        raise RuntimeError(
            f"{tag} XQ/WQ must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    m, k = XQ.shape
    n2, wk = WQ.shape
    inter = n2 // 2
    if wk != k or n2 <= 0 or n2 % 128 or k < 2 * BLOCK_K or k % BLOCK_K:
        raise RuntimeError(
            f"{tag} bad shapes XQ {tuple(XQ.shape)} WQ {tuple(WQ.shape)}"
        )
    if XQ.dtype not in _FP8_STORAGE or WQ.dtype not in _FP8_STORAGE:
        raise RuntimeError(
            f"{tag} XQ/WQ must be e4m3 (or uint8 storage), got {XQ.dtype}, {WQ.dtype}"
        )
    if XQ.stride() != (k, 1):
        raise RuntimeError(
            f"{tag} XQ must be row-contiguous [M, K], got strides {tuple(XQ.stride())}"
        )
    if not WQ.is_contiguous():
        raise RuntimeError(f"{tag} WQ must be contiguous")
    if (
        tuple(Out.shape) != (m, inter)
        or Out.dtype not in _FP8_STORAGE
        or not Out.is_contiguous()
        or tuple(y_scale_out.shape) != (m, inter // 32)
        or y_scale_out.dtype not in _E8M0_STORAGE
        or not y_scale_out.is_contiguous()
    ):
        raise RuntimeError(
            f"{tag} Out must be contiguous e4m3 [{m}, {inter}] and y_scale_out "
            f"e8m0 [{m}, {inter // 32}], got {Out.dtype} {tuple(Out.shape)}, "
            f"{y_scale_out.dtype} {tuple(y_scale_out.shape)}"
        )
    if kernel_name is not None:
        if not gate_up_silu_kernel_ok(kernel_name):
            raise ValueError(f"{tag} unsupported kernel {kernel_name!r}")
        name = kernel_name
    else:
        tensors = (XQ, WQ, x_scale, w_scale, Out, y_scale_out)
        if any(t.device != XQ.device for t in tensors):
            raise RuntimeError(f"{tag} all operands must be on {XQ.device}")
        if any(t.data_ptr() % 16 for t in tensors):
            raise RuntimeError(f"{tag} operand base pointers must be 16-byte aligned")
        gfx = get_gfx_runtime()
        if gfx not in _GFX1250_ARCHS:
            raise RuntimeError(f"{tag} requires gfx1250, got {gfx}")
        if m == 0:
            return Out
        name = gate_up_silu_kernel_for(m, n2, k)
        if name is None:
            raise RuntimeError(f"{tag} no kernel fits M={m}, N2={n2}, K={k}")
    return _launch_gate_up_silu_mxfp8_32_kernel(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        y_scale_out,
        limit,
        name,
        allow_placement=kernel_name is None,
    )


__all__ = [
    "gate_up_silu_kernel_for",
    "gate_up_silu_kernel_ok",
    "gate_up_silu_limit",
    "gate_up_silu_supported",
    "run_bmm_a8w8_mxfp8_32_gfx1250",
    "run_bmm_a8w8_mxfp8_128_gfx1250",
    "run_gate_up_silu_mxfp8_32_gfx1250",
]
