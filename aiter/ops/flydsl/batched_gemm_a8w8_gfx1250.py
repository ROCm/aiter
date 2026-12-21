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

import functools
import re

import torch
from torch import Tensor

from aiter.jit.utils.chip_info import (
    get_cu_num,
    get_gfx,
    get_gfx_runtime,
    get_lds_capacity_bytes,
)

from .kernels.gemm_common_gfx1250 import compute_kernel_k_pair
from .mxfp8_bpreshuffle_gemm_gfx1250 import (
    BASE_NAME_SUFFIX_RE,
    MX32_COMPUTE_WMMA_NAME_PREFIX,
    MX32_STREAM_NAME_PREFIX,
    compute_kernel_k_tiles_class,
    gemm_a8w8_launcher,
    is_compute_wmma_kernel_name,
    parse_mxfp8_32_wmma_kernel_name,
    resolve_cluster_m,
    run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250,
    run_gemm_a8w8_mxfp8_32_stream_gfx1250,
)
from .mxfp8_decode_gemm_gfx1250 import (
    MX32_DECODE_NAME_PREFIX,
    MX32_FULLM_NAME_PREFIX,
    MX32_SKDEC_NAME_PREFIX,
    run_gemm_a8w8_mxfp8_32_decode_gfx1250,
    run_gemm_a8w8_mxfp8_32_fullm_gfx1250,
    run_gemm_a8w8_mxfp8_32_skdec_gfx1250,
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
# (n32k4 B) the mxfp8_128 ones.
_BMM_MX32_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(BMM_MX32_WMMA_NAME_PREFIX)}_{_SUFFIX_RE}"
    r"(?:_pd(?P<k_pipe>\d+))?(?P<b_nt>_bnt)?$"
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
def _parse_bmm_mx32_kernel_name_cached(name: str) -> dict[str, int] | None:
    match = _BMM_MX32_KERNEL_NAME_RE.fullmatch(name)
    if match is None:
        return None
    groups = match.groupdict()
    k_pipe = groups.pop("k_pipe")
    b_nt = groups.pop("b_nt")
    cfg = {key: int(value) for key, value in groups.items()}
    cfg["preload"] = 0
    cfg["k_pipe"] = int(k_pipe) if k_pipe is not None else 0
    cfg["b_nt"] = int(b_nt is not None)
    return cfg


def parse_bmm_mx32_kernel_name(name: str) -> dict[str, int] | None:
    """Parse a batched mxfp8_32 kernelName, or ``None`` if it is not one.

    Every launch parses its kernel name, so the regex result is cached per name;
    each caller gets its own copy of the dict."""
    cfg = _parse_bmm_mx32_kernel_name_cached(name)
    return None if cfg is None else dict(cfg)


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


def bmm_candidates(b: int, m: int, n: int, k: int) -> list[dict[str, int]]:
    """Every batched config that can legally run this shape, tuner-ordered."""
    from .gemm_tune.flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common import (
        is_compute_kernel,
        kernels_list,
        mxfp8_32_kernel_fits_shape,
    )

    out = []
    for ki in kernels_list.values():
        if is_compute_kernel(ki) or ki.split_k != 1:
            continue
        if ki.cluster_m != 1 or ki.cluster_n != 1:
            continue
        if not mxfp8_32_kernel_fits_shape(ki, m, n, k):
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


def _cluster_valid(cm: int, cn: int) -> bool:
    return 1 <= cm < 16 and 1 <= cn < 16 and cm * cn <= 16


def _bmm_mx32_cfg_valid(cfg: dict | None) -> bool:
    if cfg is None or cfg["split_k"] != 1:
        return False
    if not _cluster_valid(cfg["cluster_m"], cfg["cluster_n"]):
        return False
    if (
        min(
            cfg["tile_m"],
            cfg["tile_n"],
            cfg["tile_k"],
            cfg["m_warp"],
            cfg["n_warp"],
        )
        <= 0
    ):
        return False
    if cfg["k_pipe"]:
        wm = cfg["tile_m"] // (cfg["m_warp"] * 16)
        wn = cfg["tile_n"] // (cfg["n_warp"] * 16)
        use_quadrant = (wm % 2 == 0) and (wn % 2 == 0) and (wm * wn >= 8)
        if use_quadrant or cfg["k_pipe"] > cfg["tile_k"] // 128:
            return False
    return True


@functools.lru_cache(maxsize=4096)
def bmm_mx32_kernel_launchable(kernel_name: str, m: int, n: int, k: int) -> bool:
    """Whether a tuned batched mx32 name can launch at B=1 for this shape."""
    cfg = parse_bmm_mx32_kernel_name(kernel_name)
    return bool(
        _bmm_mx32_cfg_valid(cfg)
        and m > 0
        and cfg["tile_m"] % (cfg["m_warp"] * 16) == 0
        and cfg["tile_n"] % (cfg["n_warp"] * 16) == 0
        and cfg["tile_n"] % 32 == 0
        and n % cfg["tile_n"] == 0
        and (n // cfg["tile_n"]) % cfg["cluster_n"] == 0
        and k % cfg["tile_k"] == 0
        and k // cfg["tile_k"] >= cfg["num_buffers"]
        and mx32_lds_bytes(cfg) <= get_lds_capacity_bytes(get_gfx_runtime())
    )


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
        for c in bmm_candidates(b, m, n, k_round)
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
# and its tuned rows. N%1024==0 keeps the nb2 cm1_cn4 default; narrower N only
# switches to the compute kernel outside the short-K class if the grid fills two
# waves or an exact single wave (ctas >= 2*num_cu or ctas % num_cu == 0).
_BMM_MX32_COMPUTE_MIN_M = 1024  # exclusive
_BMM_MX32_COMPUTE_TILE_M = 256
_BMM_MX32_COMPUTE_TILE_N, _BMM_MX32_COMPUTE_TILE_K = 256, 128
_BMM_MX32_COMPUTE_NB, _BMM_MX32_COMPUTE_CN = 2, 4
_BMM_MX32_COMPUTE_CM = 4
_BMM_MX32_COMPUTE_NAME = (
    f"{MX32_COMPUTE_WMMA_NAME_PREFIX}_t{_BMM_MX32_COMPUTE_TILE_M}"
    f"x{_BMM_MX32_COMPUTE_TILE_N}x{_BMM_MX32_COMPUTE_TILE_K}"
    f"_mw2_nw2_nb{_BMM_MX32_COMPUTE_NB}_sk1_cm1_cn{_BMM_MX32_COMPUTE_CN}"
)


def _bmm_mx32_compute_name(nb: int, cn: int) -> str:
    return (
        f"{MX32_COMPUTE_WMMA_NAME_PREFIX}_t{_BMM_MX32_COMPUTE_TILE_M}"
        f"x{_BMM_MX32_COMPUTE_TILE_N}x{_BMM_MX32_COMPUTE_TILE_K}"
        f"_mw2_nw2_nb{nb}_sk1_cm{_BMM_MX32_COMPUTE_CM}_cn{cn}"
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
    if n % (tn * _BMM_MX32_COMPUTE_CN) == 0:
        nb = _BMM_MX32_COMPUTE_NB
        if k_tiles < nb or k_tiles % compute_kernel_k_pair(nb, tn, tm):
            return None
        return _BMM_MX32_COMPUTE_NAME
    if compute_kernel_k_tiles_class(k_tiles) == 0:
        return None
    num_cu = get_cu_num() or 256
    if not _bmm_grid_wave_ok(b * -(-m // tm) * (n // tn), num_cu):
        return None
    nb = 4
    if k_tiles < nb or k_tiles % compute_kernel_k_pair(nb, tn, tm):
        return None
    cn = next((c for c in (4, 2, 1) if n % (tn * c) == 0), 0)
    return _bmm_mx32_compute_name(nb, cn) if cn else None


def _check_bmm_operands(
    tag: str, XQ: Tensor, WQ: Tensor, Out: Tensor, fused_fp8_out: bool = False
) -> tuple[int, int, int, int, str]:
    """Shared operand checks of the batched runners; returns (m, b, n, k, out).

    ``fused_fp8_out``: the GEMM quantizes its C tile to e4m3 in the epilogue, so
    ``Out`` is a 1-byte fp8 buffer. The C staging is still bf16 (what the quant
    reads), so the returned out name stays ``bf16``.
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
        out_dtype = "bf16"  # C staging dtype; the epilogue quantizes it to e4m3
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


def fused_quant_kernel_ok(name: str) -> bool:
    """Whether :func:`run_bmm_a8w8_mxfp8_32_gfx1250` can run ``name`` with
    the fused quant (``y_scale_out``): a batched mxfp8_32 kernel, or an
    mxfp8_32 compute kernel with one K split, no persistent tiles and no A /
    A-scale preshuffle."""
    if is_compute_wmma_kernel_name(name):
        cfg = parse_mxfp8_32_wmma_kernel_name(name)
        return (
            cfg is not None
            and cfg["split_k"] == 1
            and _cluster_valid(cfg["cluster_m"], cfg["cluster_n"])
            and cfg["persistent_n_tiles"] == 1
            and not cfg["a_preshuffle"]
            and not cfg["a_scale_preshuffled"]
            and not cfg["xcd_swizzle"]
            and not cfg["n_major"]
        )
    return _bmm_mx32_cfg_valid(parse_bmm_mx32_kernel_name(name))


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

    ``y_scale_out``: when given, the GEMM quantizes its bf16 C tile to e4m3 in
    the epilogue instead of writing bf16 -- ``Out`` is then the e4m3 ``[M,B,N]``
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
    if name.startswith(MX32_STREAM_NAME_PREFIX + "_"):
        run_b1 = run_gemm_a8w8_mxfp8_32_stream_gfx1250
    elif name.startswith(MX32_DECODE_NAME_PREFIX + "_"):
        run_b1 = run_gemm_a8w8_mxfp8_32_decode_gfx1250
    elif name.startswith(MX32_SKDEC_NAME_PREFIX + "_"):
        run_b1 = run_gemm_a8w8_mxfp8_32_skdec_gfx1250
    elif name.startswith(MX32_FULLM_NAME_PREFIX + "_"):
        run_b1 = run_gemm_a8w8_mxfp8_32_fullm_gfx1250
    else:
        run_b1 = None
    if run_b1 is not None:
        # The streaming and decode kernels: B = 1, row-major A and A scale, 1x32
        # B scale.
        if b != 1 or fused or w_scale_32x32:
            raise ValueError(
                f"[FlyDSL gfx1250 bmm] {name!r} needs B=1, a 1x32 w_scale and no "
                "fused output quant"
            )
        if m:
            from aiter.utility import dtypes

            run_b1(
                XQ[:, 0],
                WQ[0],
                x_scale[:, 0].view(dtypes.fp8_e8m0),
                w_scale[0].view(dtypes.fp8_e8m0),
                Out[:, 0],
                name,
            )
        return Out
    direct_cfg = parse_mxfp8_32_wmma_kernel_name(name)
    if direct_cfg is not None:
        compute = is_compute_wmma_kernel_name(name)
        if fused and not compute:
            raise ValueError(
                f"[FlyDSL gfx1250 bmm] direct kernel {name!r} has no fused quant "
                "epilogue; drop y_scale_out or use a compute kernel"
            )
        if fused and not fused_quant_kernel_ok(name):
            raise ValueError(
                f"[FlyDSL gfx1250 bmm] compute kernel {name!r} has no fused quant "
                "epilogue (it needs split_k 1, no persistent tiles and row-major "
                "A); drop y_scale_out or pick another kernel"
            )
        if b != 1 and not compute:
            raise ValueError(
                f"[FlyDSL gfx1250 bmm] non-compute direct kernel {name!r} needs B=1"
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
                batch=b if compute else 1,
                y_scale_out=y_scale_out,
            )
        return Out
    cfg = parse_bmm_mx32_kernel_name(name)
    if cfg is None:
        raise ValueError(f"[FlyDSL gfx1250 bmm] unrecognised kernelName: {name!r}")
    if cfg["split_k"] != 1:
        raise ValueError(
            f"[FlyDSL gfx1250 bmm] split-K is not supported on the "
            f"batched path, got {name!r}"
        )
    tile_m, tile_n, tile_k = cfg["tile_m"], cfg["tile_n"], cfg["tile_k"]
    cm, cn = cfg["cluster_m"], cfg["cluster_n"]
    if not _cluster_valid(cm, cn):
        raise ValueError(
            f"[FlyDSL gfx1250 bmm] invalid cluster ({cm}x{cn}) in {name!r}"
        )
    if m > 0 and cm > 1:
        cm = resolve_cluster_m(m, tile_m, cm) or 1
    k_tail = k % tile_k != 0
    if n % tile_n or tile_n % 32 or (k_tail and not w_scale_32x32):
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] {name!r} needs N%{tile_n}==0, tile_n%32==0 and "
            f"K%{tile_k}==0 (or a 32x32 w_scale for a ragged K), got N={n}, K={k}"
        )
    if (n // tile_n) % cn != 0:
        raise RuntimeError(
            f"[FlyDSL gfx1250 bmm] {name!r} needs (N//{tile_n})%{cn}==0, got N={n}"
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
    out_is_f16 = 1 if out_dtype == "f16" else 0
    # One M tile reads every weight byte once (1x32), or explicit _bnt opt-in.
    b_nt = bool(cfg["b_nt"]) or ((not w_scale_32x32) and m <= tile_m)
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
        False,  # fused_splitk
        k_pipe,
        b_nt,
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
        _ptr_arg(Out),  # arg_out
        False,  # fused_splitk
        False,  # rank0_splitk
        k_pipe,
        b_nt,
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
        False,  # fused_splitk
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
        False,  # fuse_quant_out
        _ptr_arg(Out),  # arg_out
        False,  # fused_splitk
        specialization_key=bmm_spec,
    )
    return Out


__all__ = [
    "run_bmm_a8w8_mxfp8_32_gfx1250",
    "run_bmm_a8w8_mxfp8_128_gfx1250",
]
