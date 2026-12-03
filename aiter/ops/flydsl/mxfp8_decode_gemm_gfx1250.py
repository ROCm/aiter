# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode-shaped gfx1250 MXFP8 1x32 GEMM (kernels/mxfp8_decode_gemm_gfx1250.py) as
a tuned kernel.

A tuned row selects it by kernelName (``flydsl_mxfp8_32_bpreshuffle_decode_*``)
and the B = 1 batched runner launches it, as it does the streaming kernel. The
name carries the tile: ``t`` rows a workgroup, ``nb`` 16-column blocks, ``ks``
split-K workgroups, ``kw`` K-waves, ``wn`` N-waves and ``d`` K steps of weight
loads in flight. Weight loads are non-temporal and the activation goes to LDS by
TDM. The values differ from the other kernels' only by the FP32 K order.

The balanced decode kernel (kernels/mxfp8_skdec_gemm_gfx1250.py) is a second tuned
kernel here (``flydsl_mxfp8_32_bpreshuffle_skdec_*``): ``t`` rows a workgroup,
``c`` workgroups a cluster sharing ``q`` 16-column blocks in equal K-step runs,
``w`` waves, ``d`` K steps of weight loads in flight a wave, ``_mc`` the cluster's
activation by multicast.

The full-M kernel (kernels/mxfp8_fullm_gemm_gfx1250.py, M 48..160) is a third
(``flydsl_mxfp8_32_bpreshuffle_fullm_*``): ``t`` rows (all of M) a workgroup, a
cluster of ``ks`` K ranks x ``cn`` ranks sharing the activation by multicast, ``nb``
16-column blocks a workgroup, ``wn`` x ``wk`` waves, ``d`` K steps in flight.

The fixed-table entry ``mxfp8_decode_gemm`` (``mxfp8_decode_gemm_supported`` /
``mxfp8_decode_gemm_config``) stays beside the tuned kernels: ATOM's MiniMax-M3
TP4 o_proj calls it directly (ATOM_M3_FAST_OPROJ).
"""

from __future__ import annotations

import functools
import re

import torch

from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

MX32_DECODE_NAME_PREFIX = "flydsl_mxfp8_32_bpreshuffle_decode"
_KERNEL_NAME_RE = re.compile(
    rf"^{re.escape(MX32_DECODE_NAME_PREFIX)}_t(?P<tile_m>\d+)_nb(?P<nb>\d+)"
    r"_ks(?P<ks>\d+)_kw(?P<kw>\d+)_wn(?P<wn>\d+)_d(?P<wdepth>\d+)(?P<kint>_ki)?$"
)
# Tuner candidates: decode token counts, and at most 16 K-waves (with one 128-wide
# K step each, every weight load of a workgroup is in flight at once).
_CANDIDATE_MAX_M = 128
# (nb, ks, kw, wn, wdepth) offered at 16- and 32-row tiles beside the grid above.
_SPLIT_K_CANDIDATES = (
    (2, 4, 3, 1, 4),
    (2, 4, 2, 2, 6),
    (2, 4, 3, 2, 4),
    (3, 4, 4, 1, 1),
    (3, 4, 4, 1, 2),
    (6, 4, 6, 2, 2),
    (3, 2, 8, 1, 3),
    (2, 1, 8, 2, 2),
    (2, 1, 8, 2, 3),
)
_MAX_K_WAVES = 16


def mxfp8_32_decode_kernel_name(tile_m, nb, ks, kw, wn, wdepth, kint=0) -> str:
    """kint (``_ki``): a K-wave takes every kw-th K step instead of a contiguous run."""
    return (
        f"{MX32_DECODE_NAME_PREFIX}_t{tile_m}_nb{nb}_ks{ks}_kw{kw}_wn{wn}_d{wdepth}"
        f"{'_ki' if kint else ''}"
    )


def parse_mxfp8_32_decode_kernel_name(name: str) -> dict | None:
    m = _KERNEL_NAME_RE.fullmatch(name)
    if m is None:
        return None
    cfg = {key: int(v) for key, v in m.groupdict().items() if key != "kint"}
    cfg["kint"] = int(m.group("kint") is not None)
    return cfg


@functools.lru_cache(maxsize=4096)
def mxfp8_32_decode_kernel_launchable(kernel_name: str, M: int, N: int, K: int) -> bool:
    cfg = parse_mxfp8_32_decode_kernel_name(kernel_name)
    if cfg is None or M <= 0 or N % 32 or K % 128:
        return False
    from .kernels.mxfp8_decode_gemm_gfx1250 import decode_gemm_config_error

    return decode_gemm_config_error(N, K, **cfg, atdm=1) is None


def mxfp8_32_decode_candidates(M: int, N: int, K: int) -> list[str]:
    """Decode kernelNames the tuner times: 16- or 32-row tiles, 1 to 8 column
    blocks, the most K-waves (up to 16) that split the K steps evenly, and one
    K step or all of a wave's K steps of weight loads in flight; plus 8 K-waves
    with a 2- or 4-workgroup cluster split of K and one or two n-waves, which
    put more workgroups and loads in flight at small N or larger M."""
    if not 0 < M <= _CANDIDATE_MAX_M or N % 32 or K % 128:
        return []
    steps = K // 128
    kw = max(w for w in range(1, _MAX_K_WAVES + 1) if steps % w == 0)
    names = [
        mxfp8_32_decode_kernel_name(tile_m, nb, 1, kw, 1, wdepth)
        for tile_m in (16, 32)
        for nb in (1, 2, 3, 4, 6, 8)
        for wdepth in sorted({1, steps // kw})
    ]
    names += [
        mxfp8_32_decode_kernel_name(tile_m, nb, ks, 8, wn, wdepth)
        for tile_m in (16, 32)
        for nb in (2, 4, 8)
        for ks in (1, 2, 4)
        for wn in (1, 2)
        if steps % (8 * ks) == 0
        for wdepth in sorted({1, steps // (8 * ks)})
    ]

    # Heavier K splits with fewer K-waves (nb, ks, kw, wn, wdepth): with the
    # weight not cache-resident these stream best for many M <= 32 shapes.
    names += [
        mxfp8_32_decode_kernel_name(tile_m, nb, ks, kw, wn, wdepth)
        for tile_m in (16, 32)
        for nb, ks, kw, wn, wdepth in _SPLIT_K_CANDIDATES
    ]

    # Interleaved K steps (``_ki``) wherever a wave owns two or more steps: the
    # contiguous runs of the K-waves start a power of two apart when K is one.
    def wave_steps(name):
        cfg = parse_mxfp8_32_decode_kernel_name(name)
        return steps // (cfg["ks"] * cfg["kw"])

    names += [f"{name}_ki" for name in names if wave_steps(name) > 1]
    names = list(dict.fromkeys(names))
    return [name for name in names if mxfp8_32_decode_kernel_launchable(name, M, N, K)]


@functools.cache
def _launcher():
    from .kernels.mxfp8_decode_gemm_gfx1250 import launch_mxfp8_decode_gemm

    return launch_mxfp8_decode_gemm


@capture_scoped_cache
def _slab_cached(device: torch.device, stream_id: int, numel: int) -> torch.Tensor:
    """FP32 split partials, one per (device, stream); a capture gets its own."""
    del stream_id
    with persistent_alloc(device):
        return torch.empty(numel, dtype=torch.float32, device=device)


def _slab(device, numel):
    bucket = 1 << max(20, (numel - 1).bit_length())
    return _slab_cached(device, torch.cuda.current_stream(device).cuda_stream, bucket)


def run_gemm_a8w8_mxfp8_32_decode_gfx1250(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernel_name: str,
) -> torch.Tensor:
    """Out [M, N] bf16 = XQ [M, K] (e4m3, unit column stride, 16-byte row stride)
    with x_scale [M, K / 32] (e8m0, row-major) times WQ [N, K] ((16, 16)-preshuffled
    e4m3) with w_scale [N, K / 32] (32x4-shuffled e8m0)."""
    import flydsl.expr as fx

    from .kernels.tensor_shim import _run_compiled, ptr_arg

    m, k = XQ.shape
    n = WQ.shape[0]
    if not mxfp8_32_decode_kernel_launchable(kernel_name, max(m, 1), n, k):
        raise ValueError(
            f"[FlyDSL gfx1250 decode] {kernel_name!r} cannot run N={n} K={k}"
        )
    cfg = parse_mxfp8_32_decode_kernel_name(kernel_name)
    if (
        XQ.element_size() != 1
        or tuple(WQ.shape) != (n, k)
        or XQ.stride(1) != 1
        or XQ.stride(0) % 16
        or tuple(x_scale.shape) != (m, k // 32)
        or not x_scale.is_contiguous()
        or tuple(w_scale.shape) != (n, k // 32)
        or not (WQ.is_contiguous() and w_scale.is_contiguous())
        or Out.dtype != torch.bfloat16
        or tuple(Out.shape) != (m, n)
        or not Out.is_contiguous()
    ):
        raise ValueError(
            "[FlyDSL gfx1250 decode] needs an fp8 A with a 16-byte row stride, "
            "contiguous B and scales, and a contiguous bf16 C"
        )
    if m == 0:
        return Out
    tile_m, ks = cfg["tile_m"], cfg["ks"]
    mpad = (m + tile_m - 1) // tile_m * tile_m
    slab = _slab(XQ.device, ks * mpad * n) if ks > 1 else Out
    stream = torch.cuda.current_stream(XQ.device)
    # (N, K, tile_m, nb, ks, kw, wn, wdepth, wcpol, atdm, kint)
    spec = (
        n,
        k,
        tile_m,
        cfg["nb"],
        ks,
        cfg["kw"],
        cfg["wn"],
        cfg["wdepth"],
        1,
        1,
        cfg["kint"],
    )
    _run_compiled(
        _launcher(),
        ptr_arg(XQ), ptr_arg(x_scale), ptr_arg(WQ), ptr_arg(w_scale), ptr_arg(Out), ptr_arg(slab),
        m, XQ.stride(0), mpad, fx.Stream(stream),
        *spec,
        specialization_key=("mxfp8_32_decode", XQ.device.index) + spec,
    )  # fmt: skip
    return Out


# ---- balanced (stream-K over 16-column blocks) decode kernel ----
MX32_SKDEC_NAME_PREFIX = "flydsl_mxfp8_32_bpreshuffle_skdec"
_SKDEC_NAME_RE = re.compile(
    rf"^{re.escape(MX32_SKDEC_NAME_PREFIX)}_t(?P<tile_m>\d+)_c(?P<C>\d+)_q(?P<Q>\d+)"
    r"_w(?P<W>\d+)_d(?P<D>\d+)(?P<mc>_mc)?$"
)


def mxfp8_32_skdec_kernel_name(tile_m, C, Q, W, D, mc=0) -> str:
    return (
        f"{MX32_SKDEC_NAME_PREFIX}_t{tile_m}_c{C}_q{Q}_w{W}_d{D}{'_mc' if mc else ''}"
    )


def parse_mxfp8_32_skdec_kernel_name(name: str) -> dict | None:
    m = _SKDEC_NAME_RE.fullmatch(name)
    if m is None:
        return None
    cfg = {k: int(v) for k, v in m.groupdict().items() if k != "mc"}
    cfg["mc"] = int(m.group("mc") is not None)
    return cfg


@functools.lru_cache(maxsize=4096)
def mxfp8_32_skdec_kernel_launchable(kernel_name: str, M: int, N: int, K: int) -> bool:
    cfg = parse_mxfp8_32_skdec_kernel_name(kernel_name)
    if cfg is None or M <= 0 or N % 32 or K % 128:
        return False
    from .kernels.mxfp8_skdec_gemm_gfx1250 import skdec_config_error

    cfg = dict(cfg)
    mc = cfg.pop("mc")
    return skdec_config_error(N, K, **cfg) is None and not (mc and cfg["C"] == 1)


# (W waves, D K steps in flight) offered per cluster shape
_SKDEC_WAVES = ((16, 3), (8, 6), (8, 8), (4, 12))
_SKDEC_MAX_WGS = 256  # one workgroup a CU on MI455X


def mxfp8_32_skdec_candidates(M: int, N: int, K: int) -> list[str]:
    """Balanced decode kernelNames the tuner times: a 16-row tile up to M 16, else
    32-row tiles (one workgroup set per 32 rows); 1, 2, 4 or 8 workgroups a cluster over Q 16-column blocks (each rank
    streams at least one whole block, at most 256 workgroups a row set; the
    largest grid per cluster size, and the two largest without a cluster), with
    and without sharing the activation by multicast, at four wave / depth shapes."""
    if not 0 < M <= _CANDIDATE_MAX_M or N % 32 or K % 512:
        return []
    nblk, steps = N // 16, K // 128
    tile_m = 16 if M <= 16 else 32
    names = []
    for c in (1, 2, 4, 8):
        qs = [
            q
            for q in range(1, nblk + 1)
            if nblk % q == 0
            and (q * steps) % c == 0
            and (c == 1 or q * steps // c >= steps)
            and c * (nblk // q) <= _SKDEC_MAX_WGS
        ]
        for q in sorted(qs, key=lambda q: -c * (nblk // q))[: 2 if c == 1 else 1]:
            for w, d in _SKDEC_WAVES:
                for mc in (0, 1) if c > 1 else (0,):
                    names.append(mxfp8_32_skdec_kernel_name(tile_m, c, q, w, d, mc))
    return [n for n in names if mxfp8_32_skdec_kernel_launchable(n, M, N, K)]


@functools.cache
def _skdec_launcher():
    from .kernels.mxfp8_skdec_gemm_gfx1250 import launch_mxfp8_skdec_gemm

    return launch_mxfp8_skdec_gemm


def run_gemm_a8w8_mxfp8_32_skdec_gfx1250(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernel_name: str,
) -> torch.Tensor:
    """As run_gemm_a8w8_mxfp8_32_decode_gfx1250, for the balanced kernel."""
    import flydsl.expr as fx

    from .kernels.tensor_shim import _run_compiled, ptr_arg

    m, k = XQ.shape
    n = WQ.shape[0]
    if not mxfp8_32_skdec_kernel_launchable(kernel_name, max(m, 1), n, k):
        raise ValueError(
            f"[FlyDSL gfx1250 skdec] {kernel_name!r} cannot run N={n} K={k}"
        )
    cfg = parse_mxfp8_32_skdec_kernel_name(kernel_name)
    if (
        XQ.element_size() != 1
        or tuple(WQ.shape) != (n, k)
        or XQ.stride(1) != 1
        or XQ.stride(0) % 16
        or tuple(x_scale.shape) != (m, k // 32)
        or not x_scale.is_contiguous()
        or tuple(w_scale.shape) != (n, k // 32)
        or not (WQ.is_contiguous() and w_scale.is_contiguous())
        or Out.dtype != torch.bfloat16
        or tuple(Out.shape) != (m, n)
        or not Out.is_contiguous()
    ):
        raise ValueError(
            "[FlyDSL gfx1250 skdec] needs an fp8 A with a 16-byte row stride, "
            "contiguous B and scales, and a contiguous bf16 C"
        )
    if m == 0:
        return Out
    tile_m = cfg["tile_m"]
    mgroups = (m + tile_m - 1) // tile_m
    slab = _slab(XQ.device, mgroups * n * tile_m) if cfg["C"] > 1 else Out
    stream = torch.cuda.current_stream(XQ.device)
    # Every weight byte is read once (one M group) -> non-temporal loads; several
    # M groups read it once each, and the later ones should find it cached.
    spec = (
        n,
        k,
        tile_m,
        cfg["C"],
        cfg["Q"],
        cfg["W"],
        cfg["D"],
        cfg["mc"],
        int(mgroups == 1),
    )
    _run_compiled(
        _skdec_launcher(),
        ptr_arg(XQ), ptr_arg(x_scale), ptr_arg(WQ), ptr_arg(w_scale), ptr_arg(Out), ptr_arg(slab),
        m, XQ.stride(0), fx.Stream(stream),
        *spec,
        specialization_key=("mxfp8_32_skdec", XQ.device.index) + spec,
    )  # fmt: skip
    return Out


# ---- full-M kernel (M 48..160): every row in one workgroup, K split in a cluster ----
MX32_FULLM_NAME_PREFIX = "flydsl_mxfp8_32_bpreshuffle_fullm"
_FULLM_NAME_RE = re.compile(
    rf"^{re.escape(MX32_FULLM_NAME_PREFIX)}_t(?P<tile_m>\d+)_ks(?P<ks>\d+)"
    r"_cn(?P<cn>\d+)_nb(?P<nb>\d+)_wn(?P<wn>\d+)_wk(?P<wk>\d+)_d(?P<D>\d+)"
    r"(?:_u(?P<u>\d+))?$"
)
# Past 128 rows (the decode kernels' limit) one pass over the weights still
# beats the multi-tile GEMMs while the M tile fits the activation ring.
_FULLM_MIN_M, _FULLM_MAX_M = 48, 160


def mxfp8_32_fullm_kernel_name(tile_m, ks, cn, nb, wn, wk, D, u=0) -> str:
    """u (``_u``): the reducer rank of a ks=2 cluster takes 4u more K steps."""
    return (
        f"{MX32_FULLM_NAME_PREFIX}_t{tile_m}_ks{ks}_cn{cn}_nb{nb}_wn{wn}_wk{wk}_d{D}"
        f"{f'_u{u}' if u else ''}"
    )


def parse_mxfp8_32_fullm_kernel_name(name: str) -> dict | None:
    m = _FULLM_NAME_RE.fullmatch(name)
    if m is None:
        return None
    return {k: int(v) if v else 0 for k, v in m.groupdict().items()}


@functools.lru_cache(maxsize=4096)
def mxfp8_32_fullm_kernel_launchable(kernel_name: str, M: int, N: int, K: int) -> bool:
    cfg = parse_mxfp8_32_fullm_kernel_name(kernel_name)
    if cfg is None or not 0 < M <= cfg["tile_m"]:
        return False
    from .kernels.mxfp8_fullm_gemm_gfx1250 import fullm_config_error

    return fullm_config_error(N, K, **cfg) is None


# (cn, ks, wn, wk, depths, K splits) the tuner offers; a 4-wide multicast beats
# a 2-wide one wherever both fit, so ks 1 and 2 take cn 4. ks 2 also splits K
# evenly: past 128 rows the activation ring is too short for an uneven split.
_FULLM_SHAPES = (
    (4, 2, 1, 4, (2, 3), (0, 1, 2)),
    (2, 4, 2, 2, (2, 3), (0,)),
    (2, 4, 2, 4, (1, 2), (0,)),
    (2, 4, 1, 4, (1, 2), (0,)),
    (4, 1, 1, 4, (2, 3), (0,)),
    (4, 1, 2, 2, (2, 3), (0,)),
    (1, 3, 2, 2, (2, 3, 4), (0,)),
    (1, 3, 4, 1, (2, 4, 6), (0,)),
    (1, 3, 4, 2, (2, 3), (0,)),
    (1, 3, 2, 1, (2, 4, 6), (0,)),
    (1, 3, 2, 4, (1, 2), (0,)),
)


def mxfp8_32_fullm_candidates(M: int, N: int, K: int) -> list[str]:
    """Full-M kernelNames the tuner times for M 48..160: a tile of M rounded up to
    16 rows; per cluster shape the fewest 16-column blocks a workgroup that keep
    the grid at most 256 workgroups; a few wave splits, weight-load depths and
    (ks 2) even and uneven K splits. Shapes whose activation slice does not fit
    in LDS drop out through the config check."""
    if not _FULLM_MIN_M <= M <= _FULLM_MAX_M or N % 32 or K % 512:
        return []
    tile_m = (M + 15) // 16 * 16
    nblk = N // 16
    names = []
    for cn, ks, wn, wk, depths, splits in _FULLM_SHAPES:
        nb = next(
            (
                nb
                for nb in range(1, 13)
                if nblk % (nb * cn) == 0 and ks * (nblk // nb) <= _SKDEC_MAX_WGS
            ),
            None,
        )
        if nb is None:
            continue
        for d in depths:
            for u in splits:
                names.append(
                    mxfp8_32_fullm_kernel_name(tile_m, ks, cn, nb, wn, wk, d, u)
                )
    return [n for n in names if mxfp8_32_fullm_kernel_launchable(n, M, N, K)]


@functools.cache
def _fullm_launcher():
    from .kernels.mxfp8_fullm_gemm_gfx1250 import launch_mxfp8_fullm_gemm

    return launch_mxfp8_fullm_gemm


def run_gemm_a8w8_mxfp8_32_fullm_gfx1250(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernel_name: str,
) -> torch.Tensor:
    """As run_gemm_a8w8_mxfp8_32_decode_gfx1250, for the full-M kernel."""
    import flydsl.expr as fx

    from .kernels.tensor_shim import _run_compiled, ptr_arg

    m, k = XQ.shape
    n = WQ.shape[0]
    if not mxfp8_32_fullm_kernel_launchable(kernel_name, max(m, 1), n, k):
        raise ValueError(
            f"[FlyDSL gfx1250 fullm] {kernel_name!r} cannot run M={m} N={n} K={k}"
        )
    cfg = parse_mxfp8_32_fullm_kernel_name(kernel_name)
    if (
        XQ.element_size() != 1
        or tuple(WQ.shape) != (n, k)
        or XQ.stride(1) != 1
        or XQ.stride(0) % 16
        or tuple(x_scale.shape) != (m, k // 32)
        or not x_scale.is_contiguous()
        or tuple(w_scale.shape) != (n, k // 32)
        or not (WQ.is_contiguous() and w_scale.is_contiguous())
        or Out.dtype != torch.bfloat16
        or tuple(Out.shape) != (m, n)
        or not Out.is_contiguous()
    ):
        raise ValueError(
            "[FlyDSL gfx1250 fullm] needs an fp8 A with a 16-byte row stride, "
            "contiguous B and scales, and a contiguous bf16 C"
        )
    if m == 0:
        return Out
    ks = cfg["ks"]
    slab = _slab(XQ.device, ks * cfg["tile_m"] * n) if ks > 1 else Out
    stream = torch.cuda.current_stream(XQ.device)
    spec = tuple(cfg[key] for key in ("tile_m", "ks", "cn", "nb", "wn", "wk", "D", "u"))
    _run_compiled(
        _fullm_launcher(),
        ptr_arg(XQ), ptr_arg(x_scale), ptr_arg(WQ), ptr_arg(w_scale), ptr_arg(Out), ptr_arg(slab),
        m, XQ.stride(0), fx.Stream(stream),
        n, k, *spec,
        specialization_key=("mxfp8_32_fullm", XQ.device.index, n, k) + spec,
    )  # fmt: skip
    return Out


# ---- fixed-table decode GEMM (ATOM_M3_FAST_OPROJ) ----

# (N, K) -> [(max rows, (tile_m, nb, ks, kw, wn, wdepth, wcpol, atdm))];
# graph-replay sweeps on MI455X, 32 cold weight copies (bench_dg.py /
# validate_k3.py). 16 K-waves of one K step each put every weight load of a
# workgroup in flight at once; non-temporal weight loads (wcpol 1); the activation
# by TDM (atdm 1). Past 128 rows the tuned GEMM is as fast and keeps the call.
# Up to 16 rows: 16-row tiles of 32 columns (192 workgroups): -0.3..-0.55 us a
# call against the 32-row x 48-column tiles (same K order, same bytes).
_TABLE = {
    (6144, 2048): [
        (16, (16, 2, 1, 16, 1, 1, 1, 1)),
        (64, (32, 3, 1, 16, 1, 1, 1, 1)),
        (128, (32, 6, 1, 16, 1, 1, 1, 1)),
    ],
}


def mxfp8_decode_gemm_config(m: int, n: int, k: int):
    """The kernel config for ``m`` rows of an (n, k) GEMM, or None (not served)."""
    for max_rows, cfg in _TABLE.get((n, k), ()):
        if 0 < m <= max_rows:
            return cfg
    return None


def mxfp8_decode_gemm_supported(m: int, n: int, k: int) -> bool:
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return (
        get_gfx_runtime() == "gfx1250" and mxfp8_decode_gemm_config(m, n, k) is not None
    )


def mxfp8_decode_gemm(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    config: tuple | None = None,
) -> torch.Tensor:
    """out[M, N] bf16 = x [M, K] (e4m3, unit column stride, 16-byte row stride) with
    x_scale [M, K / 32] (e8m0, row-major) times w [N, K] ((16, 16)-preshuffled e4m3)
    with w_scale (32x4-shuffled e8m0, shuffle_mxfp8_bpreshuffle_scale)."""
    import flydsl.expr as fx

    from .kernels.tensor_shim import _run_compiled, ptr_arg

    m, k = x.shape
    n = w.shape[0]
    cfg = config or mxfp8_decode_gemm_config(m, n, k)
    if cfg is None:
        raise ValueError(f"mxfp8_decode_gemm: no config for M={m} N={n} K={k}")
    if (
        x.dtype != torch.float8_e4m3fn
        or tuple(w.shape) != (n, k)
        or x.stride(1) != 1
        or x.stride(0) % 16
        or tuple(x_scale.shape) != (m, k // 32)
        or not x_scale.is_contiguous()
        or tuple(w_scale.shape) != (n, k // 32)
        or not (w.is_contiguous() and w_scale.is_contiguous())
    ):
        raise ValueError("mxfp8_decode_gemm: operand shapes / strides")
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    elif (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (m, n)
        or not out.is_contiguous()
    ):
        raise ValueError("mxfp8_decode_gemm: out must be a contiguous bf16 [M, N]")
    if m == 0:
        return out
    cfg = tuple(cfg) + (0,) * (8 - len(cfg))
    tile_m, nb, ks, kw, wn, wdepth, wcpol, atdm = cfg
    mpad = (m + tile_m - 1) // tile_m * tile_m
    slab = _slab(x.device, ks * mpad * n) if ks > 1 else out
    stream = torch.cuda.current_stream(x.device)
    spec = (n, k, tile_m, nb, ks, kw, wn, wdepth, wcpol, atdm)
    _run_compiled(
        _launcher(),
        ptr_arg(x), ptr_arg(x_scale), ptr_arg(w), ptr_arg(w_scale), ptr_arg(out), ptr_arg(slab),
        m, x.stride(0), mpad, fx.Stream(stream),
        *spec,
        specialization_key=("mxfp8_decode_gemm", x.device.index) + spec,
    )  # fmt: skip
    return out
