# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Full-style gfx1250 WMMA candidates for a8w8 (ptpc) bpreshuffle GEMM."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

from aiter.jit.utils.chip_info import get_gfx, get_lds_capacity_bytes
from aiter.ops.flydsl.bpreshuffle_gemm_gfx1250 import K512_SWEEPS, k512_sweep_shape
from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import fused_splitk_ok

NAME_PREFIX = "flydsl_bpreshuffle_wmma"

WMMA = 16  # WMMA M/N tile granularity
LDS_BYTES = get_lds_capacity_bytes(get_gfx())
_MAX_WARP_TILE = 128
_MAX_BLOCK_THREADS = 1024  # m_warp * n_warp * WAVE(32)

_LDS_PAD_A_BYTES = 16
_LDS_PAD_D_BYTES = 16
_ELEM_BYTES_D = 2  # bf16 / f16 output

_TILE_M_OPTS = (16, 32, 64, 128, 256)
_TILE_N_OPTS = (64, 96, 128, 192, 256, 384, 512)
_TILE_K_OPTS = (128, 256, 512, 1024)
_NUM_BUFFERS_OPTS = (2, 3, 4)
_WARP_OPTS = ((1, 4), (2, 2), (4, 1))
_CLUSTER_OPTS = ((1, 1),)
_SPLIT_K = (1, 2, 4, 8)

_CLUSTER_MIN_DIM = 8192
_CLUSTER_MIN_TILES = 32
_LARGE_M_TILE_MIN = 256
_MAX_M_BLOCKS = 16


@dataclass
class WmmaKernelInstance:
    tile_m: int
    tile_n: int
    tile_k: int
    num_buffers: int
    split_k: int = 1
    cluster_m: int = 1
    cluster_n: int = 1
    m_warp: int = 2
    n_warp: int = 2
    fused_splitk: bool = False
    n_sweep: int = 0

    @property
    def name(self) -> str:
        return (
            f"{NAME_PREFIX}_t{self.tile_m}x{self.tile_n}x{self.tile_k}_"
            f"mw{self.m_warp}_nw{self.n_warp}_nb{self.num_buffers}_sk{self.split_k}_"
            f"cm{self.cluster_m}_cn{self.cluster_n}"
            + ("_fsk" if self.fused_splitk else "")
            + (f"_ps{self.n_sweep}" if self.n_sweep else "")
        )


def _align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _tile_valid(tm: int, tn: int, tk: int, mw: int, nw: int) -> bool:
    if mw < 1 or nw < 1:
        return False
    if tm % (mw * WMMA) != 0 or tn % (nw * WMMA) != 0:
        return False
    warp_tile_m = tm // mw
    warp_tile_n = tn // nw
    if warp_tile_m > _MAX_WARP_TILE or warp_tile_n > _MAX_WARP_TILE:
        return False
    if tk % 128 != 0:
        return False
    return not mw * nw * 32 > _MAX_BLOCK_THREADS


def _cluster_valid(cm: int, cn: int) -> bool:
    return cm >= 1 and cn >= 1 and cm * cn <= 16


def kernel_instance_estimated_lds_bytes(ki: WmmaKernelInstance) -> int:
    """Conservative LDS upper bound for ptpc FP8 WMMA candidates."""

    if ki.n_sweep:
        slots = min(ki.n_sweep, 2)
        b_bytes = slots * ki.tile_n * ki.tile_k
        a_bytes = ki.tile_m * (ki.tile_k + 16)
        c_bytes = slots * ki.tile_m * (ki.tile_n + 8) * 2
        # With two B slots, C reuses the prologue's A allocation after the barrier.
        workspace = max(a_bytes, c_bytes) if slots == 2 else a_bytes + c_bytes
        return b_bytes + workspace + _align_up(1024 + ki.m_warp * 4, 16)

    lds_a_data = ki.tile_m * (ki.tile_k + _LDS_PAD_A_BYTES)
    lds_b_data = ki.tile_n * ki.tile_k
    stage_bytes = _align_up(lds_a_data, 16) + _align_up(lds_b_data, 16)
    stage_pitch = _align_up(stage_bytes, 1024)
    arena_bytes = stage_pitch * ki.num_buffers

    warp_tile_m = ki.tile_m // ki.m_warp
    warp_tile_n = ki.tile_n // ki.n_warp
    d_row_stride = warp_tile_n * _ELEM_BYTES_D + _LDS_PAD_D_BYTES
    total_d_bytes = (ki.m_warp * ki.n_warp) * warp_tile_m * d_row_stride
    return max(arena_bytes, total_d_bytes)


def _build_kernels_list() -> dict[int, WmmaKernelInstance]:
    kl = {}
    idx = 0
    for tm in _TILE_M_OPTS:
        for tn in _TILE_N_OPTS:
            for tk in _TILE_K_OPTS:
                for mw, nw in _WARP_OPTS:
                    if not _tile_valid(tm, tn, tk, mw, nw):
                        continue
                    for nb in _NUM_BUFFERS_OPTS:
                        for sk in _SPLIT_K:
                            for cm, cn in _CLUSTER_OPTS:
                                if not _cluster_valid(cm, cn):
                                    continue
                                ki = WmmaKernelInstance(
                                    tm, tn, tk, nb, sk, cm, cn, mw, nw
                                )
                                if kernel_instance_estimated_lds_bytes(ki) > LDS_BYTES:
                                    continue
                                kl[idx] = ki
                                idx += 1
    # Keep the original kernels, their fused twins and later additions in ID order.
    for ki in tuple(kl.values()):
        if ki.split_k > 1:
            kl[idx] = replace(ki, fused_splitk=True)
            idx += 1
    for tile_m, waves, sweep in K512_SWEEPS.values():
        kl[idx] = WmmaKernelInstance(
            tile_m, 128, 512, 2, m_warp=waves, n_warp=1, n_sweep=sweep
        )
        idx += 1
    return kl


kernels_list: dict[int, WmmaKernelInstance] = _build_kernels_list()


def kernel_fits_shape(ki: WmmaKernelInstance, M: int, N: int, K: int) -> bool:
    """Return True iff ``ki`` can be launched for runtime shape ``(M, N, K)``."""

    if ki.n_sweep:
        return k512_sweep_shape(M, N, K, ki.n_sweep)
    if ki.fused_splitk and not fused_splitk_ok(
        ki.tile_m,
        ki.tile_n,
        ki.m_warp,
        ki.n_warp,
        ki.cluster_m,
        ki.cluster_n,
        ki.split_k,
    ):
        return False
    if not _tile_valid(ki.tile_m, ki.tile_n, ki.tile_k, ki.m_warp, ki.n_warp):
        return False
    if not _cluster_valid(ki.cluster_m, ki.cluster_n):
        return False
    if kernel_instance_estimated_lds_bytes(ki) > LDS_BYTES:
        return False
    if N % ki.tile_n != 0 or K % (ki.split_k * ki.tile_k) != 0:
        return False
    # K=128 with two buffers needs no steady-loop iteration.
    min_k_tiles = 1 if ki.num_buffers == 2 and K == ki.tile_k == 128 else ki.num_buffers
    if (K // ki.split_k) // ki.tile_k < min_k_tiles:
        return False
    # M may be ragged; the kernel handles partial M tiles via OOB clamping,
    # so tile_m > M is legal (and needed for small-M decode shapes).

    m_blocks = _ceil_div(M, ki.tile_m)
    n_blocks = N // ki.tile_n
    if ki.tile_m < _LARGE_M_TILE_MIN and m_blocks > _MAX_M_BLOCKS:
        return False
    if ki.cluster_m > 1 and (M < _CLUSTER_MIN_DIM or m_blocks < _CLUSTER_MIN_TILES):
        return False
    if ki.cluster_n > 1:
        if N < _CLUSTER_MIN_DIM or n_blocks < _CLUSTER_MIN_TILES:
            return False
        if n_blocks % ki.cluster_n != 0:
            return False
    return True


@lru_cache(maxsize=1024)
def default_kernel_name(m: int, n: int, k: int) -> str | None:
    """Pick the first legal PTPC kernel in the fallback's tile preference order."""
    want_tm = min(256, max(16, 1 << (m - 1).bit_length()))
    ordered = sorted(
        # N sweeps are opt-in through tuned rows.
        (ki for ki in kernels_list.values() if not ki.n_sweep),
        key=lambda ki: (abs(ki.tile_m - want_tm), -ki.tile_n, -ki.tile_k),
    )
    return next((ki.name for ki in ordered if kernel_fits_shape(ki, m, n, k)), None)
