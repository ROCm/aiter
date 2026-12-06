# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import math
import os
from typing import Optional

import torch
from torch import Tensor

from aiter import dtypes, logger

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_cu_num, get_gfx_runtime
from ..jit.utils.torch_guard import torch_compile_guard
from ..plugin import route as _route


@compile_ops("module_mhc", develop=True)
def mhc_pre_gemm_sqrsum(
    out: Tensor,
    sqrsum: Tensor,
    x: Tensor,
    fn: Tensor,
    tile_k: int = 128,  # 64 or 128
    w_preshuffle_bf16: int = 0,  # 1: fn is pre-packed BF16 hi/lo from mhc_shuffle_fn
) -> None: ...


def mhc_fn_kb(arch: str | None = None) -> int:
    """k elements per hi/lo interleave block in the packed BF16 ``fn`` layout.

    A lane's fn fragment must cover a whole block, i.e.
    ``vec_tile = tile_k / (warp_size / 16) >= kb``. wave32 reaches 16 at tile_k=32
    and its WMMA path consumes a whole 16-float block as two verbatim fragments;
    wave64 only reaches 8 there, so it uses 8-element blocks and keeps tile_k=32.

    MUST stay in lockstep with ``mhc_fn_kb`` in csrc/kernels/mhc_kernels.cu.
    """
    if arch is None:
        arch = get_gfx_runtime()
    return 16 if arch in ("gfx1250", "gfx1250-strict") else 8


def mhc_shuffle_fn(fn: torch.Tensor, arch: str | None = None) -> torch.Tensor:
    """Pack FP32 ``fn`` into the layout the ``w_preshuffle_bf16`` GEMM reads.

    Each FP32 weight is split into ``hi = bf16(fn)`` and ``lo = bf16(fn - fp32(hi))``;
    bf16 shares fp32's 8-bit exponent, so ``lo`` keeps its magnitude and
    ``hi*x + lo*x`` reconstructs the FP32 product at BF16 MFMA rate.

    The pair is stored block-interleaved. Viewing the (hc_mult3, hc_hidden_size) int32
    output as uint16, for ``kb = mhc_fn_kb()``::

        hi(k) at  row * 2 * hc_hidden_size + (k // kb) * 2 * kb + (k % kb)
        lo(k) at  the same index + kb

    so one block of ``kb`` consecutive k occupies ``kb`` floats -- hi in the first
    half, lo in the second. Element count and row stride are unchanged.

    ``arch`` defaults to the runtime GPU. Pass it explicitly only to build a layout
    for a different target than the one this process is running on.
    """
    assert fn.dtype == torch.float32, f"fn must be fp32, got {fn.dtype}"
    kb = mhc_fn_kb(arch)
    n_row, k = fn.shape
    assert k % kb == 0, f"hc_hidden_size {k} must be divisible by mhc_fn_kb {kb}"
    fn = fn.contiguous()
    hi = fn.to(torch.bfloat16)
    lo = (fn - hi.to(torch.float32)).to(torch.bfloat16)
    out16 = torch.empty(n_row, 2 * k, dtype=torch.int16, device=fn.device)
    blocks = out16.view(n_row, k // kb, 2, kb)
    blocks[:, :, 0, :] = hi.view(torch.int16).view(n_row, k // kb, kb)
    blocks[:, :, 1, :] = lo.view(torch.int16).view(n_row, k // kb, kb)
    return out16.view(torch.int32)


@compile_ops("module_mhc", develop=True)
def mhc_pre_big_fuse(
    post_mix: Tensor,
    comb_mix: Tensor,
    layer_input: Tensor,
    gemm_out_mul: Tensor,
    gemm_out_sqrsum: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    residual: Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
    res_preshuffle: int = 0,
) -> None: ...


@compile_ops("module_mhc", develop=True)
def mhc_pre_big_fuse_rmsnorm(
    post_mix: Tensor,
    comb_mix: Tensor,
    out: Tensor,
    gemm_out_mul: Tensor,
    gemm_out_sqrsum: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    residual: Tensor,
    norm_weight: Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
    res_preshuffle: int = 0,
) -> None: ...


# Keep the pre GEMM reduction tree independent of runtime M for this family.
# The fused output RMSNorm needs a matching native topology pin below. This
# policy also covers large_m_splitk, but not the separate fused post+pre GEMM.
_MHC_STABLE_PRE_FAMILIES = {
    # hc_hidden_size = hc_mult * hidden_size = 4 * 4096.
    ("gfx950", 256, 16384): (16, 128),
}
_MHC_STABLE_PRE_LOGGED: set[tuple[str, int, int]] = set()

# The fused output RMSNorm has its own M-dependent native launch policy.  Keep
# this registry beside the selector pin so runtime telemetry makes both
# invariants explicit. The native kernel owns the matching launch dispatch;
# cross-M GPU tests exercise it, including odd rows and dispatch boundaries.
_MHC_STABLE_RMSNORM_FAMILIES = {
    # (num_rows, residual_block, norm_block)
    ("gfx950", 256, 4096): (2, 512, 512),
}
_MHC_STABLE_RMSNORM_LOGGED: set[tuple[str, int, int]] = set()


def _get_stable_mhc_pre_config(
    arch: str, num_cu: int, hc_hidden_size: int
) -> tuple[int, int] | None:
    """Pinned (split_k, tile_k) for a registered family, else None."""
    return _MHC_STABLE_PRE_FAMILIES.get((arch, num_cu, hc_hidden_size))


def _log_stable_mhc_rmsnorm_family(hidden_size: int) -> None:
    arch = get_gfx_runtime()
    num_cu = get_cu_num()
    family = (arch, num_cu, hidden_size)
    config = _MHC_STABLE_RMSNORM_FAMILIES.get(family)
    if config is None or family in _MHC_STABLE_RMSNORM_LOGGED:
        return
    logger.info(
        "mHC pre stable fused RMSNorm family selected: "
        "arch=%s cu_num=%d hidden_size=%d num_rows=%d "
        "residual_block=%d norm_block=%d "
        "reason=cross_m_layer_input_consistency",
        arch,
        num_cu,
        hidden_size,
        *config,
    )
    _MHC_STABLE_RMSNORM_LOGGED.add(family)


# Pre-shuffled residual layout selected independently with res_preshuffle=1
# (kernel-side tile width: mhc_res_ks).
#   resS[k // KS][head][row][k % KS]  <-  res[row][head][k]
# The tensor keeps its (m, hc_mult, hidden_size) shape and element count; only the
# order of the elements inside the buffer changes. Both the gemm's residual read and
# its next_residual write use this layout, so it stays internal to a stack of layers:
# only the first residual in and the last one out need converting.
MHC_RES_KS = 32
# Block width of the residual layout the gfx1250 Gluon mhc_post_pre path reads and
# writes (its k-step); the HIP kernels keep MHC_RES_KS. Shuffle with ks= this value
# for the Gluon path.
MHC_RES_KS_GLUON = 64


def _validate_mhc_res_input(
    x: torch.Tensor, ks: int = MHC_RES_KS
) -> tuple[int, int, int]:
    assert x.dim() == 3, f"expected a 3D residual, got {x.dim()}D"
    assert x.is_cuda, "residual must be on GPU"
    assert x.is_contiguous(), "residual must be contiguous"
    assert x.dtype in (torch.bfloat16, torch.float16)
    m, hc_mult, hidden_size = x.shape
    assert m > 0 and hc_mult > 0
    assert hidden_size % ks == 0
    return m, hc_mult, hidden_size


@functools.cache
def _get_compiled_mhc_res_layout(
    kind: str, hidden_size: int, hc_mult: int, itemsize: int, ks: int = MHC_RES_KS
):
    from aiter.ops.flydsl.kernels.mhc_res_layout import build_mhc_res_layout_module

    return build_mhc_res_layout_module(kind, hidden_size, hc_mult, ks, itemsize)


def _run_mhc_res_layout(
    kind: str,
    src: torch.Tensor,
    dst: torch.Tensor,
    m: int,
    hc_mult: int,
    hidden_size: int,
    ks: int = MHC_RES_KS,
) -> None:
    from aiter.ops.flydsl.kernels.mhc_res_layout import to_shuffled_row_blocks
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    itemsize = src.element_size()
    # Run indices are uint32 inside the kernel.
    assert (
        m * hc_mult * hidden_size * itemsize < 2**32
    ), "residual exceeds the 4GiB a buffer descriptor can address"
    launcher = _get_compiled_mhc_res_layout(kind, hidden_size, hc_mult, itemsize, ks)
    _run_compiled(
        launcher,
        src,
        dst,
        m,
        to_shuffled_row_blocks(m, ks, itemsize),
        torch.cuda.current_stream(src.device),
    )


def mhc_res_repeat_flydsl(
    hidden_states: torch.Tensor,
    hc_mult: int,
    ks: int = MHC_RES_KS,
) -> torch.Tensor:
    assert hidden_states.dim() == 2
    assert hidden_states.is_cuda
    assert hidden_states.is_contiguous()
    assert hidden_states.dtype in (torch.bfloat16, torch.float16)
    m, hidden_size = hidden_states.shape
    assert m > 0 and hc_mult > 0
    assert hidden_size % ks == 0

    out = torch.empty(
        m,
        hc_mult,
        hidden_size,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    _run_mhc_res_layout("repeat", hidden_states, out, m, hc_mult, hidden_size, ks)
    return out


def mhc_res_shuffle_flydsl(
    residual: torch.Tensor, ks: int = MHC_RES_KS
) -> torch.Tensor:
    m, hc_mult, hidden_size = _validate_mhc_res_input(residual, ks)
    out = torch.empty_like(residual)
    _run_mhc_res_layout("shuffle", residual, out, m, hc_mult, hidden_size, ks)
    return out


def mhc_res_unshuffle_flydsl(
    shuffled: torch.Tensor, ks: int = MHC_RES_KS
) -> torch.Tensor:
    m, hc_mult, hidden_size = _validate_mhc_res_input(shuffled, ks)
    out = torch.empty_like(shuffled)
    _run_mhc_res_layout("unshuffle", shuffled, out, m, hc_mult, hidden_size, ks)
    return out


MHC_FUSED_POST_PRE_M_UPPER_BOUND = {
    "gfx950": 1024,
    "gfx942": 128,
    "gfx1250": 1024,
}


def mhc_res_shuffle_enabled(m: int, arch: str | None = None) -> bool:
    """Return whether the fused interface may use shuffled residuals.

    Keep this exactly aligned with ``mhc_fused_post_pre``: that interface falls
    back to standalone post + pre at and above the per-architecture bound, and
    the standalone kernels consume the ordinary residual layout.
    """
    if arch is None:
        arch = get_gfx_runtime()
    fused_m_upper_bound = MHC_FUSED_POST_PRE_M_UPPER_BOUND.get(arch, 1024)
    return arch in ("gfx1250", "gfx1250-strict") and 0 < m < fused_m_upper_bound


# Hidden sizes the gfx1250 Gluon mhc_post_pre kernels are tuned for (DSV4-Flash 4096,
# DSV4-Pro 7168); other hidden sizes keep the HIP kernels.
MHC_GLUON_POST_PRE_HIDDEN_SIZES = (4096, 7168)


def _mhc_res_gluon(m: int, hidden_size: int, arch: str | None = None) -> bool:
    """Whether a shuffled residual of m rows and this hidden size is the Gluon
    kernels' (MHC_RES_KS_GLUON blocks): where a residual can be shuffled
    (mhc_res_shuffle_enabled) and the hidden size is a tuned one."""
    return hidden_size in MHC_GLUON_POST_PRE_HIDDEN_SIZES and mhc_res_shuffle_enabled(
        m, arch
    )


_MHC_POST_PRE_BACKENDS = ("hip", "gluon")


def _check_mhc_post_pre_backend(backend: str | None) -> None:
    if backend is not None and backend not in _MHC_POST_PRE_BACKENDS:
        raise ValueError(
            f"mhc_fused_post_pre backend must be None, hip or gluon, got {backend!r}"
        )


def mhc_res_ks(
    m: int,
    hidden_size: int,
    arch: str | None = None,
    backend: str | None = None,
) -> int:
    """Block width of the shuffled residual of m rows: MHC_RES_KS_GLUON where
    mhc_fused_post_pre reads it with the Gluon kernels, MHC_RES_KS (the HIP
    kernels) otherwise. ``backend``: the width for a forced mhc_fused_post_pre
    backend instead of the automatic choice."""
    _check_mhc_post_pre_backend(backend)
    if backend is not None:
        return MHC_RES_KS_GLUON if backend == "gluon" else MHC_RES_KS
    return MHC_RES_KS_GLUON if _mhc_res_gluon(m, hidden_size, arch) else MHC_RES_KS


def _check_mhc_res_preshuffle_arch(shuffled: bool, arch: str) -> None:
    if shuffled and arch not in ("gfx1250", "gfx1250-strict"):
        raise ValueError(
            f"res_preshuffle=1 is only supported on gfx1250, got {arch}; "
            "use res_preshuffle=0 (BF16 compute is controlled independently)"
        )


def mhc_res_layout_fake(residual: torch.Tensor, ks: int | None = None) -> torch.Tensor:
    return torch.empty_like(residual)


@torch_compile_guard(mutates_args=[], gen_fake=mhc_res_layout_fake)
def mhc_res_shuffle(residual: torch.Tensor, ks: int | None = None) -> torch.Tensor:
    """res[row][head][k] -> resS[k//ks][head][row][k%ks], same shape. ks: the
    block width; None (default) takes the one mhc_fused_post_pre reads for these
    rows (mhc_res_ks)."""
    if ks is None:
        ks = mhc_res_ks(residual.size(0), residual.size(-1))
    return mhc_res_shuffle_flydsl(residual, ks)


def mhc_res_repeat_fake(
    hidden_states: torch.Tensor,
    hc_mult: int,
    res_preshuffle: bool = False,
    ks: int | None = None,
) -> torch.Tensor:
    return torch.empty(
        hidden_states.size(0),
        hc_mult,
        hidden_states.size(1),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )


@torch_compile_guard(mutates_args=[], gen_fake=mhc_res_repeat_fake)
def mhc_res_repeat(
    hidden_states: torch.Tensor,
    hc_mult: int,
    res_preshuffle: bool = False,
    ks: int | None = None,
) -> torch.Tensor:
    """Repeat ``[m, hidden]`` into an mHC residual, optionally pre-shuffled.

    The shuffled branch writes the kernel layout directly, avoiding an
    intermediate ``[m, hc_mult, hidden]`` repeat followed by another full
    shuffle copy. ``ks``: the block width; None (default) takes the one
    mhc_fused_post_pre reads for these rows (mhc_res_ks).
    """
    assert (
        hidden_states.ndim == 2
    ), f"hidden_states must be 2D, got {tuple(hidden_states.shape)}"
    assert hc_mult > 0, f"hc_mult must be positive, got {hc_mult}"
    m = hidden_states.size(0)
    if not res_preshuffle or not mhc_res_shuffle_enabled(m):
        return hidden_states.unsqueeze(-2).repeat(1, hc_mult, 1)

    if ks is None:
        ks = mhc_res_ks(m, hidden_states.size(1))
    return mhc_res_repeat_flydsl(hidden_states, hc_mult, ks)


@torch_compile_guard(mutates_args=[], gen_fake=mhc_res_layout_fake)
def mhc_res_unshuffle(shuffled: torch.Tensor, ks: int | None = None) -> torch.Tensor:
    """Inverse of :func:`mhc_res_shuffle` (same ks; None: mhc_res_ks)."""
    if ks is None:
        ks = mhc_res_ks(shuffled.size(0), shuffled.size(-1))
    return mhc_res_unshuffle_flydsl(shuffled, ks)


def get_mhc_pre_splitk(
    m: int, hc_hidden_size: int, w_preshuffle_bf16: bool = False
) -> tuple[int, int]:
    # Include the runtime family in the cache key so a configuration selected
    # for another architecture/CU count cannot bypass the stability pin.
    return _get_mhc_pre_splitk(
        m, hc_hidden_size, w_preshuffle_bf16, get_gfx_runtime(), get_cu_num()
    )


@functools.lru_cache(maxsize=1024)
def _get_mhc_pre_splitk(
    m: int, hc_hidden_size: int, w_preshuffle_bf16: bool, arch: str, num_cu: int
) -> tuple[int, int]:
    prefetch_stages = 2
    tile_m = 16 * 4
    stable_config = _get_stable_mhc_pre_config(arch, num_cu, hc_hidden_size)
    if stable_config is not None:
        family = (arch, num_cu, hc_hidden_size)
        if family not in _MHC_STABLE_PRE_LOGGED:
            logger.info(
                "mHC pre stable split-K family selected: "
                "arch=%s cu_num=%d hc_hidden_size=%d split_k=%d tile_k=%d "
                "reason=cross_m_reduction_tree",
                arch,
                num_cu,
                hc_hidden_size,
                *stable_config,
            )
            _MHC_STABLE_PRE_LOGGED.add(family)
        return stable_config
    # Vector LDS weight reads shorten the gfx1250 BF16 loop. More split-K
    # workgroups improve latency hiding for large M without changing FP32 tuning.
    prefill_tg_factor = (
        8
        if w_preshuffle_bf16
        and arch in ("gfx1250", "gfx1250-strict")
        and num_cu == 256
        and m >= 2048
        and hc_hidden_size in (4 * 4096, 4 * 7168)
        else 4
    )
    tile_k_tg_dict = (
        {
            128: 2 * num_cu,
            64: 4 * num_cu,
        }
        if arch.startswith("gfx9")
        else {
            64: prefill_tg_factor * num_cu,
        }
    )
    selected_splitk = 1
    selected_tile_k = 64
    num_tg_m = (m + tile_m - 1) // tile_m
    selected_score = num_tg_m / (num_cu * tile_k_tg_dict[selected_tile_k])
    selected_score = selected_score / math.ceil(selected_score)
    for tile_k, meanwhile_tg in tile_k_tg_dict.items():
        if (hc_hidden_size % tile_k) != 0:
            continue
        for splitk in range(1, num_cu + 1):
            if hc_hidden_size % (splitk * tile_k) != 0 or (hc_hidden_size // splitk) < (
                tile_k * prefetch_stages
            ):
                continue
            num_tg = num_tg_m * splitk
            score = num_tg / meanwhile_tg
            score = score / math.ceil(score)
            if selected_score < score:
                selected_splitk = splitk
                selected_tile_k = tile_k
                selected_score = score
            # print(f"{selected_score=} {selected_splitk=} {selected_tile_k=} {score=} {splitk=} {tile_k=}")
            if num_tg > meanwhile_tg * 2:
                break

    return selected_splitk, selected_tile_k


def _mhc_fused_valid_splitk(hidden_size, tile_k, num_cu, prefetch_stages=2):
    return [
        sk
        for sk in range(1, num_cu + 1)
        if hidden_size % (sk * tile_k) == 0
        and (hidden_size // sk) >= tile_k * prefetch_stages
    ]


def _mhc_fused_fill_splitk(m, valid_splitk, num_cu):
    """Pick the split-k whose total grid best fills the device a few waves deep.

    Empirically the optimum sits near total_blocks ~= 32*num_cu, i.e.
    splitk ~= 32*num_cu/m, snapped (geometrically) to the nearest valid divisor.
    """
    ideal = max(1.0, 32.0 * num_cu / m)
    return min(valid_splitk, key=lambda sk: (abs(math.log(sk) - math.log(ideal)), -sk))


# gfx950, 256 CUs, packed BF16 hi/lo projection: in this row range the fused
# post+pre GEMM with 32-row, 64-wide tiles is faster than standalone mhc_post +
# mhc_pre (measured on MI350X for these hidden sizes, up to the upper row count).
# The range starts above 8 * 256 rows, where mhc_post switches to non-temporal
# stores. With the tiles _mhc_fused_config_gfx950_256 selects otherwise, the fused
# GEMM is slower than post + pre there.
MHC_FUSED_PREFILL_M_MIN_GFX950 = 2049
MHC_FUSED_PREFILL_M_MAX_GFX950 = 65536
MHC_FUSED_PREFILL_HIDDEN_SIZES_GFX950 = (4096, 7168)


def _mhc_fused_prefill_config_gfx950_256(m, hidden_size):
    """(split_k, tile_m, tile_n, tile_k) of the fused GEMM at prefill row counts,
    or None where post + pre is kept."""
    if (
        hidden_size not in MHC_FUSED_PREFILL_HIDDEN_SIZES_GFX950
        or not MHC_FUSED_PREFILL_M_MIN_GFX950 <= m <= MHC_FUSED_PREFILL_M_MAX_GFX950
    ):
        return None
    # 448 (hidden 7168) or 512 (hidden 4096) K elements per split; 16 splits for
    # both below 2816 rows, where 8 would leave the grid short of two rounds.
    split_k = 16 if hidden_size == 7168 or m < 2816 else 8
    if hidden_size % (split_k * 64) != 0:
        return None
    return split_k, 32, 32, 64


# gfx950, 256 CUs, FP32 projection weights: up to this row count mhc_fused_post_pre
# runs post + pre with regular stores in mhc_post. mhc_post on its own switches to
# non-temporal stores above 8 * cu_num rows; mhc_pre reads that residual back at
# once, and up to this row count it reads it faster after regular stores on both
# MI350X and MI355X (1.02x to 1.13x for hidden sizes 4096, 5120 and 7168). Above it
# the two devices disagree and MI355X no longer gains. The results are the same bits.
MHC_POST_PRE_REGULAR_STORE_M_MAX_GFX950 = 8192


def _mhc_post_pre_regular_stores_gfx950(m, w_preshuffle_bf16, arch, backend) -> bool:
    """Whether the unfused post + pre of mhc_fused_post_pre keeps regular stores."""
    return (
        not w_preshuffle_bf16
        and arch == "gfx950"
        and backend in (None, "hip")
        and 8 * 256 < m <= MHC_POST_PRE_REGULAR_STORE_M_MAX_GFX950
        and get_cu_num() == 256
        and not any(
            os.environ.get(name) is not None
            for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
        )
    )


def _mhc_fused_config_gfx950_256(m, hidden_size, num_cu):
    tile_k = 64 if m >= 2 * hidden_size else 32
    if hidden_size % tile_k != 0:
        tile_k = 32 if tile_k == 64 else 64

    valid = _mhc_fused_valid_splitk(hidden_size, tile_k, num_cu)
    if not valid:
        return 1, 16, 32, tile_k
    splitk = _mhc_fused_fill_splitk(m, valid, num_cu)

    tile_n = 32  # tile_n=16 never wins on this chip
    if tile_k == 32:
        # large-m underfill: geom fill at split_k 2..4 leaves ~1 wave; a 2nd
        # K-reduction wave measured faster. Excludes geom>=8 (small m) and geom=1.
        if 2 <= splitk <= 4 and (2 * splitk) in valid:
            splitk = 2 * splitk
        tile_m = 32 if (m + 31) // 32 * splitk >= num_cu else 16
    else:  # tile_k == 64: tile_m=32 would overflow LDS, keep 16
        tile_m = 16
        # the compute-bound wide-k path wants >=2 K-reduction waves; fill gives
        # sk=1 at this m but sk=2 is ~2-5% faster (measured m>=8192).
        if splitk < 2 and 2 in valid:
            splitk = 2
    return splitk, tile_m, tile_n, tile_k


def _mhc_fused_config_gfx942_80(m, hidden_size, num_cu):
    tile_k = 32 if (hidden_size <= 4096 and m <= 128) else 64
    if hidden_size % tile_k != 0:
        tile_k = 32 if tile_k == 64 else 64

    valid = _mhc_fused_valid_splitk(hidden_size, tile_k, num_cu)
    if not valid:
        return 1, 16, 32, tile_k

    tile_n = 32  # tile_n=16 never wins on this chip
    tile_m = 16  # tile_m=32 (fn-reuse) never wins on this low-CU part
    if tile_k == 64:
        # deep fill: optimum ~= 12.8*num_cu total blocks; small m saturates the cap.
        m_blocks = (m + 15) // 16
        ideal = max(1.0, 12.8 * num_cu / m_blocks)
        splitk = min(valid, key=lambda sk: (abs(math.log(sk) - math.log(ideal)), -sk))
        if splitk < 2 and 2 in valid:  # large-m underfill; sk>=2 measured faster
            splitk = 2
    else:  # tile_k == 32 small-problem path: shallow ~2-wave fill
        splitk = _mhc_fused_fill_splitk(m, valid, num_cu)
    return splitk, tile_m, tile_n, tile_k


def _mhc_fused_config_gfx1250_256(m, hidden_size, num_cu):
    """Tuned on the pair (this gemm + the mhc_pre_big_fuse reduction that always
    follows it), not on the gemm alone. The reduction reads (split_k, m, hc_mult3)
    and (split_k, m), so its cost grows with split_k: tuning the gemm in isolation
    picks split_k up to 4x too deep and loses ~1.06x end-to-end at m<=512.

    Thresholds below were measured at num_cu=256 only; they are written relative to
    num_cu because they are occupancy-driven, not because the scaling was verified.
    """
    tile_k = 32 if hidden_size % 32 == 0 else 64
    # k_loop >= 1 is enough: the LDS/fn ring guards every prefetch against k_loop
    # (verified bit-exact against split_k=1), and small m wants a deep split.
    valid = _mhc_fused_valid_splitk(hidden_size, tile_k, num_cu, prefetch_stages=1)
    if not valid:
        return 1, 16, 32, tile_k

    tile_n = 32  # re-measured over tile_n in {16, 32}: 16 never wins

    # split_k, snapped DOWN to a legal divisor -- never to the geometrically nearest
    # one, which on a coarse lattice overshoots badly (hidden=5120, m=512: split_k=80
    # is 1.48x slower than 40).
    if m <= num_cu:
        # launch-bound: the optimum holds split_k*m ~= 32*num_cu. Deeper stops paying
        # (the reduction grows with split_k), shallower starves the gemm grid.
        target = max(1, 32 * num_cu // m)
    elif m <= 2 * num_cu:
        target = num_cu // 8  # short plateau between the two regimes
    else:
        # the optimum tracks the largest power of two <= 128*num_cu/m; flooring to a
        # power of two matters (a plain geometric snap overshoots at every m that is
        # not one, e.g. m=3072 wants 8, not 14)
        ideal = int(max(1.0, 128.0 * num_cu / m))
        target = 1 << (ideal.bit_length() - 1)
    below = [sk for sk in valid if sk <= target]
    splitk = max(below) if below else min(valid)

    # tile_m. Small m keeps 16: with the pair's shallower split_k the fn-reuse grid no
    # longer fills the device (this is the opposite of what tuning the gemm alone says).
    # tile_m=64 pays off (up to 1.07x at m=8192/16384) only where its grid tiles whole
    # waves exactly; at m=6144 or 12288, where it does not, it loses up to 1.09x.
    if m <= 1.5 * num_cu:
        tile_m = 16
    elif m >= 16 * num_cu and m % 64 == 0 and ((m // 64) * splitk) % num_cu == 0:
        tile_m = 64
    else:
        tile_m = 32
    return splitk, tile_m, tile_n, tile_k


def _mhc_fused_bf16_shuffled_config_gfx1250_256(m, hidden_size, config):
    """GEMM + RMSNorm reduction tuning for packed weights and shuffled residuals.

    Measured on gfx1250/256 CU for N=4096/7168. Keep the prior policy for
    unaligned/tail shapes; the tuned ranges cover M=32..16384 in steps of 32.
    Plain residuals and FP32 GEMM retain their independent existing policy.
    """
    if hidden_size not in (4096, 7168) or not 32 <= m <= 16384 or m % 32:
        return config
    split_k, tile_m, tile_n, tile_k = config
    if hidden_size == 7168:
        if m <= 96:
            split_k, tile_m = 112, 16
        elif m <= 256:
            split_k, tile_m = 112, 32
        elif m <= 384 or 512 < m <= 640:
            split_k, tile_m = 56, 32
        elif 640 < m <= 1024:
            # The direct-store pipeline favors tile_m=32 in this range.
            split_k, tile_m = 32, 32
    elif 128 < m <= 384 or 512 < m <= 640:
        split_k, tile_m = 64, 32
    # Extend tile_m=64 to M>=2048 only when the grid fills whole CU waves.
    if m >= 2048 and m % 64 == 0 and ((m // 64) * split_k) % 256 == 0:
        tile_m = 64
    return split_k, tile_m, tile_n, tile_k


def _mhc_fused_config_default(m, hidden_size, num_cu):
    """Generic fallback for untuned chips: pick (split_k, tile_k) by the occupancy
    scoring search (how many thread-groups fit vs. how many the device can run at
    once), with tile_m fixed at 16 (single mfma band, no fn-reuse path) to avoid the
    tile_m=32 regression seen on low-CU parts that aren't tuned yet. tile_n is then
    chosen to fill the grid."""
    prefetch_stages = 2
    tile_m = 16
    # thread-groups the device can keep in flight per tile_k (smaller tile_k => more)
    tile_k_tg_dict = {
        64: 2 * num_cu,
        32: 4 * num_cu,
    }
    num_tg_m = (m + tile_m - 1) // tile_m

    selected_splitk = 1
    selected_tile_k = 32 if hidden_size % 32 == 0 else 64
    selected_score = -1.0
    for tile_k, meanwhile_tg in tile_k_tg_dict.items():
        if hidden_size % tile_k != 0:
            continue
        for splitk in range(1, num_cu + 1):
            if hidden_size % (splitk * tile_k) != 0 or (hidden_size // splitk) < (
                tile_k * prefetch_stages
            ):
                continue
            num_tg = num_tg_m * splitk
            # occupancy fill ratio, penalize the partial last wave (closer to 1 = better)
            score = num_tg / meanwhile_tg
            score = score / math.ceil(score)
            if score > selected_score:
                selected_splitk = splitk
                selected_tile_k = tile_k
                selected_score = score
            if num_tg > meanwhile_tg * 2:
                break

    m_blocks = (m + tile_m - 1) // tile_m
    tile_n = 16 if num_cu * 2 > m_blocks * selected_splitk else 32
    return selected_splitk, tile_m, tile_n, selected_tile_k


# gfx950, 256 CUs: settings of the fused post+pre GEMM for the decode and mixed row
# counts at which another setting than the computed one measured faster on MI350X,
# with the inputs in cache and with rotating inputs. The computed setting is the one
# of _mhc_fused_config_gfx950_256, for FP32 fn with the tile_m of
# _MHC_FUSED_FP32_KEEP_TILE_M_GFX950_256. Keyed by (hidden_size, w_preshuffle_bf16);
# a row is (first m, last m, split_k, tile_m, tile_k) and tile_n is 32. Row counts in
# no row keep the computed setting. No row overlaps a row of
# MHC_GRAM_CONFIG_GFX950_256: the default call with fused RMSNorm takes the Gram
# route at those row counts and never asks for a setting of the fused GEMM.
MHC_FUSED_DECODE_CONFIG_GFX950_256 = {
    (4096, True): (
        (625, 768, 32, 32, 64),
        (769, 992, 16, 32, 64),
    ),
    (7168, False): (
        (705, 768, 32, 32, 32),
        (775, 864, 28, 32, 32),
        (865, 1023, 16, 32, 32),
    ),
    (7168, True): (
        (353, 416, 56, 32, 64),
        (417, 464, 16, 32, 32),
        (513, 576, 28, 32, 64),
        (641, 864, 28, 32, 64),
        (865, 1023, 16, 32, 64),
    ),
}


def _mhc_fused_decode_config_gfx950_256(m, hidden_size, w_preshuffle_bf16):
    """(split_k, tile_m, tile_n, tile_k) of MHC_FUSED_DECODE_CONFIG_GFX950_256 for m
    rows, or None where the computed setting is kept."""
    key = (hidden_size, bool(w_preshuffle_bf16))
    rows = MHC_FUSED_DECODE_CONFIG_GFX950_256.get(key, ())
    for m_first, m_last, split_k, tile_m, tile_k in rows:
        if m_first <= m <= m_last:
            return split_k, tile_m, 32, tile_k
    return None


# Per-chip tuned config registry, keyed by (gfx_arch, cu_num).
# Each entry: (m, hidden_size, num_cu) -> (splitk, tile_m, tile_n, tile_k).
_MHC_FUSED_POST_PRE_CONFIG = {
    ("gfx950", 256): _mhc_fused_config_gfx950_256,
    ("gfx942", 80): _mhc_fused_config_gfx942_80,
    ("gfx1250", 256): _mhc_fused_config_gfx1250_256,
}


# gfx950, 256 CUs, FP32 fn, m <= 1024, keyed by hidden_size: m ranges that keep the
# policy's tile_m=32. Elsewhere tile_m=16 at the policy's split_k measured faster for
# the complete call (MI355X). Each range is one (split_k, ceil(m/32)) segment of the
# policy. Other hidden sizes and packed BF16 fn keep the policy. tile_m does not
# change the outputs.
_MHC_FUSED_FP32_KEEP_TILE_M_GFX950_256 = {
    4096: ((97, 128), (993, 1024)),
    5120: ((481, 512), (993, 1024)),
    7168: ((97, 103), (481, 512), (993, 1024)),
}


@functools.lru_cache(maxsize=1024)
def get_mhc_fused_post_pre_config(
    m: int,
    hidden_size: int,
    w_preshuffle_bf16: bool = False,
    res_preshuffle: bool = False,
) -> tuple[int, int, int, int]:
    """Select (split_k, tile_m, tile_n, tile_k) for the fused post+pre GEMM.

    Looks up a per-chip tuned policy keyed by (gfx_arch, cu_num); falls back to a
    conservative default for untuned chips. On gfx950 with 256 CUs the measured rows
    of MHC_FUSED_DECODE_CONFIG_GFX950_256 come first. Packed BF16 with shuffled
    residuals has separate GEMM + reduction tuning. K = hidden_size per stream.
    """
    num_cu = get_cu_num()
    try:
        arch = get_gfx_runtime()
    except Exception:  # noqa: BLE001
        arch = "unknown"
    _check_mhc_res_preshuffle_arch(res_preshuffle, arch)
    if w_preshuffle_bf16 and not res_preshuffle and (arch, num_cu) == ("gfx950", 256):
        prefill = _mhc_fused_prefill_config_gfx950_256(m, hidden_size)
        if prefill is not None:
            return prefill
    if (arch, num_cu) == ("gfx950", 256) and not res_preshuffle:
        decode = _mhc_fused_decode_config_gfx950_256(m, hidden_size, w_preshuffle_bf16)
        if decode is not None:
            return decode
    policy = _MHC_FUSED_POST_PRE_CONFIG.get((arch, num_cu), _mhc_fused_config_default)
    split_k, tile_m, tile_n, tile_k = policy(m, hidden_size, num_cu)
    if (arch, num_cu) == ("gfx950", 256) and not w_preshuffle_bf16 and m <= 1024:
        keep = _MHC_FUSED_FP32_KEEP_TILE_M_GFX950_256.get(hidden_size)
        if keep is not None and not any(lo <= m <= hi for lo, hi in keep):
            tile_m = 16
    if (
        w_preshuffle_bf16
        and res_preshuffle
        and arch in ("gfx1250", "gfx1250-strict")
        and num_cu == 256
        and 1 <= m <= 1024
    ):
        # Direct residual stores change the best GEMM + reduction configuration.
        # Keep the packed decode policy separate from FP32 and prefill tuning.
        if hidden_size == 7168 and 512 < m <= 768:
            tile_m = 16
        elif hidden_size == 4096 and 960 < m:
            split_k = 16
    if (
        w_preshuffle_bf16
        and res_preshuffle
        and arch in ("gfx1250", "gfx1250-strict")
        and num_cu == 256
    ):
        return _mhc_fused_bf16_shuffled_config_gfx1250_256(
            m, hidden_size, (split_k, tile_m, tile_n, tile_k)
        )
    return split_k, tile_m, tile_n, tile_k


def mhc_pre_fake(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,  # if 0, only do pre for hc_head
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    large_m_splitk: bool = False,
    w_preshuffle_bf16: int = 0,
    res_preshuffle: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = residual.size(0)
    hc_mult = residual.size(1)
    hidden_size = residual.size(2)
    device = residual.device
    post_mix = torch.empty(m, hc_mult, 1, dtype=dtypes.fp32, device=device)
    comb_mix = torch.empty(m, hc_mult, hc_mult, dtype=dtypes.fp32, device=device)
    layer_input = torch.empty(m, hidden_size, dtype=dtypes.bf16, device=device)
    return post_mix, comb_mix, layer_input


@torch_compile_guard(mutates_args=[], gen_fake=mhc_pre_fake)
@_route(op="mhc_pre", version=1)
def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,  # if 0, only do pre for hc_head
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    large_m_splitk: bool = False,
    w_preshuffle_bf16: int = 0,  # 1: fn is pre-packed BF16 hi/lo from mhc_shuffle_fn
    res_preshuffle: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pre half of MHC: normalise, score the heads, and mix.

    Returns ``(post_mix, comb_mix, layer_input)`` -- three newly allocated
    tensors. Nothing is written through the arguments, which is what the
    ``mutates_args=[]`` on the guard above already declares; a provider
    serving this contract allocates its own outputs and returns them.

    ``sinkhorn_repeat=0`` runs the pre step for the hc head only.
    ``w_preshuffle_bf16`` and ``res_preshuffle`` say that ``fn`` and
    ``residual`` already arrive packed, so a provider must read them as given
    rather than assume row-major.
    """
    if res_preshuffle and mhc_res_shuffle_enabled(residual.size(0)):
        residual = mhc_res_unshuffle(residual)
    m = residual.size(0)
    hc_mult = residual.size(1)
    hidden_size = residual.size(2)
    hc_mult3 = fn.size(0)
    assert hc_mult3 == hc_mult * 2 + hc_mult * hc_mult or (
        hc_mult3 == hc_mult and sinkhorn_repeat == 0
    )
    hc_hidden_size = hc_mult * hidden_size
    # The tuned packed-weight policy targets the standard four-stream pre GEMM.
    packed_config = bool(w_preshuffle_bf16) and hc_mult == 4 and hc_mult3 == 24
    if large_m_splitk:
        selected_splitk, selected_tile_k = get_mhc_pre_splitk_large_m(
            m, hc_hidden_size, w_preshuffle_bf16=packed_config
        )
    else:
        selected_splitk, selected_tile_k = get_mhc_pre_splitk(
            m, hc_hidden_size, w_preshuffle_bf16=packed_config
        )
    device = residual.device
    out_pad = torch.empty(
        selected_splitk, m, (hc_mult3 + 31) // 32 * 32, dtype=dtypes.fp32, device=device
    )
    out = out_pad[:, :, :hc_mult3]
    sqrsum = torch.empty(selected_splitk, m, dtype=dtypes.fp32, device=device)
    # The packed-weight flag selects BF16 compute. The public interface has
    # already restored an ordinary residual layout when requested above.
    mhc_pre_gemm_sqrsum(
        out,
        sqrsum,
        residual,
        fn,
        selected_tile_k,
        w_preshuffle_bf16=w_preshuffle_bf16,
    )
    # out = out.sum(0)
    # sqrsum = sqrsum.sum(0)

    post_mix = torch.empty(m, hc_mult, 1, dtype=dtypes.fp32, device=device)
    comb_mix = torch.empty(m, hc_mult, hc_mult, dtype=dtypes.fp32, device=device)
    layer_input = torch.empty(m, hidden_size, dtype=dtypes.bf16, device=device)
    if norm_weight is not None:
        _log_stable_mhc_rmsnorm_family(hidden_size)
        mhc_pre_big_fuse_rmsnorm(
            post_mix,
            comb_mix,
            layer_input,
            out,
            sqrsum,
            hc_scale,
            hc_base,
            residual,
            norm_weight,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            norm_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
    else:
        mhc_pre_big_fuse(
            post_mix,
            comb_mix,
            layer_input,
            out,
            sqrsum,
            hc_scale,
            hc_base,
            residual,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )

    return post_mix, comb_mix, layer_input


@compile_ops("module_mhc", fc_name="mhc_post", develop=True)
def _mhc_post(
    out: Tensor,
    x: Tensor,
    residual: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    store_nt: int = -1,
) -> None: ...


@torch_compile_guard(mutates_args=["out"], gen_fake=lambda *args, **kwargs: None)
@_route(op="mhc_post", version=1)
def mhc_post(
    out: torch.Tensor,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    store_nt: int = -1,
    res_preshuffle: bool = False,
) -> None:
    """The post half of MHC: combine the mixed heads back into ``out``.

    Returns nothing. ``out`` is the result and is written in place, which the
    ``mutates_args=["out"]`` on the guard above declares; a provider serving
    this contract must leave it fully written, since a caller has no return
    value to tell a skipped row from a correct one.

    ``res_preshuffle`` says ``residual`` arrives packed; it is unshuffled here
    when the row count makes that layout active.
    """
    if res_preshuffle and mhc_res_shuffle_enabled(residual.size(0)):
        residual = mhc_res_unshuffle(residual)
    _mhc_post(out, x, residual, post_layer_mix, comb_res_mix, store_nt)


@compile_ops("module_mhc", fc_name="mhc_post_reduce", develop=True)
def _mhc_post_reduce(
    out: Tensor,
    x: Tensor,
    residual: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    pre_mix: Tensor | None = None,
    store_nt: int = -1,
) -> None: ...


@torch_compile_guard(mutates_args=["out"], gen_fake=lambda *args, **kwargs: None)
def mhc_post_reduce(
    out: torch.Tensor,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None = None,
    store_nt: int = -1,
) -> None:
    """`mhc_post` with its ``hc_mult`` output streams reduced in the epilogue.

    Writes ``out`` (m, hidden_size), contiguous, in place; the
    (m, hc_mult, hidden_size) result of `mhc_post` is never stored. Each stream
    is computed and rounded to the input dtype exactly as `mhc_post` writes it,
    then the streams are summed in FP32 with ``h`` ascending:

    - ``pre_mix`` (m, hc_mult) FP32: ``sum_h pre_mix[:, h] * stream_h``, each
      product and each sum rounded on its own (no FMA);
    - ``pre_mix=None``: ``(sum_h stream_h) / hc_mult``, the mean.

    The result is bit-identical to `mhc_post` followed by that reduction in
    FP32 and a cast back to the input dtype. ``residual`` is the plain
    (m, hc_mult, hidden_size) layout: this op has no ``res_preshuffle``.
    Coverage is `mhc_post_reduce_supported`; anything else raises, as do
    operands on different devices and an ``out`` that overlaps an input.
    """
    # The launch takes the current stream: make it residual's device's.
    with torch.cuda.device(residual.device):
        _mhc_post_reduce(
            out, x, residual, post_layer_mix, comb_res_mix, pre_mix, store_nt
        )


def _mhc_post_tile(hidden_size: int, arch: str, with_256: bool) -> int:
    """The residual tile `mhc_post` takes for ``hidden_size``, 0 for none.

    The widest of 1024 / 512 / 256 columns that divides ``hidden_size`` and fits
    at least twice -- a dispatch rule kept from the launch's old check (the
    kernels also run one tile per work-group), which leaves every shape that ran
    before on its old tile; gfx942 has no 1024-column tile, and the reduce
    epilogue no 256-column body (``with_256=False``).

    MUST stay in lockstep with ``mhc_post_tile`` in csrc/kernels/mhc_kernels.cu,
    which every `mhc_post` / `mhc_post_reduce` launch dispatches on;
    ``op_tests/test_mhc.py`` sweeps hidden sizes and checks the two agree.
    """
    for tile in (1024, 512, 256):
        if (tile == 1024 and arch == "gfx942") or (tile == 256 and not with_256):
            continue
        if hidden_size % tile == 0 and hidden_size >= 2 * tile:
            return tile
    return 0


def mhc_post_supported(
    hidden_size: int,
    hc_mult: int,
    dtype: torch.dtype,
    arch: str | None = None,
) -> bool:
    """True where :func:`mhc_post` runs: ``hc_mult`` 4, BF16 or FP16, and a
    ``hidden_size`` with a residual tile on ``arch`` (default: the live GPU).
    Elsewhere it raises; callers check this first and keep their own path."""
    if arch is None:
        arch = get_gfx_runtime()
    return (
        hc_mult == 4
        and dtype in (dtypes.bf16, dtypes.fp16)
        and _mhc_post_tile(hidden_size, arch, with_256=True) != 0
    )


def mhc_post_reduce_supported(
    hidden_size: int,
    hc_mult: int,
    dtype: torch.dtype,
    arch: str | None = None,
) -> bool:
    """True where :func:`mhc_post_reduce` runs: as :func:`mhc_post_supported`,
    without the 256-column tile. So hidden sizes a multiple of 256 but not of
    512 are refused, and so is 512 itself (its 512-column tile does not fit
    twice); 1024 runs on 512-column tiles."""
    if arch is None:
        arch = get_gfx_runtime()
    return (
        hc_mult == 4
        and dtype in (dtypes.bf16, dtypes.fp16)
        and _mhc_post_tile(hidden_size, arch, with_256=False) != 0
    )


def get_mhc_pre_splitk_large_m(
    m: int, hc_hidden_size: int, w_preshuffle_bf16: bool = False
) -> tuple[int, int]:
    """Split-K policy for gfx950 large-M post_pre kernel (M > 1024)."""
    arch = get_gfx_runtime()
    num_cu = get_cu_num()
    # A pinned family must own this path too. The short-circuit below changes
    # split-K exactly at its M >= 8192 boundary, which would otherwise
    # reintroduce the M dependence this pin exists to remove.
    if _get_stable_mhc_pre_config(arch, num_cu, hc_hidden_size) is not None:
        return get_mhc_pre_splitk(
            m, hc_hidden_size, w_preshuffle_bf16=w_preshuffle_bf16
        )
    if arch == "gfx950" and m >= 8192 and hc_hidden_size % (8 * 64) == 0:
        return 8, 64
    return get_mhc_pre_splitk(m, hc_hidden_size, w_preshuffle_bf16=w_preshuffle_bf16)


@compile_ops("module_mhc", develop=True)
def mhc_fused_post_pre_gemm_sqrsum(
    gemm_out_mul: Tensor,
    gemm_out_sqrsum: Tensor,
    next_residual: Tensor,
    layer_input: Tensor,
    residual_in: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    fn: Tensor,
    tile_m: int = 16,  # 16, 32 or 64
    tile_n: int = 32,  # 16 or 32
    tile_k: int = 32,  # 32 or 64
    w_preshuffle_bf16: int = 0,  # 0: FP32; 1: packed BF16 hi/lo
    res_preshuffle: int = 0,  # 0: plain; 1: shuffled residual (gfx1250 only)
) -> None: ...


def mhc_fused_post_pre_fake(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    force_fused: bool = False,
    w_preshuffle_bf16: bool = False,  # True: packed BF16 hi/lo
    res_preshuffle: bool = False,  # True: shuffled residual (gfx1250 only)
    backend: str | None = None,  # None: automatic; "hip" / "gluon": forced
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = layer_input.size(0)
    hc_mult = residual_in.size(1)
    hidden_size = residual_in.size(2)
    device = layer_input.device
    post_mix = torch.empty(m, hc_mult, 1, dtype=dtypes.fp32, device=device)
    comb_mix = torch.empty(m, hc_mult, hc_mult, dtype=dtypes.fp32, device=device)
    layer_input_out = torch.empty(m, hidden_size, dtype=dtypes.bf16, device=device)
    next_residual = torch.empty_like(residual_in)
    return post_mix, comb_mix, layer_input_out, next_residual


@torch_compile_guard(mutates_args=[], gen_fake=mhc_fused_post_pre_fake)
def mhc_fused_post_pre_large_m(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    w_preshuffle_bf16: bool = False,  # True: packed BF16 hi/lo
    res_preshuffle: bool = False,  # plain residuals only for this entry point
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """gfx950 large-M post+pre (M > 1024): upstream ``mhc_post`` + ``mhc_pre``."""
    if res_preshuffle:
        raise ValueError(
            "mhc_fused_post_pre_large_m requires res_preshuffle=0; "
            "shuffled residuals require mhc_fused_post_pre on gfx1250"
        )
    m = residual_in.size(0)

    if post_layer_mix.ndim == 3 or not post_layer_mix.is_contiguous():
        post_layer_mix = post_layer_mix.contiguous()
    if not comb_res_mix.is_contiguous():
        comb_res_mix = comb_res_mix.contiguous()
    if not residual_in.is_contiguous():
        residual_in = residual_in.contiguous()
    if not layer_input.is_contiguous():
        layer_input = layer_input.contiguous()
    if not fn.is_contiguous():
        fn = fn.contiguous()
    if norm_weight is not None and not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()

    next_residual = torch.empty_like(residual_in)
    post_store_nt = 0 if m > 8 * get_cu_num() else -1
    mhc_post(
        next_residual,
        layer_input,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        post_store_nt,
    )
    post_mix, comb_mix, layer_input_out = mhc_pre(
        next_residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
        large_m_splitk=True,
        w_preshuffle_bf16=int(w_preshuffle_bf16),
    )
    return post_mix, comb_mix, layer_input_out, next_residual


def _mhc_fused_post_pre_gluon(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    w_preshuffle_bf16: bool,
    res_preshuffle: bool,
):
    """mhc_fused_post_pre on the gfx1250 Gluon kernels, for a shuffled residual
    (MHC_RES_KS_GLUON blocks). Inputs the Gluon kernels do not take are an error:
    the HIP kernels read MHC_RES_KS blocks."""
    from aiter.ops.triton.fusions.mhc import (
        mhc_post_pre,
        mhc_post_pre_gfx1250_supported,
    )

    hc_mult = residual_in.size(1)
    # phi (K, N) = fn.T: the C-contiguous view the Gluon kernels read.
    phi = fn.T
    if not mhc_post_pre_gfx1250_supported(
        layer_input,
        residual_in,
        phi,
        hc_scale,
        hc_base,
        hc_mult,
        sinkhorn_repeat,
        True,
        norm_weight,
        w_preshuffle_bf16,
    ):
        raise ValueError(
            "mhc_fused_post_pre: the gfx1250 Gluon kernels do not take these "
            "inputs, and the shuffled residual (MHC_RES_KS_GLUON blocks) cannot go "
            "to the HIP kernels; use res_preshuffle=False"
        )
    return mhc_post_pre(
        layer_input,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        phi,
        hc_scale,
        hc_base,
        hc_mult,
        eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_iters=sinkhorn_repeat,
        asymmetric_exp_domain=True,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        w_preshuffle_bf16=w_preshuffle_bf16,
        res_preshuffle=res_preshuffle,
    )


@compile_ops("module_mhc", develop=True)
def mhc_post_pre_gram_gfx950(
    post: Tensor,
    comb: Tensor,
    out: Tensor,
    next_residual: Tensor,
    partials: Tensor,  # (split_k, m, 48) scratch
    layer_input: Tensor,
    residual_in: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
    fn: Tensor,  # fp32, or pre-packed BF16 hi/lo (int32) from mhc_shuffle_fn
    hc_scale: Tensor,
    hc_base: Tensor,
    weight: Tensor,
    rms_eps: float,
    pre_eps: float,
    sink_eps: float,
    norm_eps: float,
    post_mult: float,
    parts: int = 4,  # hidden segments of a row in the finisher
) -> None: ...


# gfx950, 256 CUs: decode row counts at which mhc_fused_post_pre with fused RMSNorm
# takes the Gram-statistics route (csrc/kernels/mhc_post_pre_gram.cu) instead of the
# fused GEMM and mhc_pre_big_fuse_rmsnorm. Keyed by (hidden_size, w_preshuffle_bf16);
# a row (first m, last m, split_k, parts) gives the producer's hidden slabs and the
# finisher's hidden segments per row for those row counts. Every row is a measurement
# on MI350X against the fastest setting of the existing path, with the inputs in the
# cache and with rotating inputs; row counts in no row keep the existing path. The
# launcher has kernels with the sizes of these rows at compile time.
MHC_GRAM_M_MAX_GFX950 = 1023
MHC_GRAM_CONFIG_GFX950_256 = {
    (4096, False): (
        (1, 128, 64, 2),
        (129, 640, 32, 2),
        (641, 768, 16, 1),
        (769, 1008, 32, 1),
    ),
    (4096, True): (
        (65, 400, 32, 2),
        (401, 512, 16, 2),
        (513, 624, 32, 2),
    ),
    (7168, False): (
        (1, 32, 112, 4),
        (33, 704, 56, 2),
    ),
    (7168, True): (
        (33, 208, 56, 4),
        (257, 352, 56, 2),
        (577, 640, 56, 2),
    ),
}


def _mhc_gram_config_gfx950_256(m, hidden_size, w_preshuffle_bf16):
    """(split_k, parts) of the Gram route for m rows, or None where the existing
    path is kept."""
    rows = MHC_GRAM_CONFIG_GFX950_256.get((hidden_size, bool(w_preshuffle_bf16)), ())
    for m_first, m_last, split_k, parts in rows:
        if m_first <= m <= m_last:
            return split_k, parts
    return None


def _mhc_gram_gfx950(
    layer_input, residual_in, post_mix, comb_mix, fn, hc_scale, hc_base, weight, packed
):
    """(split_k, parts) when these tensors take the Gram route on gfx950 (256 CUs
    without a CU mask, a row count of ``MHC_GRAM_CONFIG_GFX950_256``), else None."""
    if weight is None or residual_in.dim() != 3:
        return None
    m, hc_mult, hidden_size = residual_in.shape
    config = _mhc_gram_config_gfx950_256(m, hidden_size, packed)
    if (
        config is None
        or hc_mult != 4
        # The configurations are tuned for the whole device.
        or get_cu_num() != 256
        or any(
            os.environ.get(name) is not None
            for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
        )
    ):
        return None
    # The kernels take contiguous, 16-byte aligned tensors of these shapes and
    # types; every other input keeps the existing path.
    bf16, fp32 = torch.bfloat16, torch.float32
    expected = (
        (layer_input, (m, hidden_size), bf16),
        (residual_in, (m, 4, hidden_size), bf16),
        (post_mix, (m, 4, 1) if post_mix.dim() == 3 else (m, 4), fp32),
        (comb_mix, (m, 4, 4), fp32),
        (fn, (24, 4 * hidden_size), torch.int32 if packed else fp32),
        (hc_scale, (3,), fp32),
        (hc_base, (24,), fp32),
        (weight, (hidden_size,), bf16),
    )
    device = layer_input.device
    if device.type == "cuda" and all(
        tensor.device == device
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0
        for tensor, shape, dtype in expected
    ):
        return config
    return None


@compile_ops("module_mhc", develop=True)
def mhc_post_project_gfx950(
    projection: Tensor,
    sq: Tensor,
    next_residual: Tensor,
    x: Tensor,
    residual: Tensor,
    packed_fn: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
) -> None: ...


@compile_ops("module_mhc", develop=True)
def mhc_finalize_gfx950(
    post: Tensor,
    comb: Tensor,
    out: Tensor,
    projection: Tensor,
    sq: Tensor,
    scale: Tensor,
    base: Tensor,
    residual: Tensor,
    weight: Tensor,
    rms_eps: float,
    pre_eps: float,
    sink_eps: float,
    norm_eps: float,
    post_mult: float,
    repeats: int,
) -> None: ...


# Row counts of the gfx950 two-kernel prefill route (hidden size 7168, fused
# RMSNorm). Below 4096 rows the fused GEMM path of mhc_fused_post_pre is as fast;
# 16384 is the largest row count the route is validated for.
MHC_GFX950_PREFILL_M_MIN = 4096
MHC_GFX950_PREFILL_M_MAX = 16384


def _mhc_post_pre_gfx950_supported(
    layer_input: Tensor,
    residual: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    norm_weight: Tensor | None,
) -> bool:
    # The caller has tested the row count and the packed weights.
    m = layer_input.shape[0]
    # Fixed launch tuning is qualified only for an unmasked 256-CU device.
    if (
        norm_weight is None
        or get_cu_num() != 256
        or any(
            os.environ.get(name) is not None
            for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
        )
    ):
        return False
    # Other shapes, dtypes and views keep the existing dispatch.
    expected = (
        (layer_input, (m, 7168), torch.bfloat16),
        (residual, (m, 4, 7168), torch.bfloat16),
        (post_mix, (m, 4, 1) if post_mix.ndim == 3 else (m, 4), torch.float32),
        (comb_mix, (m, 4, 4), torch.float32),
        (fn, (24, 28672), torch.int32),
        (scale, (3,), torch.float32),
        (base, (24,), torch.float32),
        (norm_weight, (7168,), torch.bfloat16),
    )
    device = layer_input.device
    return device.type == "cuda" and all(
        tensor.device == device
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0
        for tensor, shape, dtype in expected
    )


def _mhc_post_pre_gfx950(
    layer_input: Tensor,
    residual: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    rms_eps: float,
    pre_eps: float,
    sink_eps: float,
    post_mult: float,
    repeats: int,
    norm_weight: Tensor,
    norm_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    m = layer_input.shape[0]
    splits = 4
    device = layer_input.device
    projection_pad = torch.empty((splits, m, 32), dtype=torch.float32, device=device)
    sq = torch.empty((splits, m), dtype=torch.float32, device=device)
    next_residual = torch.empty_like(residual)
    # Consume the caller's explicit mhc_shuffle_fn layout on every call.
    mhc_post_project_gfx950(
        projection_pad,
        sq,
        next_residual,
        layer_input,
        residual,
        fn,
        post_mix.reshape(m, 4),
        comb_mix,
    )
    # The finalizer's outputs are allocated while the producer runs.
    post = torch.empty((m, 4, 1), dtype=torch.float32, device=device)
    comb = torch.empty((m, 4, 4), dtype=torch.float32, device=device)
    out = torch.empty_like(layer_input)
    mhc_finalize_gfx950(
        post,
        comb,
        out,
        projection_pad,
        sq,
        scale,
        base,
        next_residual,
        norm_weight,
        rms_eps,
        pre_eps,
        sink_eps,
        norm_eps,
        post_mult,
        repeats,
    )
    return post, comb, out, next_residual


def _mhc_fused_prefill_gfx950(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    sinkhorn_repeat: int,
    w_preshuffle_bf16: bool,
    backend: str | None,
    arch: str,
) -> bool:
    """Whether a call at or above the fused bound keeps the fused GEMM (gfx950,
    256 CUs without a CU mask, packed weights, see
    ``_mhc_fused_prefill_config_gfx950_256``)."""
    if not w_preshuffle_bf16 or arch != "gfx950" or backend not in (None, "hip"):
        return False
    if residual_in.dim() != 3:
        return False
    m, hc_mult, hidden_size = residual_in.shape
    if (
        hc_mult != 4
        or sinkhorn_repeat <= 0
        or _mhc_fused_prefill_config_gfx950_256(m, hidden_size) is None
        # The tiles are tuned for the whole device.
        or get_cu_num() != 256
        or any(
            os.environ.get(name) is not None
            for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
        )
        # The fused branch asserts these shapes; post + pre reads the tensors as
        # they are.
        or layer_input.shape != (m, hidden_size)
        or post_layer_mix.shape not in ((m, hc_mult), (m, hc_mult, 1))
        or comb_res_mix.shape != (m, hc_mult, hc_mult)
        or fn.shape != (hc_mult * (hc_mult + 2), hc_mult * hidden_size)
    ):
        return False
    # The fused GEMM takes contiguous BF16 tensors; other inputs keep post + pre.
    return layer_input.dtype == residual_in.dtype == dtypes.bf16 and all(
        tensor.is_contiguous()
        for tensor in (layer_input, residual_in, post_layer_mix, comb_res_mix, fn)
    )


@torch_compile_guard(mutates_args=[], gen_fake=mhc_fused_post_pre_fake)
def mhc_fused_post_pre(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    force_fused: bool = False,
    w_preshuffle_bf16: bool = False,  # True: packed BF16 hi/lo
    res_preshuffle: bool = False,  # True: shuffled residual (gfx1250 only)
    backend: str | None = None,  # None: automatic; "hip" / "gluon": forced
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused mhc_post + next mhc_pre (HIP), mirroring ``mhc_pre`` with post-step inputs.

    Post step (from preceding layer's pre):
        ``layer_input`` (attn/ffn output), ``residual_in``, ``post_layer_mix``, ``comb_res_mix``.

    Pre step (next layer): same ``fn`` / ``hc_scale`` / ``hc_base`` as ``mhc_pre``.

    Returns ``(post_mix, comb_mix, layer_input_out, next_residual)`` -- next pre mixes,
    folded layer input, and the new residual stream for the following layer's post.

    ``force_fused``: when True, select the fused HIP path, except for the existing
    gfx950 large-M post+pre specialization with plain residuals. When False
    (default), larger ``m`` with plain residuals falls back to ``mhc_post`` +
    ``mhc_pre`` (threshold depends on the detected GPU arch). On gfx950 with 256
    CUs, packed weights (``w_preshuffle_bf16=True``) keep the fused path for ``m``
    from ``MHC_FUSED_PREFILL_M_MIN_GFX950`` to ``MHC_FUSED_PREFILL_M_MAX_GFX950``
    and ``hidden_size`` in ``MHC_FUSED_PREFILL_HIDDEN_SIZES_GFX950``, where it is
    the faster one with 32-row, 64-wide tiles.
    With FP32 weights on the same device, that ``mhc_post`` + ``mhc_pre`` runs with
    regular stores in ``mhc_post`` for ``m`` from 8 * 256 + 1 to
    ``MHC_POST_PRE_REGULAR_STORE_M_MAX_GFX950``; the results are the same bits.
    A ``res_preshuffle`` request uses that same fuse/unfuse boundary.

    ``w_preshuffle_bf16=True`` selects BF16 hi/lo compute and requires ``fn`` from
    ``mhc_shuffle_fn``. ``res_preshuffle=True`` requests automatic shuffled
    layout on gfx1250 only when runtime M selects the fused path; ``next_residual``
    uses the same layout. For BF16 with plain residuals, pass
    ``w_preshuffle_bf16=True, res_preshuffle=False``.

    Both flags are boolean, default to False, and are controlled independently.

    On unmasked 256-CU gfx950 devices, BF16 plain-layout prefill calls with
    hidden size 7168, four residual streams, RMSNorm, explicit
    w_preshuffle_bf16=True and fn from mhc_shuffle_fn fuse post with projection
    and finalize whole rows. This applies when M is between
    ``MHC_GFX950_PREFILL_M_MIN`` and ``MHC_GFX950_PREFILL_M_MAX``. Other row
    counts, default FP32 projection and explicit force_fused requests keep the
    other paths. Unsupported tensor layouts and dtypes keep the existing
    implementation.

    A shuffled residual (gfx1250, 0 < m < the fused bound) of a hidden size in
    ``MHC_GLUON_POST_PRE_HIDDEN_SIZES`` runs the gfx1250 Gluon kernels
    (``aiter.ops.triton.fusions.mhc.mhc_post_pre``) and uses ``MHC_RES_KS_GLUON``
    blocks (``mhc_res_ks``), which ``mhc_res_repeat`` / ``mhc_res_shuffle`` /
    ``mhc_res_unshuffle``, ``mhc_pre`` and ``mhc_post`` follow by default. Plain
    residuals and other hidden sizes keep the HIP kernels. The fuse/unfuse
    boundary is unchanged.

    On gfx950 with 256 CUs, a call with fused RMSNorm (``norm_weight``), four BF16
    residual streams and 20 Sinkhorn iterations takes the Gram-statistics route at
    the decode row counts of ``MHC_GRAM_CONFIG_GFX950_256`` (at most
    ``MHC_GRAM_M_MAX_GFX950`` rows), with FP32 ``fn`` and with packed weights. Its
    producer computes the new residual, the projection of the rounded residual
    with BF16 hi/lo weights (FP32 ``fn`` is split in the kernel) and the Gram
    matrix ``G`` of the four streams. Its finisher folds the streams as
    ``mhc_pre_big_fuse_rmsnorm`` does, normalises the fold by ``p.T @ G @ p`` of
    the pre mix ``p`` and rounds to BF16 once. Where that quadratic is at most
    1e-3 of its diagonal part (cancelling streams) or not finite, the norm is
    summed from the fold itself. ``force_fused``, inputs that are not contiguous,
    16-byte aligned tensors of the documented shapes and types, and devices with
    another CU count or a CU mask keep the existing path.

    ``backend``: None (default) picks as above; ``"hip"`` / ``"gluon"`` force the
    implementation of the fused path (tests, benchmarks). A shuffled residual must
    then be in that backend's blocks (``mhc_res_ks(..., backend=backend)``).
    ``"gluon"`` needs gfx1250 and inputs the Gluon kernels take, or raises.

    Without either pin (``force_fused=False``, ``backend=None``) the call enters
    the routed op ``mhc_fused_post_pre``, and enabled plugins are asked first.
    A pin picks AITER's own implementation, so a pinned call is not routed.
    """
    if not force_fused and backend is None:
        return _mhc_fused_post_pre_routed(
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
            w_preshuffle_bf16,
            res_preshuffle,
        )
    return _mhc_fused_post_pre_native(
        layer_input,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
        force_fused,
        w_preshuffle_bf16,
        res_preshuffle,
        backend,
    )


def _mhc_fused_post_pre_routed_fake(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    w_preshuffle_bf16: bool = False,
    res_preshuffle: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shapes only: the four results are new tensors, and neither pin moves a
    shape, so this is :func:`mhc_fused_post_pre_fake` under the routed
    signature."""
    return mhc_fused_post_pre_fake(
        layer_input, residual_in, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base
    )


# Routed below the two pins, as `mla_sparse_prefill_v41` is below `backend`:
# `backend` and `force_fused` choose among AITER's own implementations, a
# choice a provider with one kernel cannot honour. The public signature, which
# vLLM probes with inspect.signature, does not change.
#
# Registered with a fake, as `per_group_quant` is, because the guard sits on
# the public function, not on this one. `mutates_args=[]` is true here: all
# four results are allocated, and nothing is written through an argument.
@_route(
    op="mhc_fused_post_pre",
    version=1,
    fake=_mhc_fused_post_pre_routed_fake,
    mutates_args=[],
)
def _mhc_fused_post_pre_routed(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    w_preshuffle_bf16: bool = False,
    res_preshuffle: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """mhc_post of the previous layer fused with mhc_pre of the next.

    Shapes and meanings are those of :func:`mhc_fused_post_pre`, minus its
    ``force_fused`` and ``backend`` pins. Returns ``(post_mix, comb_mix,
    layer_input_out, next_residual)`` -- four newly allocated tensors, the
    next pre's ``(m, hc, 1)`` and ``(m, hc, hc)`` mixes, its ``(m, hidden)``
    layer input and the ``(m, hc, hidden)`` residual stream the next post
    reads. Nothing is written through the arguments.

    ``post_layer_mix`` is ``(m, hc, 1)`` or ``(m, hc)``. ``w_preshuffle_bf16``
    says ``fn`` comes from ``mhc_shuffle_fn``; ``res_preshuffle`` says
    ``residual_in`` is in the shuffled layout when ``mhc_res_shuffle_enabled``
    holds for ``m``, and ``next_residual`` is then returned in it too. A
    provider must read both as given rather than assume row-major. With a
    plain residual and ``m`` at or above the fused bound, this runs
    ``mhc_post`` then ``mhc_pre``, both routed in turn.
    """
    return _mhc_fused_post_pre_native(
        layer_input,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
        False,
        w_preshuffle_bf16,
        res_preshuffle,
        None,
    )


def _mhc_fused_post_pre_native(
    layer_input: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    force_fused: bool,
    w_preshuffle_bf16: bool,
    res_preshuffle: bool,
    backend: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """AITER's implementations of :func:`mhc_fused_post_pre`, pins honoured."""
    m = layer_input.size(0)
    hc_mult = residual_in.size(1)
    hidden_size = residual_in.size(2)
    arch = get_gfx_runtime()
    _check_mhc_post_pre_backend(backend)
    _check_mhc_res_preshuffle_arch(res_preshuffle, arch)
    res_preshuffle = res_preshuffle and mhc_res_shuffle_enabled(m, arch)
    fused_m_upper_bound = MHC_FUSED_POST_PRE_M_UPPER_BOUND.get(arch, 1024)

    gram = None
    if (
        arch == "gfx950"
        and backend in (None, "hip")
        and not force_fused
        and sinkhorn_repeat == 20
    ):
        gram = _mhc_gram_gfx950(
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            norm_weight,
            w_preshuffle_bf16,
        )
    if gram is not None:
        split_k, parts = gram
        device = layer_input.device
        # Per split and row: the projection (24 sums in 32 floats) and the ten
        # Gram entries of the streams (in 16 floats).
        partials = torch.empty((split_k, m, 48), dtype=dtypes.fp32, device=device)
        next_residual = torch.empty_like(residual_in)
        post_mix = torch.empty((m, 4, 1), dtype=dtypes.fp32, device=device)
        comb_mix = torch.empty((m, 4, 4), dtype=dtypes.fp32, device=device)
        layer_input_out = torch.empty_like(layer_input)
        mhc_post_pre_gram_gfx950(
            post_mix,
            comb_mix,
            layer_input_out,
            next_residual,
            partials,
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            norm_weight,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            norm_eps,
            hc_post_mult_value,
            parts,
        )
        return post_mix, comb_mix, layer_input_out, next_residual

    # The row test comes first: decode and FP32 calls leave after one or two
    # comparisons.
    if (
        w_preshuffle_bf16
        and MHC_GFX950_PREFILL_M_MIN <= m <= MHC_GFX950_PREFILL_M_MAX
        and arch == "gfx950"
        and backend in (None, "hip")
        and not force_fused
        and not res_preshuffle
        and sinkhorn_repeat > 0
    ):
        tensors = (layer_input, residual_in, post_layer_mix, comb_res_mix, fn)
        tensors += (hc_scale, hc_base)
        if _mhc_post_pre_gfx950_supported(*tensors, norm_weight):
            scalars = (rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value)
            return _mhc_post_pre_gfx950(
                *tensors, *scalars, sinkhorn_repeat, norm_weight, norm_eps
            )

    # At the shared bound the input is already in ordinary layout.
    if (
        not force_fused
        and not res_preshuffle
        and m >= fused_m_upper_bound
        and not _mhc_fused_prefill_gfx950(
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            fn,
            sinkhorn_repeat,
            w_preshuffle_bf16,
            backend,
            arch,
        )
    ):
        next_residual = torch.empty_like(residual_in)
        # -1 leaves the store policy to mhc_post, 0 keeps regular stores.
        store_nt = (
            0
            if _mhc_post_pre_regular_stores_gfx950(m, w_preshuffle_bf16, arch, backend)
            else -1
        )
        mhc_post(
            next_residual,
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            store_nt,
        )
        post_mix, comb_mix, layer_input_out = mhc_pre(
            next_residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
            w_preshuffle_bf16=int(w_preshuffle_bf16),
        )
        return post_mix, comb_mix, layer_input_out, next_residual

    if (
        force_fused
        and not res_preshuffle
        and arch == "gfx950"
        and m > fused_m_upper_bound
    ):
        return mhc_fused_post_pre_large_m(
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
            w_preshuffle_bf16=w_preshuffle_bf16,
            res_preshuffle=False,
        )

    if backend == "gluon" or (
        backend is None and res_preshuffle and _mhc_res_gluon(m, hidden_size, arch)
    ):
        return _mhc_fused_post_pre_gluon(
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
            w_preshuffle_bf16,
            res_preshuffle,
        )

    assert layer_input.shape == (
        m,
        hidden_size,
    ), f"layer_input shape mismatch: expected ({m}, {hidden_size}), got {tuple(layer_input.shape)}"
    assert residual_in.shape == (m, hc_mult, hidden_size), (
        f"residual_in shape mismatch: expected ({m}, {hc_mult}, {hidden_size}), "
        f"got {tuple(residual_in.shape)}"
    )
    hc_hidden_size = hc_mult * hidden_size
    hc_mult3 = fn.size(0)
    assert hc_mult3 == hc_mult * 2 + hc_mult * hc_mult or (
        hc_mult3 == hc_mult and sinkhorn_repeat == 0
    )
    assert fn.size(1) == hc_hidden_size

    if post_layer_mix.ndim == 3:
        post_layer_mix = post_layer_mix.squeeze(-1)
    assert post_layer_mix.shape == (
        m,
        hc_mult,
    ), f"post_layer_mix shape mismatch: expected ({m}, {hc_mult}), got {tuple(post_layer_mix.shape)}"
    assert comb_res_mix.shape == (m, hc_mult, hc_mult), (
        f"comb_res_mix shape mismatch: expected ({m}, {hc_mult}, {hc_mult}), "
        f"got {tuple(comb_res_mix.shape)}"
    )

    selected_splitk, selected_tile_m, selected_tile_n, selected_tile_k = (
        get_mhc_fused_post_pre_config(
            m,
            hidden_size,
            w_preshuffle_bf16=w_preshuffle_bf16,
            res_preshuffle=res_preshuffle,
        )
    )
    n_splits = selected_splitk
    device = layer_input.device

    gemm_out_pad = torch.empty(
        n_splits, m, (hc_mult3 + 31) // 32 * 32, dtype=dtypes.fp32, device=device
    )
    gemm_out = gemm_out_pad[:, :, :hc_mult3]
    gemm_out_sqrsum = torch.empty(n_splits, m, dtype=dtypes.fp32, device=device)
    next_residual = torch.empty_like(residual_in)

    mhc_fused_post_pre_gemm_sqrsum(
        gemm_out,
        gemm_out_sqrsum,
        next_residual,
        layer_input,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        fn,
        selected_tile_m,
        selected_tile_n,
        selected_tile_k,
        w_preshuffle_bf16=int(w_preshuffle_bf16),
        res_preshuffle=int(res_preshuffle),
    )

    post_mix = torch.empty(m, hc_mult, 1, dtype=dtypes.fp32, device=device)
    comb_mix = torch.empty(m, hc_mult, hc_mult, dtype=dtypes.fp32, device=device)
    layer_input_out = torch.empty(m, hidden_size, dtype=dtypes.bf16, device=device)
    if norm_weight is not None:
        mhc_pre_big_fuse_rmsnorm(
            post_mix,
            comb_mix,
            layer_input_out,
            gemm_out,
            gemm_out_sqrsum,
            hc_scale,
            hc_base,
            next_residual,
            norm_weight,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            norm_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            res_preshuffle=int(res_preshuffle),
        )
    else:
        mhc_pre_big_fuse(
            post_mix,
            comb_mix,
            layer_input_out,
            gemm_out,
            gemm_out_sqrsum,
            hc_scale,
            hc_base,
            next_residual,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            res_preshuffle=int(res_preshuffle),
        )

    return post_mix, comb_mix, layer_input_out, next_residual


# ---- delayed mHC seam, with gfx942 ASM kernels (hsa/gfx942/mhc_seam/) ----
#
# The delayed seam of the DeepSeek-V4 family: the post-mix of the previous sub-layer,
# the stream collapse with the carried pre gate and the gates of the next pre
# projection, as ``mhc_fused_post_pre_delayed_rmsnorm`` (Triton) computes them, without
# its RMSNorm. The ASM kernels exist for gfx942, hc_mult = 4 and hidden_size = 5120
# (DeepSeek-V4.1-Flash) only; the op has no other path and raises outside that
# configuration (probe: mhc_fused_post_pre_delayed_asm_supported). Other configurations
# use ``mhc_fused_post_pre_delayed_rmsnorm`` (Triton, folds the RMSNorm) or ``mhc_post``
# + ``mhc_pre``.

MHC_SEAM_HC_MULT = 4
MHC_SEAM_HIDDEN_SIZE = 5120
# Below this many tokens the few-token kernel runs (one short wave per 128-column slice
# and token: post, collapse and the pre GEMM partials); from it the persistent fused
# kernel (512-column chunks, ~11 us fixed cost). Every wave of the few-token kernel reads
# its fn slice, so its time grows with T; on MI300X / MI325X (304 CUs) the two cross at
# about 60 tokens. Both are followed by the ASM gates. The fused kernel's fixed time does
# not depend on the CU count while the few-token kernel's time per CU does, so with fewer
# CUs the switch moves down with them: on 80-CU MI308X the two cross between 16 and 17
# tokens (see _mhc_seam_small_max_t). The fused grid (CUs / 10 token ranges, one
# workgroup per CU) is fastest on both: more token ranges each reload their fn chunk.
MHC_SEAM_SMALL_MAX_T = 60
MHC_SEAM_SMALL_SLICE = 128
MHC_SEAM_FUSED_CHUNK = 512
# From this many tokens the new residual no longer fits in the 256 MB MALL, and
# nontemporal stores are about 1 % faster. With fewer than 304 CUs (MI308X) they are
# never slower and up to 3 % faster from 40 to 512 tokens, so they are always used.
MHC_SEAM_STORE_NT_MIN_T = 8192
# Tokens per launch: keeps every tensor under 4 GiB (the kernels use 32-bit offsets).
MHC_SEAM_MAX_T_PER_LAUNCH = 65536


def _mhc_seam_small_max_t(num_cu: int) -> int:
    """Tokens per launch below which the few-token kernel runs: MHC_SEAM_SMALL_MAX_T on
    304-CU parts, about one token per 5 CUs with fewer (17 on 80-CU MI308X)."""
    return MHC_SEAM_SMALL_MAX_T if num_cu >= 304 else num_cu // 5 + 1


@compile_ops("module_mhc_seam_asm", fc_name="mhc_seam_fused_asm", ffi_type="ctypes")
def mhc_seam_fused_asm(
    residual_out: Tensor,
    layer_input: Tensor,
    part: Tensor,
    residual: Tensor,
    sublayer_out: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    pre_mix: Tensor,
    fn: Tensor,
    workers: int = 0,
    store_nt: bool = False,
) -> None: ...


@compile_ops("module_mhc_seam_asm", fc_name="mhc_seam_small_asm", ffi_type="ctypes")
def mhc_seam_small_asm(
    residual_out: Tensor,
    layer_input: Tensor,
    part: Tensor,
    residual: Tensor,
    sublayer_out: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    pre_mix: Tensor,
    fn: Tensor,
) -> None: ...


@compile_ops("module_mhc_seam_asm", fc_name="mhc_seam_gates_asm", ffi_type="ctypes")
def mhc_seam_gates_asm(
    post_mix: Tensor,
    comb_mix: Tensor,
    pre_mix: Tensor,
    part: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    hc_hidden_size: int,
) -> None: ...


def mhc_fused_post_pre_delayed_asm_supported(
    hidden_size: int, hc_mult: int, arch: Optional[str] = None  # noqa: UP045
) -> bool:
    """True where :func:`mhc_fused_post_pre_delayed` runs: gfx942, hc_mult 4,
    hidden_size 5120. Elsewhere the op raises NotImplementedError; callers check
    this first and keep their own path otherwise."""
    if arch is None:
        arch = get_gfx_runtime()
    return (
        arch == "gfx942"
        and hc_mult == MHC_SEAM_HC_MULT
        and hidden_size == MHC_SEAM_HIDDEN_SIZE
    )


_MHC_IDENTITY_PRE: dict = {}


def _mhc_identity_pre(n: int, hc_mult: int, device) -> torch.Tensor:
    """(n, hc_mult) fp32 rows [1, 0, ..., 0]: the identity pre gate of one launch
    (n <= MHC_SEAM_MAX_T_PER_LAUNCH). Built once per device with
    MHC_SEAM_MAX_T_PER_LAUNCH rows and never replaced, so the identity costs no kernels
    and a CUDA graph that captured a slice of it keeps reading live memory. The first
    fill is synchronised once, so calls on other streams never read it half written.
    Built per call while a CUDA graph is being captured before the buffer exists (the
    cached buffer must not be initialised inside a graph)."""
    key = (str(device), hc_mult)
    buf = _MHC_IDENTITY_PRE.get(key)
    if buf is None:
        capturing = torch.cuda.is_current_stream_capturing()
        rows = n if capturing else MHC_SEAM_MAX_T_PER_LAUNCH
        buf = torch.zeros(rows, hc_mult, dtype=dtypes.fp32, device=device)
        buf[:, 0] = 1.0
        if capturing:
            return buf
        torch.cuda.current_stream(device).synchronize()
        _MHC_IDENTITY_PRE[key] = buf
    return buf[:n]


def _mhc_seam_check(name: str, t: torch.Tensor, device, dtype, *shapes) -> None:
    if t.device != device:
        raise ValueError(
            f"mhc_fused_post_pre_delayed: {name} is on {t.device}, expected {device}"
        )
    if t.dtype != dtype:
        raise TypeError(
            f"mhc_fused_post_pre_delayed: {name} has dtype {t.dtype}, expected {dtype}"
        )
    if tuple(t.shape) not in shapes:
        raise ValueError(
            f"mhc_fused_post_pre_delayed: {name} has shape {tuple(t.shape)}, expected "
            + " or ".join(str(s) for s in shapes)
        )


def mhc_fused_post_pre_delayed_fake(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: Optional[torch.Tensor],  # noqa: UP045
    sublayer_out: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, hc_mult, hidden_size = residual.shape
    device = residual.device
    return (
        # the op makes residual contiguous, so residual_out is contiguous too
        torch.empty(residual.shape, dtype=residual.dtype, device=device),
        torch.empty(m, hc_mult, 1, dtype=dtypes.fp32, device=device),
        torch.empty(m, hc_mult, hc_mult, dtype=dtypes.fp32, device=device),
        torch.empty(m, hidden_size, dtype=dtypes.bf16, device=device),
        torch.empty(m, hc_mult, dtype=dtypes.fp32, device=device),
    )


@torch_compile_guard(mutates_args=[], gen_fake=mhc_fused_post_pre_delayed_fake)
def mhc_fused_post_pre_delayed(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: Optional[torch.Tensor],  # noqa: UP045
    sublayer_out: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Delayed mHC seam: post-mix, collapse with the carried pre gate, next gates.

    Same arguments and results as ``mhc_fused_post_pre_delayed_rmsnorm`` without the
    RMSNorm, with the post block always applied:

        residual_out[t, j] = sum_i comb_res_mix[t, i, j] residual[t, i]
                             + post_layer_mix[t, j] sublayer_out[t]
        layer_input[t]     = sum_j pre_mix[t, j] residual_out[t, j]
        post_mix, comb_mix, next_pre_mix = the gates of residual_out (as ``mhc_pre``)

    residual_out is ``mhc_post``'s fp32 value (same order) truncated to bf16, where
    ``mhc_post`` itself rounds to nearest even; layer_input is the fp32 sum over
    streams 0..3 rounded to nearest even.

    Runs the ASM kernels of hsa/gfx942/mhc_seam in two launches: one kernel for the
    post, the collapse and the split-K partials of the pre GEMM (below
    _mhc_seam_small_max_t tokens one short wave per 128-column slice and token, from it a
    persistent kernel over 512-column chunks), then the gates from the partials.

    Supported only on gfx942 with 4 residual streams and hidden_size 5120
    (DeepSeek-V4.1-Flash); anything else raises NotImplementedError. Check with
    ``mhc_fused_post_pre_delayed_asm_supported(hidden_size, hc_mult)`` first. Other
    configurations: ``mhc_fused_post_pre_delayed_rmsnorm`` (Triton, folds the RMSNorm)
    or ``mhc_post`` + ``mhc_pre``. Tensors with another shape or device raise
    ValueError, another dtype TypeError; inputs need not be contiguous. The kernel
    switch and grid were timed on 304-CU parts (MI300X, MI325X) and 80-CU MI308X.

    Args:
        residual: (T, 4, H) bf16 residual streams entering the seam.
        fn: (24, 4 * H) fp32 gate projection; hc_scale (3,), hc_base (24,) fp32.
        rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat:
            the model's hc constants.
        pre_mix: (T, 4) fp32 pre gate carried from the previous seam; None means the
            identity gate (the collapse is stream 0).
        sublayer_out: (T, H) bf16 output of the previous sub-layer.
        post_layer_mix / comb_res_mix: (T, 4[, 1]) / (T, 4, 4) fp32 gates of the
            previous seam.

    Returns:
        (residual_out (T, 4, H) bf16, post_mix (T, 4, 1), comb_mix (T, 4, 4),
         layer_input (T, H) bf16, next_pre_mix (T, 4)); the gates are fp32.
    """
    if residual.dim() != 3 or not residual.is_cuda:
        raise ValueError(
            "mhc_fused_post_pre_delayed: residual must be a (T, 4, H) GPU tensor, got "
            f"shape {tuple(residual.shape)} on {residual.device}"
        )
    if residual.dtype != dtypes.bf16:
        raise TypeError(
            f"mhc_fused_post_pre_delayed: residual must be bf16, got {residual.dtype}"
        )
    m, hc_mult, hidden_size = residual.shape
    arch = get_gfx_runtime()
    if not mhc_fused_post_pre_delayed_asm_supported(hidden_size, hc_mult, arch):
        raise NotImplementedError(
            "mhc_fused_post_pre_delayed runs on gfx942 with 4 residual streams and "
            f"hidden size {MHC_SEAM_HIDDEN_SIZE}; got {arch}, {hc_mult} streams, hidden "
            f"size {hidden_size}. Check with mhc_fused_post_pre_delayed_asm_supported() "
            "first. Other configurations: mhc_fused_post_pre_delayed_rmsnorm (Triton, "
            "folds the RMSNorm) or mhc_post + mhc_pre."
        )
    hc_mult3 = 2 * hc_mult + hc_mult * hc_mult
    hc_hidden_size = hc_mult * hidden_size
    device = residual.device
    fp32, bf16 = dtypes.fp32, dtypes.bf16
    _mhc_seam_check("fn", fn, device, fp32, (hc_mult3, hc_hidden_size))
    _mhc_seam_check("hc_scale", hc_scale, device, fp32, (3,))
    _mhc_seam_check("hc_base", hc_base, device, fp32, (hc_mult3,))
    _mhc_seam_check("sublayer_out", sublayer_out, device, bf16, (m, hidden_size))
    gate_shapes = ((m, hc_mult), (m, hc_mult, 1))
    _mhc_seam_check("post_layer_mix", post_layer_mix, device, fp32, *gate_shapes)
    _mhc_seam_check("comb_res_mix", comb_res_mix, device, fp32, (m, hc_mult, hc_mult))
    if pre_mix is not None:
        _mhc_seam_check("pre_mix", pre_mix, device, fp32, *gate_shapes)
    if sinkhorn_repeat < 1:
        raise ValueError(
            "mhc_fused_post_pre_delayed: sinkhorn_repeat must be >= 1, got "
            f"{sinkhorn_repeat}"
        )
    residual = residual.contiguous()
    sublayer_out = sublayer_out.contiguous()
    fn = fn.contiguous()
    hc_scale = hc_scale.contiguous()
    hc_base = hc_base.contiguous()
    post_2d = post_layer_mix.reshape(m, hc_mult).contiguous()
    comb_3d = comb_res_mix.contiguous()
    pre_2d = None if pre_mix is None else pre_mix.reshape(m, hc_mult).contiguous()

    residual_out = torch.empty_like(residual)
    layer_input = torch.empty(m, hidden_size, dtype=dtypes.bf16, device=device)
    post_mix = torch.empty(m, hc_mult, 1, dtype=dtypes.fp32, device=device)
    comb_mix = torch.empty(m, hc_mult, hc_mult, dtype=dtypes.fp32, device=device)
    next_pre_mix = torch.empty(m, hc_mult, dtype=dtypes.fp32, device=device)
    _mhc_seam_asm_launch(
        residual_out,
        layer_input,
        post_mix,
        comb_mix,
        next_pre_mix,
        residual,
        sublayer_out,
        post_2d,
        comb_3d,
        pre_2d,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    return residual_out, post_mix, comb_mix, layer_input, next_pre_mix


def _mhc_seam_asm_launch(
    residual_out: Tensor,
    layer_input: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
    next_pre_mix: Tensor,
    residual: Tensor,
    sublayer_out: Tensor,
    post_2d: Tensor,
    comb_3d: Tensor,
    pre_2d: Optional[Tensor],  # noqa: UP045
    fn: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> None:
    """Launch the gfx942 ASM seam kernels into preallocated outputs.

    Callers check support (mhc_fused_post_pre_delayed_asm_supported) and that all
    tensors are contiguous on one device: post_2d (T, 4), comb_3d (T, 4, 4), pre_2d
    (T, 4) or None for the identity gate, outputs as mhc_fused_post_pre_delayed.
    """
    m, hc_mult, hidden_size = residual.shape
    device = residual.device
    num_cu = get_cu_num()
    small_max = _mhc_seam_small_max_t(num_cu)
    gate_args = (
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        hc_mult * hidden_size,
    )
    for t0 in range(0, m, MHC_SEAM_MAX_T_PER_LAUNCH):
        t1 = min(m, t0 + MHC_SEAM_MAX_T_PER_LAUNCH)
        n = t1 - t0
        seam_in = (
            residual[t0:t1],
            sublayer_out[t0:t1],
            post_2d[t0:t1],
            comb_3d[t0:t1],
            _mhc_identity_pre(n, hc_mult, device) if pre_2d is None else pre_2d[t0:t1],
        )
        gates_out = (post_mix[t0:t1], comb_mix[t0:t1], next_pre_mix[t0:t1])
        # part[s, t, 0:24]: the mixes of column slice s, part[s, t, 24]: its sum of
        # squares; slices of 128 columns (few-token kernel) or 512 (fused kernel)
        small = n < small_max
        sl = MHC_SEAM_SMALL_SLICE if small else MHC_SEAM_FUSED_CHUNK
        part = torch.empty(hidden_size // sl, n, 32, dtype=dtypes.fp32, device=device)
        seam_out = (residual_out[t0:t1], layer_input[t0:t1], part)
        if small:
            mhc_seam_small_asm(*seam_out, *seam_in, fn)
        else:
            store_nt = n >= MHC_SEAM_STORE_NT_MIN_T or num_cu < 304
            mhc_seam_fused_asm(*seam_out, *seam_in, fn, 0, store_nt)
        mhc_seam_gates_asm(*gates_out, part, *gate_args)
