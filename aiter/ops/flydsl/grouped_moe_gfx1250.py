# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 grouped MoE GEMM (a8w4 / a4w4) via FlyDSL.

Supports optional DeepGEMM-style contiguous-M scheduler
(AITER_GROUPED_DEEPGEMM_CONTIGUOUS=1 or CSV grouped_contiguous_m=1).
"""

import csv
import functools
import os
import threading

import torch

from aiter import ActivationType, QuantType, dtypes, logger
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from aiter.ops.flydsl.kernels.tensor_shim import fast_jit_result, ptr_arg

# Opt-in switch for the gfx1250 FlyDSL grouped-GEMM path.
_TRUTHY_ENV = ("1", "true", "True", "yes", "YES")
_GROUPED_CONFIG_CACHE = {}
_WARNED_NAIVE_EPILOGUE = False
# Cache the contiguous uint8 view of static MoE weights so a non-contiguous
# weight is materialized at most once (not re-copied on every fused_moe call).
_GROUPED_WEIGHT_CACHE = {}

# Opt-in kernel-bench hook: a caller sets a list here to collect
# (name, callable) per-kernel launches; None in production.
kernel_bench_callable = None

# fused_moe_ rebuilds Stage2ScatterContext without MegaMoE's dispatch fields
# (custom-op schema). MegaMoE stashes the live context here for the grouped helper.
_MEGA_DISPATCH_TLS = threading.local()


def set_flydsl_dispatch_context(ctx: Stage2ScatterContext | None):
    _MEGA_DISPATCH_TLS.ctx = ctx


def _flydsl_dispatch_context():
    return getattr(_MEGA_DISPATCH_TLS, "ctx", None)


def _grouped_weight_uint8(w: torch.Tensor) -> torch.Tensor:
    """Contiguous uint8 view of a static MoE weight, cached by data_ptr."""
    key = (w.data_ptr(), tuple(w.shape), tuple(w.stride()), str(w.dtype))
    cached = _GROUPED_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    out = (w if w.dtype == torch.uint8 else w.view(torch.uint8)).contiguous()
    if len(_GROUPED_WEIGHT_CACHE) > 64:
        _GROUPED_WEIGHT_CACHE.clear()
    _GROUPED_WEIGHT_CACHE[key] = out
    return out


def _as_bool(value, default: bool) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip() in _TRUTHY_ENV


def _as_int(value, default: int | None) -> int | None:
    # The tuner rewrites its frame through pandas' ``astype(str)``, so a blank
    # cell can come back as the literal "nan"; read those as unset like _cell.
    # The model_configs/ merge goes through pandas, which stores an int column
    # with blank cells as float; accept such integral floats, reject the rest.
    text = "" if value is None else str(value).strip()
    if text == "" or text.lower() in ("nan", "none"):
        return default
    number = float(text)
    if not number.is_integer():
        raise ValueError(f"expected an integer config value, got {text!r}")
    return int(number)


def _dtype_name(dtype) -> str:
    if dtype is torch.bfloat16 or dtype == dtypes.bf16:
        return "torch.bfloat16"
    if dtype is torch.float16 or dtype == dtypes.fp16:
        return "torch.float16"
    return str(dtype)


def _enum_name(value) -> str:
    if hasattr(value, "name"):
        return f"{type(value).__name__}.{value.name}"
    return str(value)


def _load_grouped_config_rows():
    cfg_path = os.environ.get("AITER_CONFIG_GROUPED_FMOE")
    if not cfg_path:
        try:
            from aiter.jit.core import AITER_CONFIGS

            cfg_path = AITER_CONFIGS.AITER_CONFIG_GROUPED_FMOE_FILE
        except Exception:  # noqa: BLE001
            cfg_path = ""
    cached = _GROUPED_CONFIG_CACHE.get(cfg_path)
    if cached is not None:
        return cached
    rows = []
    for path in str(cfg_path).split(os.pathsep):
        if not path or not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    _GROUPED_CONFIG_CACHE[cfg_path] = rows
    return rows


def _next_pow2(n):
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


_PADDED_M_TIERS = [32768, 131072]


def _get_padded_m(m):
    if m < _PADDED_M_TIERS[0]:
        return _next_pow2(m)
    for tier in reversed(_PADDED_M_TIERS):
        if m >= tier:
            return tier
    return _PADDED_M_TIERS[0]


@functools.lru_cache(maxsize=1024)
def _find_grouped_config(
    *,
    token_num: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    activation,
    dtype,
    q_dtype_a,
    q_dtype_w,
    quant_type,
    ep_fused: bool = False,
):
    from aiter.jit.utils.chip_info import get_cu_num

    keys = {
        "gfx": str(get_gfx()),
        "cu_num": str(get_cu_num()),
        "token": str(int(token_num)),
        "model_dim": str(int(model_dim)),
        "inter_dim": str(int(inter_dim)),
        "expert": str(int(experts)),
        "topk": str(int(topk)),
        "act_type": _enum_name(activation),
        "dtype": _dtype_name(dtype),
        "q_dtype_a": str(q_dtype_a),
        "q_dtype_w": str(q_dtype_w),
        "q_type": _enum_name(quant_type),
        # gemm2 also does the EP scatter, which shifts the stage2 tile optimum
        # away from the plain-GEMM one. Rows leaving this blank serve both paths.
        "ep_fused": "1" if ep_fused else "0",
    }
    rows = _load_grouped_config_rows()

    # Hardware is locked by (gfx, cu_num): gfx (architecture) is always a hard
    # constraint, while cu_num can be relaxed as a fallback. Columns missing from
    # the CSV (e.g. older configs without a 'gfx' column) are skipped, so this
    # stays backward compatible with pre-gfx tuned files.
    # The tuner rewrites its frame through ``astype(str)``, so a blank cell can
    # come back as the literal "nan"; read those as unset (wildcard) instead of
    # as a value that matches nothing. The merge of configs/ and model_configs/
    # also goes through pandas.
    def _cell(row, k):
        value = str(row.get(k) or "").strip()
        if value.lower() in ("nan", "none"):
            return ""
        try:
            number = float(value)
        except ValueError:
            return value
        return str(int(number)) if number.is_integer() else value

    def _matches(row, *, require_cu_num: bool):
        for k, v in keys.items():
            if k == "cu_num" and not require_cu_num:
                continue
            cell = _cell(row, k)
            if cell and cell != v:
                return False
        return True

    matches = [row for row in rows if _matches(row, require_cu_num=True)]
    if not matches:
        matches = [row for row in rows if _matches(row, require_cu_num=False)]
    # A row that names ep_fused explicitly was tuned for that path, so it wins
    # over an otherwise equal row that serves both. Measuring the fused path
    # needs a live multi-rank arena for GEMM2's scatter epilogue, so its tuning
    # must use the multi-GPU benchmark.
    ep_specific = [row for row in matches if _cell(row, "ep_fused")]
    if ep_specific:
        matches = ep_specific
    if not matches:
        if os.environ.get("AITER_GROUPED_DEBUG", "0") not in (
            "",
            "0",
            "false",
            "False",
        ):
            print(
                f"[grouped-gemm-debug] no grouped CSV config match for {keys}; "
                f"loaded_rows={len(rows)}",
                flush=True,
            )
        return None

    # Unmeasured rows sort last: a hand-written row's blank or 0 `us` reads as
    # infinitely fast and would beat every real measurement for the same shape.
    def _by_measured_us(row):
        try:
            us = float(_cell(row, "us") or 0.0)
        except ValueError:
            us = 0.0
        return (us <= 0.0, us)

    matches.sort(key=_by_measured_us)
    return matches[0]


def _use_grouped_gemm_enabled() -> bool:
    env_enabled = os.environ.get("AITER_USE_GROUPED_GEMM", "0") in _TRUTHY_ENV
    is_gfx1250 = get_gfx() == "gfx1250"
    return env_enabled or is_gfx1250


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError(f"alignment must be > 0, got {alignment}")
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


def _make_contiguous_psum_layout(
    *,
    masked_m: torch.Tensor,
    rows_to_tokens: torch.Tensor,
    topids_to_rows: torch.Tensor,
    experts: int,
    max_m: int,
    tile_m: int,
    token_num: int,
    topk: int,
):
    """Build DeepGEMM psum layout.

    ``contiguous_m`` is a static upper bound, which keeps this CUDAGraph-safe.
    """
    device = masked_m.device

    starts_t, psum_t, _ = contiguous_psum(masked_m, int(experts), int(tile_m))
    ub = int(token_num) * int(topk) + int(experts) * int(tile_m) - int(topk)
    contiguous_m = max(int(tile_m), _align_up(ub, int(tile_m)))

    old_flat = topids_to_rows.reshape(-1)
    expert = torch.div(old_flat, int(max_m), rounding_mode="floor")
    slot = old_flat - expert * int(max_m)
    new_flat = starts_t[expert.to(torch.long)] + slot
    remapped_topids = new_flat.to(torch.int32).view_as(topids_to_rows)

    # Inverse map (contiguous row -> source token) via one scatter.
    remapped_rows = torch.full(
        (int(contiguous_m),), -1, device=device, dtype=torch.int32
    )
    src_tokens = rows_to_tokens[old_flat.to(torch.long)]
    remapped_rows[new_flat.to(torch.long)] = src_tokens

    return remapped_topids, remapped_rows, psum_t, int(contiguous_m)


def _grouped_a8w4_preshuffle_e8m0_scale(
    scale: torch.Tensor,
    warp_tile: int,
    scale_k_per_tile: int = 4,
) -> torch.Tensor:
    # Preshuffle row/k-scale axes; experts stay as the leading batch dim.
    scale = scale.view(torch.uint8).contiguous()
    E, _, k_scale = scale.shape
    wmma_rep = int(warp_tile) // 16
    k_groups = k_scale // scale_k_per_tile
    k_wmma_steps = scale_k_per_tile // 4
    g = scale.view(E, -1, wmma_rep, 16, k_groups, k_wmma_steps, 4)
    # Keep one WMMA's 16 scale dwords contiguous. A full-wave LDS read then
    # fills two adjacent M16 scale operands, selected by SCL_OPSEL_B.
    g = g.permute(0, 1, 4, 5, 2, 3, 6).contiguous()
    return g.reshape(E, -1, k_groups * k_wmma_steps * wmma_rep * 4)


def _grouped_a8w4_prepare_scale_batch(
    scale: torch.Tensor,
    *,
    experts: int,
    rows: int,
    k_dim: int,
    warp_tile: int,
    tile_k: int,
    device: torch.device,
) -> torch.Tensor:
    scale_u8 = scale.view(torch.uint8).contiguous()
    raw_shape = (experts, rows, k_dim // 32)
    wmma_rep = int(warp_tile) // 16
    preshuffled_shape = (experts, rows // wmma_rep, (k_dim // 32) * wmma_rep)
    if tuple(scale_u8.shape) == preshuffled_shape:
        return scale_u8
    if tuple(scale_u8.shape) == (experts * rows, k_dim // 32):
        scale_u8 = scale_u8.view(raw_shape)
    elif tuple(scale_u8.shape) != raw_shape:
        raise ValueError(
            f"scale shape must be raw {raw_shape}, "
            f"flat raw {(experts * rows, k_dim // 32)} "
            f"or preshuffled {preshuffled_shape}, got {tuple(scale_u8.shape)}"
        )
    scale_k_per_tile = int(tile_k) // 32
    return _grouped_a8w4_preshuffle_e8m0_scale(
        scale_u8, warp_tile=warp_tile, scale_k_per_tile=scale_k_per_tile
    ).to(device=device)


# The rebuild is an extra launch with a fixed cost, while coalescing the scale
# write only pays off in proportion to the token count, so small batches are
# better served by the inline interleaved write -- and wmma_rep=1, whose
# interleave stride is narrower, stays better served for longer. Empirical rather
# than derived; retune per arch and shape through the env override below.
_COMPACT_MIN_TOKENS = 1024
_COMPACT_MIN_TOKENS_NARROW_STRIDE = 2048


def _compact_scale_min_tokens(wmma_rep: int) -> int:
    """Smallest batch that takes the compact + rebuild path."""
    default = (
        _COMPACT_MIN_TOKENS_NARROW_STRIDE if wmma_rep == 1 else _COMPACT_MIN_TOKENS
    )
    raw = os.environ.get("AITER_FLYDSL_COMPACT_SCALE_MIN_TOKENS")
    if raw is None:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "AITER_FLYDSL_COMPACT_SCALE_MIN_TOKENS=%r is not an integer; using %d",
            raw,
            default,
        )
        return default


def _use_fused_quant_preshuffle(
    model_dim: int, wmma_rep: int, quant_mode: str, token_num: int, topk: int
) -> bool:
    """Can this call take the compact quant + scale-rebuild path?

    The caller sizes token-indexed buffers on the answer, so it needs it up front
    rather than letting the launch decide.
    """
    from aiter.ops.flydsl.kernels.moe_fused_route_quant_scatter import (
        fused_quant_preshuffle_supported,
    )
    from aiter.ops.flydsl.moe_kernels import token_multidest_eligible

    return (
        token_num >= _compact_scale_min_tokens(wmma_rep)
        and token_multidest_eligible(token_num, topk)
        and fused_quant_preshuffle_supported(model_dim, wmma_rep, quant_mode)
    )


@functools.cache
@fast_jit_result
def _get_compiled_g2l_lut(max_experts: int = 512, clear_counter: bool = True):
    """Compile and cache the single-block FlyDSL g2l-LUT builder."""
    from aiter.ops.flydsl.kernels.moe_g2l_lut import build_moe_g2l_lut_module

    return build_moe_g2l_lut_module(
        clear_counter=clear_counter, max_experts=max_experts
    )


# Single-workgroup scan ceiling (matches moe_g2l_lut.MAX_G2L_EXPERTS); larger
# masks fall back to the torch chain.
_G2L_MAX_N = 1024


_G2L_COUNTER_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_G2L_FUSED_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def route_counter_buffer(E: int, device) -> torch.Tensor:
    """Return the persistent ``(E,)`` per-expert route counter.

    Its stable address lets the preceding TDM dispatch clear it at the tail of
    the existing launch. The route kernel therefore starts from zero without a
    separate launch or a grid-wide barrier. Allocation is zeroed as well so the
    first invocation is safe before a dispatch variant owns the reset.
    """
    key = (int(E), str(device))
    buf = _G2L_COUNTER_CACHE.get(key)
    if buf is None:
        buf = torch.zeros(int(E), dtype=torch.int32, device=device)
        _G2L_COUNTER_CACHE[key] = buf
    return buf[: int(E)]


def route_fused_workspace(E: int, device):
    """Return persistent route+prefix workspace sharing dispatch reset."""
    key = (int(E), str(device))
    backing = _G2L_FUSED_CACHE.get(key)
    if backing is None:
        backing = torch.zeros(4 * int(E) + 5, dtype=torch.int32, device=device)
        _G2L_FUSED_CACHE[key] = backing
    else:
        backing.zero_()
    e = int(E)
    count = backing[:e]
    barrier = backing[e : e + 5]
    slots = backing[e + 5 : 2 * e + 5]
    starts = backing[2 * e + 5 : 3 * e + 5]
    psum = backing[3 * e + 5 : 4 * e + 5]
    return count, barrier, slots, starts, psum


def _build_g2l_lut(
    expert_mask: torch.Tensor,
    E: int,
    device,
    nvt: torch.Tensor | None = None,
    topk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Build the EP global->local expert LUT (and zero the route counter).

    Returns ``(g2l_lut, counter, nvr)`` where ``counter`` is the zero-inited
    ``(E,)`` per-bucket route counter produced by the fused kernel (or ``None``
    on the torch fallback, so callers allocate/zero it themselves) and ``nvr`` is
    the ``(1,)`` int32 ``num_valid_routes = nvt * topk`` scalar the same kernel
    computes on-device (or ``None`` when ``nvt``/``topk`` are not supplied or the
    torch fallback is taken, so callers compute it themselves). Folding the
    ``nvt * topk`` into this pre-route kernel removes the standalone torch
    elementwise ``* topk`` launch on the EP decode hot path.

    ``g2l_lut[global_id]`` gives the local bucket in [0, E) for enabled experts
    or the sentinel ``E`` for dropped (non-local) routes. Result is int32 on
    ``device``.

    Fast path: a single FlyDSL kernel (``moe_g2l_lut``) does ``ne + cumsum + sub
    + where`` in one pass -- one launch instead of ~6 elementwise/scan kernels,
    and on the same compiler/runtime as the rest of the gfx1250 grouped path
    (no Triton in the decode hot path). This depends only on ``expert_mask``
    (static per rank) but cannot be memoised here: ``fused_moe`` is dispatched
    through ``torch.ops.aiter.*``, so the op layer hands this function a fresh
    copy of ``expert_mask`` (new object *and* storage) on essentially every call,
    so neither object- nor data_ptr-keyed caching hits. Collapsing the chain into
    one kernel is the portable win; fully removing it would require precomputing
    the LUT at ``expert_mask`` creation and threading it through the op schema.
    """
    n = expert_mask.numel()
    # nvr is only folded in when both the dynamic-token scalar and topk are known.
    _want_nvr = nvt is not None and topk is not None
    if os.environ.get("AITER_G2L_TORCH", "0") not in _TRUTHY_ENV and n <= _G2L_MAX_N:
        try:
            mask = (
                expert_mask.to(device=device, dtype=torch.int32)
                .reshape(-1)
                .contiguous()
            )
            lut = torch.empty(n, dtype=torch.int32, device=device)
            # The kernel also zero-inits this per-bucket route counter (folds the
            # separate host torch.zeros(E) that moe_route_g2l increments).
            counter = route_counter_buffer(E, device)
            # (1,) int32 num_valid_routes = nvt * topk, computed on-device by the
            # same single-block kernel (folds the standalone torch ``* topk``). A
            # valid nvt pointer is always passed so the kernel store is uniform;
            # the result is only surfaced to the caller when nvr was requested.
            nvt_i32 = (
                nvt.reshape(-1)[:1].to(device=device, dtype=torch.int32).contiguous()
                if _want_nvr
                else torch.zeros(1, dtype=torch.int32, device=device)
            )
            nvr = torch.empty(1, dtype=torch.int32, device=device)
            _get_compiled_g2l_lut(
                max_experts=512 if n <= 512 else 1024,
                clear_counter=not (
                    _flydsl_dispatch_context() is not None
                    and os.environ.get("AITER_TDM_DIRECT_EP_MASK", "1")
                    in ("1", "true", "True")
                ),
            )(
                ptr_arg(mask),
                ptr_arg(lut),
                ptr_arg(counter),
                ptr_arg(nvt_i32),
                ptr_arg(nvr),
                int(n),
                int(E),
                int(topk) if _want_nvr else 0,
                stream=torch.cuda.current_stream(),
            )
            return lut, counter, (nvr if _want_nvr else None)
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            logger.debug(
                "[grouped_a8w4] flydsl g2l build unavailable (%s); "
                "falling back to torch",
                exc,
            )
    mask_bool = expert_mask.to(device=device).reshape(-1) != 0
    lut = torch.cumsum(mask_bool.to(torch.int32), 0) - 1
    lut = (
        torch.where(mask_bool, lut, torch.full_like(lut, E))
        .to(torch.int32)
        .contiguous()
    )
    return lut, None, None


def _gather_a_ok(tile_m, m_warp, n_warp, scale_prologue=None) -> bool:
    from aiter.ops.flydsl.grouped_gemm_mxfp4 import gather_a_supported

    return gather_a_supported(tile_m, m_warp, n_warp, scale_prologue)


_WARNED_GATHER_TILE_M = False


def _gather_tile_is_align(tile_m, align_m) -> bool:
    """Whether MoE1 can gather A at this tile height: only when it is the
    experts' row alignment (max(tile_m, tile_m2)).

    psum holds each expert's unpadded end, so a gemm1 tile shorter than the
    alignment can start inside an expert's tile padding; the bisect then maps
    it to the next expert and counts the padding rows as valid. Their
    row_to_token entries are never written in gather mode (the route/quant
    writes route rows only), so the gather would read token rows at arbitrary
    16-bit indices, up to 64 MB past the token-major payload: a GPU page fault
    (2026-11-19: gemm1 64x256 under a 128-row alignment at 2048 rows; MES hung).
    At tile_m == alignment every tile starts on a route row."""
    global _WARNED_GATHER_TILE_M
    if int(tile_m) == int(align_m):
        return True
    if not _WARNED_GATHER_TILE_M:
        _WARNED_GATHER_TILE_M = True
        logger.warning(
            "MoE A gather off: gemm1 tile_m %d is not the experts' row alignment %d "
            "(max of the stage tiles); the gather needs them equal",
            int(tile_m),
            int(align_m),
        )
    return False


def _tdm_align_up(x: int, a: int) -> int:
    return ((int(x) + a - 1) // a) * a


def get_wmma_m_rep(
    tile_m: int, tile_n: int, m_warp: int, n_warp: int, label: str
) -> int:
    """Validate a wave grid against its tile and return the WMMA M-repeat.

    The kernel splits a workgroup into ``m_warp x n_warp`` waves, so each wave
    owns a ``(tile_m // m_warp) x (tile_n // n_warp)`` block that must be
    WMMA-aligned. The M-repeat also fixes the preshuffled A-scale layout the
    quant kernels have to produce, so it must be derived from the wave tile --
    not from ``tile_m`` -- whenever ``m_warp > 1``.
    """
    # WMMA tile and wave geometry of the gfx1250 TDM GEMM (see
    # kernels/mxfp4_preshuffle_gfx1250_tdm.py).
    wmma_m, wmma_n = 16, 16
    wave_size, max_block = 32, 1024

    m_warp, n_warp = int(m_warp), int(n_warp)
    if m_warp < 1 or n_warp < 1:
        raise ValueError(
            f"[grouped-moe {label}] m_warp/n_warp must be >= 1, got "
            f"{m_warp}x{n_warp}"
        )
    if tile_m % (m_warp * wmma_m) or tile_n % (n_warp * wmma_n):
        raise ValueError(
            f"[grouped-moe {label}] tile {tile_m}x{tile_n} does not split into "
            f"{m_warp}x{n_warp} waves of {wmma_m}x{wmma_n} WMMA tiles"
        )
    if m_warp * n_warp * wave_size > max_block:
        raise ValueError(
            f"[grouped-moe {label}] wave grid {m_warp}x{n_warp} needs "
            f"{m_warp * n_warp * wave_size} threads > {max_block}"
        )
    return tile_m // m_warp // wmma_m


def _grouped_a8w4_tdm_moe(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    *,
    E,
    model_dim,
    inter_dim,
    dtype,
    activation,
    w1_scale,
    w2_scale,
    bias1,
    bias2,
    swiglu_limit,
    doweight_stage1,
    tile_m=64,
    tile_n=256,
    tile_k=128,
    m_warp=1,
    n_warp=4,
    num_buffers=3,
    tile_m2=None,
    tile_n2=None,
    tile_k2=None,
    m_warp2=None,
    n_warp2=None,
    num_buffers2=None,
    cluster_m=-1,
    cluster_n=-1,
    cluster_m2=-1,
    cluster_n2=None,
    waves_per_tensor_tdm=-1,
    waves_per_tensor_tdm2=None,
    next_stage_prefetch=0,
    tdm_as_in_prologue=0,
    tdm_b_th=0,
    lds_soa_load_interleave=0,
    rolled_drain=0,
    persistent_workers=0,
    persistent_workers2=0,
    data_format="a8w4",
    expert_mask=None,
    num_local_tokens=None,
    num_valid_routes=None,
    stage2_scatter: Stage2ScatterContext | None = None,
    situ_beta=1.0,
    situ_linear_beta=1.0,
    a1_scale=None,
    allow_gather_defer=True,
    shared=None,
    moe_gather=None,
    gather_scale_prologue=None,
):
    # moe_gather=False: no A gather at this size (AITER_MOE_GATHER_CFG "off").
    # gather_scale_prologue: the gather's scale prologue (None: the environment).
    import functools

    import torch

    from aiter.ops.flydsl.grouped_gemm_mxfp4 import flydsl_grouped_gemm_a8w4_masked
    from aiter.ops.flydsl.moe_kernels import (
        flydsl_moe_fused_ep_route_quant_compact,
        flydsl_moe_fused_quant_preshuffle,
        flydsl_moe_topids_to_rows,
    )

    device = hidden_states.device
    token_num, topk = topk_ids.shape
    enable_ep_scatter = stage2_scatter is not None
    # FHMoE bf16 shared activations: the shared expert (E - 1) routed in token
    # order, so its tiles read hidden_states rows directly.
    _sh_bf16 = (
        shared is not None
        and os.environ.get("AITER_FHMOE_SHARED_ACT", "bf16") == "bf16"
    )
    _sh_token_order = int(E) - 1 if _sh_bf16 else -1
    _compact_ctx = _flydsl_dispatch_context()
    _compact = bool(
        _compact_ctx is not None and getattr(_compact_ctx, "compact_layout", False)
    )
    if _compact:
        stage2_scatter = _compact_ctx
    if tile_m2 is None:
        tile_m2 = tile_m
    if tile_n2 is None:
        tile_n2 = tile_n
    if tile_k2 is None:
        tile_k2 = tile_k
    if num_buffers2 is None:
        num_buffers2 = num_buffers
    if waves_per_tensor_tdm2 is None:
        waves_per_tensor_tdm2 = waves_per_tensor_tdm
    if m_warp2 is None:
        m_warp2 = m_warp
    if n_warp2 is None:
        n_warp2 = n_warp
    if cluster_n2 is None:
        # The two stages want different cluster widths: gemm1 gains from the
        # multicast of its shared A operand, while gemm2 loses more than it
        # gains once its scatter epilogue runs on a narrower tile_m2. Blank
        # keeps gemm2 on gemm1's width, i.e. the historical behaviour.
        cluster_n2 = cluster_n
    if _compact:
        # The plan padded every expert's row count up to this alignment, and its
        # psum is what the GEMM binary-searches as its m-tile map. A tile wider
        # than the alignment would cover the tail of one expert and the head of
        # the next, so the tile follows the plan rather than the CSV alone.
        _plan_align = int(getattr(_compact_ctx, "compact_align_m", 0) or 0)
        if _plan_align:
            tile_m = min(int(tile_m), _plan_align)
            # psum holds each expert's unpadded end, so a gemm2 tile narrower
            # than the alignment can start in an expert's padding, map to the
            # next expert, and scatter stale ep_rowmap rows into live slots.
            tile_m2 = _plan_align
            if _plan_align % tile_m or _plan_align % tile_m2:
                raise ValueError(
                    f"[grouped-moe compact] tiles {tile_m}/{tile_m2} do not divide "
                    f"the compact plan's row alignment {_plan_align}"
                )
    wmma_rep = get_wmma_m_rep(tile_m, tile_n, m_warp, n_warp, "gemm1")
    wmma_rep2 = get_wmma_m_rep(tile_m2, tile_n2, m_warp2, n_warp2, "gemm2")
    _align_m = max(tile_m, tile_m2)
    # Both GEMMs walk the same contiguous layout, each with its own tile height,
    # so every expert must start on a row that is a multiple of both. Aligning to
    # the larger tile only achieves that when it is a multiple of the smaller one.
    if _align_m % tile_m or _align_m % tile_m2:
        raise ValueError(
            f"[grouped-moe] tile_m={tile_m} and tile_m2={tile_m2} must both "
            f"divide their max ({_align_m}); otherwise a GEMM tile straddles "
            "two experts and silently computes against the wrong weights"
        )
    contiguous_m = max(
        _align_m, _tdm_align_up(token_num * topk + E * _align_m - topk, _align_m)
    )
    max_m = max(_align_m, _tdm_align_up(token_num * topk, _align_m))
    if _compact:
        # Rows this step can hold, falling back to the arena's when the caller
        # gave no bound. The arena is sized for a full prefill, so spending it on
        # a decode step both oversizes the grid and pads every expert.
        _compact_rows = int(getattr(_compact_ctx, "compact_rows", 0) or 0)
        contiguous_m = int(hidden_states.shape[0])
        if _compact_rows:
            contiguous_m = min(_compact_rows, contiguous_m)
        max_m = contiguous_m

    # Expert-Parallel (EP) wiring. ``topk_ids`` then carry GLOBAL expert ids; the
    # route kernel remaps them to local buckets via ``g2l_lut`` (sentinel E =
    # dropped/non-local route), casts the f32 route weights into ``_gather_w_buf``
    # (kept -> weight_dtype, dropped -> 0), and skips the EP dead-tail (routes >=
    # num_valid_routes / tokens >= num_valid_tokens). Non-local routes claim no
    # per-expert slot, so ``_masked_m`` / ``psum`` -- and the rows the GEMMs
    # actually compute -- cover only the routes this rank owns. ``contiguous_m``
    # stays the static worst case to keep the launch grid CUDAGraph-safe; the
    # surplus tiles fall past ``psum`` and exit early. The TDM batched GEMMs
    # themselves are EP-agnostic: they operate on the routed contiguous layout.
    _is_ep = expert_mask is not None
    # The prefill route/quant wrote MoE1's A scales row-major (no preshuffle).
    _prepared_row_major = False
    _g2l_lut = None
    _g2l_counter = None
    _gather_w_buf = None
    _ep_nvr = None
    _ep_nvt = None
    _fuse_ep_route_quant = False
    _route_psum_fused = False
    # Set when a deferred top-k was fused with the routing and the quant.
    _prepared_a1 = None
    # gather_a: MoE1's grouped row -> token map (A rows token-major).
    _a_row_map = None
    ep_rowmap = None
    if _compact or _is_ep:
        resolve_deferred_topk()
    if _compact:
        _masked_m = stage2_scatter.compact_masked_m
        topids_to_rows = None
    elif _is_ep:
        if num_local_tokens is not None:
            _ep_nvt = (
                num_local_tokens.reshape(-1)[:1]
                .to(device=device, dtype=torch.int32)
                .contiguous()
            )
        else:
            # torch.full builds directly on-device (fill kernel, no H2D copy), so
            # this stays legal under CUDA graph capture. torch.tensor([...],
            # device=cuda) would allocate a CPU tensor and cudaMemcpy it, which
            # capture rejects unless pinned.
            _ep_nvt = torch.full((1,), int(token_num), dtype=torch.int32, device=device)
        _direct_ep_mask = _flydsl_dispatch_context() is not None and os.environ.get(
            "AITER_TDM_DIRECT_EP_MASK", "1"
        ) in (
            "1",
            "true",
            "True",
        )
        _fuse_ep_route_quant = (
            _direct_ep_mask
            and enable_ep_scatter
            and int(E) <= 256
            and a1_scale is not None
            and hidden_states.dtype
            in (
                dtypes.fp8,
                torch.uint8,
                dtypes.fp4x2,
            )
            and os.environ.get("AITER_TDM_FUSE_ROUTE_QUANT", "0")
            in ("1", "true", "True")
        )
        if _fuse_ep_route_quant:
            _g2l_counter = route_counter_buffer(E, device)
            _ep_nvr = _ep_nvt
            _masked_m = None
            topids_to_rows = None
        elif _direct_ep_mask:
            # MegaMoE assigns each rank one aligned contiguous E-expert slice.
            # The route kernel can therefore test mask[global_id] and map with
            # global_id % E directly; no LUT/cumsum launch is needed.
            _g2l_lut = (
                expert_mask.to(device=device, dtype=torch.int32)
                .reshape(-1)
                .contiguous()
            )
            _g2l_counter = route_counter_buffer(E, device)
            _ep_nvr = torch.empty(1, dtype=torch.int32, device=device)
        else:
            _g2l_lut, _g2l_counter, _g2l_nvr = _build_g2l_lut(
                expert_mask, E, device, nvt=_ep_nvt, topk=int(topk)
            )
            _ep_nvr = (
                _g2l_nvr if _g2l_nvr is not None else (_ep_nvt * int(topk)).contiguous()
            )
        # Pre-allocate ep_rowmap so the route kernel can fuse its sentinel fill
        # (fire-and-forget stores interleaved with route work, no extra barrier).
        if enable_ep_scatter:
            ep_rowmap = torch.empty(
                (int(contiguous_m) + 1, 2), dtype=torch.int32, device=device
            )
        if not _fuse_ep_route_quant:
            # Route kernel writes every entry (kept -> weight_dtype cast,
            # dropped -> 0), so the buffer is fully kernel-written.
            _gather_w_buf = torch.empty((token_num, topk), dtype=dtype, device=device)
            _masked_m, topids_to_rows = flydsl_moe_topids_to_rows(
                topk_ids,
                E,
                max_m,
                g2l_lut=_g2l_lut,
                gather_w=_gather_w_buf,
                weight_in=topk_weight,
                counter=_g2l_counter,
                num_local_tokens=num_local_tokens,
                num_valid_routes=_ep_nvr,
                ep_rowmap=ep_rowmap,
                contiguous_expert_mask=_direct_ep_mask,
            )
    else:
        _fuse_ep_route_quant = False
        ep_rowmap = None
        # A top-k the caller deferred to here (defer_topk_softmax): at small M
        # one launch computes it together with the routing below and the
        # activation quant further down. Anything this path cannot fuse gets
        # the plain top-k first, so the buffers are filled either way.
        _deferred = _take_deferred_topk(topk_ids, topk_weight)
        if _deferred is not None:
            _quant_mode_early = "fp4" if data_format == "fp4" else "fp8"
            # FHMoE on bf16 shared activations: the fused kernels route the
            # shared expert (the deferral's shared column) in token order and
            # leave its rows unquantized, as its tiles read hidden_states.
            _dsh = int(_deferred.num_shared)
            _fused_sh = _dsh == 1
            _fused_topk = int(topk) - _dsh
            _fusable = (
                not _compact
                and a1_scale is None
                and hidden_states.dim() == 2
                and int(E) == _deferred.gating_output.shape[1]
                and _same_count(_deferred.num_valid_rows, num_local_tokens)
                and _fused_sh == _sh_bf16
                and (shared is None or _sh_bf16)
            )
            _pre = _deferred.prepared
            if (
                _pre is not None
                and _fusable
                and not _fused_sh
                # the router kernel quantized for this call's activation dtype
                and _pre[1][5].shape[-1]
                == (
                    hidden_states.shape[1]
                    if _quant_mode_early == "fp8"
                    else hidden_states.shape[1] // 2
                )
                and _pre[0] == (int(_align_m), int(contiguous_m), int(wmma_rep))
                and _pre[1][0].data_ptr() == topk_weight.data_ptr()
                and _pre[1][1].data_ptr() == topk_ids.data_ptr()
                and _same_count(_pre[2], _deferred.num_valid_rows)
            ):
                # The router kernel already computed this deferral's top-k, routing and
                # activation quant (fused_gemm_a16w16_router_shared_expert_topk).
                _prepared_a1 = _pre[1]
            elif _fusable and fused_topk_route_quant_supported(
                _deferred.gating_output,
                hidden_states,
                _fused_topk,
                _deferred.renormalize,
                shared=_fused_sh,
            ):
                _prepared_a1 = fused_topk_route_quant(
                    _deferred.gating_output,
                    hidden_states,
                    _fused_topk,
                    align_m=_align_m,
                    contiguous_m=contiguous_m,
                    wmma_rep=wmma_rep,
                    quant_mode=_quant_mode_early,
                    num_valid_rows=_deferred.num_valid_rows,
                    topk_weights=topk_weight,
                    topk_ids=topk_ids,
                    shared=_fused_sh,
                )
            elif (
                _fusable
                and fused_topk_route_quant_prefill_supported(
                    _deferred.gating_output,
                    hidden_states,
                    _fused_topk,
                    _deferred.renormalize,
                    shared=_fused_sh,
                )
            ):
                # Prefill sizes: the same outputs from two launches in place of
                # the eight of the split path below (one with row-major scales).
                _prepared_row_major = topk_route_quant_prefill_row_major_scale()
                _gather_a = (
                    _prepared_row_major
                    and moe_gather_a()
                    and moe_gather is not False
                    and int(token_num) < 0xFFFF
                    and _gather_a_ok(tile_m, m_warp, n_warp, gather_scale_prologue)
                    and _gather_tile_is_align(tile_m, _align_m)
                )
                _prepared_a1 = fused_topk_route_quant_prefill(
                    _deferred.gating_output,
                    hidden_states,
                    _fused_topk,
                    align_m=_align_m,
                    contiguous_m=contiguous_m,
                    wmma_rep=wmma_rep,
                    quant_mode=_quant_mode_early,
                    num_valid_rows=_deferred.num_valid_rows,
                    topk_weights=topk_weight,
                    topk_ids=topk_ids,
                    shared=_fused_sh,
                    row_major_scale=_prepared_row_major,
                    gather_payload=_gather_a,
                )
                if _gather_a:
                    _a_row_map = _prepared_a1[7]
            else:
                _deferred.resolve()
        # TP with a per-pass real row count (ATOM's `Context.scheduled_tokens_gpu`):
        # the rows past it are a graph bucket's padding, routed to expert -1 by
        # the top-k. The route kernels drop those routes; the same bounds the EP
        # path derives make the quant gather, the remap and the gather/reduce
        # skip the tail instead of reading rows that were never allocated.
        if num_local_tokens is not None:
            _ep_nvt = (
                num_local_tokens.reshape(-1)[:1]
                .to(device=device, dtype=torch.int32)
                .contiguous()
            )
            # A caller-precomputed `num_local_tokens * topk` (one per forward,
            # not one multiply per MoE layer); derived here when absent.
            if num_valid_routes is not None:
                _ep_nvr = (
                    num_valid_routes.reshape(-1)[:1]
                    .to(device=device, dtype=torch.int32)
                    .contiguous()
                )
            elif _prepared_a1 is None:
                _ep_nvr = (_ep_nvt * int(topk)).contiguous()
        # Small batches (decode): one workgroup routes, scans and remaps, in place
        # of the counter fill, moe_route and contiguous_psum_remap (same outputs).
        _route_psum_fused = (
            int(token_num) * int(topk) <= _FUSED_ROUTE_PSUM_MAX_NUMEL
            and int(E) <= _FUSED_ROUTE_PSUM_MAX_EXPERTS
        )
        if _prepared_a1 is not None:
            _masked_m, topids_to_rows, psum = _prepared_a1[2:5]
            _route_psum_fused = True
        elif _route_psum_fused:
            # Same alignment as contiguous_psum_remap below.
            _masked_m, topids_to_rows, psum = fused_route_psum_remap(
                topk_ids, E, max_m, _align_m, shared_expert=_sh_token_order
            )
        else:
            _masked_m, topids_to_rows = flydsl_moe_topids_to_rows(
                topk_ids, E, max_m, shared_expert=_sh_token_order
            )
    # EP gemm2-fused scatter: the ep_rowmap was allocated (and sentinel-filled by
    # the route kernel) above; build the scatter params dict for contiguous_psum_remap.
    ep_scatter_params = None
    if enable_ep_scatter:
        if _compact:
            ep_rowmap = stage2_scatter.compact_ep_rowmap
        else:
            ep_scatter_params = {
                "gather_w": _gather_w_buf,
                "tis": stage2_scatter.source_token_map,
                "ep_rowmap": ep_rowmap,
                "topk": int(topk),
                "max_tok": int(stage2_scatter.max_tokens_per_rank),
                "slot_stride": int(stage2_scatter.max_tokens_per_rank) * int(topk),
            }
    _fuse_psum_quant = (
        _is_ep
        and enable_ep_scatter
        and not _compact
        and not _fuse_ep_route_quant
        and int(E) <= 256
        and dtype in (torch.bfloat16, dtypes.bf16)
        and _flydsl_dispatch_context() is not None
        and os.environ.get("AITER_TDM_FUSE_PSUM_QUANT", "1") in ("1", "true", "True")
    )
    ep_psum_params = None
    if _compact:
        psum = stage2_scatter.compact_psum
    elif _fuse_ep_route_quant:
        psum = None
    elif _fuse_psum_quant:
        # The remapper's scan and ep_rowmap scatter ride the quant kernel:
        # every workgroup re-derives the (E,) prefix in LDS, so this launch
        # disappears without a grid-wide wait.  Every row below psum[e] has
        # exactly one kept route and is overwritten below; GEMM2 clamps its
        # rowmap TDM load to mn_oob, so padding rows need no sentinel fill.
        psum = torch.empty(int(E), dtype=torch.int32, device=device)
        ep_psum_params = {
            "masked_m": _masked_m,
            "psum": psum,
            "gather_w": _gather_w_buf,
            "tis": stage2_scatter.source_token_map,
            "ep_rowmap": ep_rowmap,
            "experts": int(E),
            "tile_m": int(tile_m),
            "topk": int(topk),
            "max_tok": int(stage2_scatter.max_tokens_per_rank),
            "slot_stride": int(stage2_scatter.max_tokens_per_rank) * int(topk),
            "route_max_m": int(max_m),
        }
    elif not _route_psum_fused:
        # _align_m, not tile_m: gemm2 may tile M more coarsely than gemm1, and a
        # start aligned only to tile_m would let a gemm2 tile cross an expert
        # boundary (see the divisibility check above).
        _starts, psum, _ = contiguous_psum_remap(
            _masked_m,
            topids_to_rows,
            E,
            max_m,
            _align_m,
            num_valid_routes=_ep_nvr,
            ep_scatter_params=ep_scatter_params,
        )
        psum = psum.to(torch.int32).contiguous()
    # Turns the TDM GEMM2 epilogue into the fused P2P scatter-combine.
    _ep_gemm2_kwargs = (
        {
            "stage2_scatter": stage2_scatter,
            "ep_destination_stride": (
                int(stage2_scatter.max_tokens_per_rank) * int(topk)
            ),
            "ep_row_map": ep_rowmap,
        }
        if enable_ep_scatter
        else {}
    )

    out_is_f16 = 1 if (dtype == torch.float16 or dtype == dtypes.fp16) else 0
    two_inter = 2 * inter_dim
    # Stage1 epilogue code: 1 silu, 2 swiglu, 3 SiTUv2. The caller has already
    # rejected anything else.
    if activation == ActivationType.Swiglu:
        stage1_act = 2
    elif activation == ActivationType.Situv2:
        stage1_act = 3
    else:
        stage1_act = 1
    # SiTUv2 is bounded by construction and takes no clamp, so the limit only
    # ever applies to swiglu.
    sl = (
        float(swiglu_limit)
        if swiglu_limit
        else (7.0 if activation == ActivationType.Swiglu else float("inf"))
    )
    _situ_kw = {"situ_beta": situ_beta, "situ_linear_beta": situ_linear_beta}
    _b1 = (
        bias1.to(dtype).contiguous()
        if (bias1 is not None and bias1.numel() > 0)
        else None
    )
    _b2 = (
        bias2.to(dtype).contiguous()
        if (bias2 is not None and bias2.numel() > 0)
        else None
    )
    _is_fp4 = data_format == "fp4"
    _quant_mode = "fp4" if _is_fp4 else "fp8"
    _a_is_fp4 = 1 if _is_fp4 else 0

    # Bound once, because the quant pass below rebinds a1_scale to the
    # PRESHUFFLED GROUPED scale. Both are uint8 and both have a plausible
    # shape, so nothing downstream could tell which one it was handed.
    src_a1_scale = a1_scale

    # Pre-quantized activation: an MX payload plus its e8m0 row is what a
    # quantizing EP dispatch delivers, and it is also aiter's standing meaning
    # for this pair.
    _prequantized = src_a1_scale is not None and hidden_states.dtype in (
        dtypes.fp8,
        torch.uint8,
        dtypes.fp4x2,
    )
    if src_a1_scale is not None and not _prequantized:
        # Loud rather than silently re-quantizing something already quantized.
        assert hidden_states.dtype == dtype, (
            f"a1_scale given with hidden_states dtype {hidden_states.dtype}: "
            "expected packed MX bytes (pre-quantized) or the model dtype (ignored)"
        )
    # Checked, not inferred: a wire disagreeing with the GEMM's data_format would
    # read into the next token's bytes and produce plausible garbage.
    _src_width = hidden_states.shape[-1]
    if _prequantized:
        _want_width = model_dim // 2 if _is_fp4 else model_dim
        assert _src_width == _want_width, (
            f"prequantized {_quant_mode} payload should be {_want_width} B per "
            f"row at model_dim {model_dim}, got {_src_width}"
        )

    # A quantizing TDM dispatch lands the e8m0 row on the wire row-major.
    # Compact dispatch is already in GEMM row order, so gemm1 interleaves on
    # the LDS read. The mori path still has to gather into grouped rows; it
    # writes those scales row-major too. Scattering them into the interleaved
    # layout in this kernel, then having gemm1 read that layout, was slower
    # than one coalesced store plus the row-major LDS read -- BUT only on the
    # decode kernel (tile_m=256, wmma_rep=8). gemm1's row-major A-scale read is
    # a strided ds_read with a 2-way bank conflict; on the prefill tile
    # (tile_m=64, m_warp=1) that conflict costs more than the preshuffle saves
    # (measured: gemm1 +18%, net +9us/layer at 4k tokens), and on tiny decode
    # batches (<~1k tokens) the small-M gemm1 regresses too. Gate on both so
    # prefill and ramp steps keep the original interleaved store untouched.
    _rm_min_tokens = int(os.environ.get("AITER_TDM_ROW_MAJOR_A1_MIN_TOKENS", "1024"))
    _row_major_a1 = (
        _prequantized
        and not _compact
        and not _fuse_ep_route_quant
        and ep_psum_params is None
        and int(tile_m) >= 256
        and int(token_num) >= _rm_min_tokens
        and os.environ.get("AITER_TDM_ROW_MAJOR_A1_SCALE", "1") in ("1", "true", "True")
    )
    _row_major_ascale = (_compact and _prequantized) or _row_major_a1
    # 2: row-major and bounded by the expert's rows (the prefill route/quant
    # leaves tile padding rows unwritten).
    _row_major_ascale = 2 if _prepared_row_major else int(_row_major_ascale)
    # Local quant instead writes one compact row-major row per token and rebuilds
    # the interleaved layout gemm1 reads in a second pass, so neither write lands
    # 4 B per cache line. A compact plan drives the GEMM off recv rows and passes
    # dummy topk_ids, so its token count cannot size a per-token scale buffer.
    _compact_ascale = (
        not _compact
        and _prepared_a1 is None
        and not _prequantized
        and (_ep_nvr is None or not _is_ep)
        and _use_fused_quant_preshuffle(
            model_dim, wmma_rep, _quant_mode, token_num, topk
        )
    )
    _compact_ascale_buf = None
    _row_to_token = None
    if _compact_ascale:
        _compact_ascale_buf = torch.empty(
            (token_num, model_dim // 32), dtype=torch.uint8, device=device
        )
        # -1 marks tile padding no route points at, which the rebuild zero-fills.
        _row_to_token = torch.full(
            (int(contiguous_m),), -1, dtype=torch.int32, device=device
        )
    _a1_wire_stride = (
        int(stage2_scatter.compact_wire_row_stride) if _compact and _prequantized else 0
    )
    if _compact and _prequantized:
        a1_payload = hidden_states[:contiguous_m].reshape(1, contiguous_m, _src_width)
        a1_scale = src_a1_scale
    elif _prepared_a1 is not None:
        a1_payload, a1_scale = _prepared_a1[5], _prepared_a1[6]
    elif _fuse_ep_route_quant:
        route_ws = route_fused_workspace(E, device)
        (
            a1_payload,
            a1_scale,
            _masked_m,
            topids_to_rows,
            _starts,
            psum,
        ) = flydsl_moe_fused_ep_route_quant_compact(
            hidden_states.reshape(token_num, _src_width),
            src_a1_scale,
            topk_ids,
            topk_weight,
            _ep_nvt,
            E=E,
            tile_m=tile_m,
            contiguous_m=contiguous_m,
            wmma_rep=wmma_rep,
            quant_mode=_quant_mode,
            route_workspace=route_ws,
            tis=stage2_scatter.source_token_map,
            ep_rowmap=ep_rowmap,
            max_tok=int(stage2_scatter.max_tokens_per_rank),
            slot_stride=int(stage2_scatter.max_tokens_per_rank) * int(topk),
        )
    else:
        a1_payload, a1_scale = flydsl_moe_fused_quant_preshuffle(
            hidden_states.reshape(1, token_num, _src_width),
            1,
            contiguous_m,
            wmma_rep=wmma_rep,
            quant_mode=_quant_mode,
            masked_m=None,
            topids_to_rows=topids_to_rows,
            source_topk=topk,
            num_valid_routes=_ep_nvr,
            prequantized_scale=src_a1_scale if _prequantized else None,
            out_scale=_compact_ascale_buf,
            row_to_token=_row_to_token,
            ep_psum_params=ep_psum_params,
            row_major_scale=_row_major_a1,
        )
        if _compact_ascale:
            a1_scale = flydsl_moe_scatter_preshuffle_scale(
                _compact_ascale_buf,
                _row_to_token,
                1,
                contiguous_m,
                wmma_rep=wmma_rep,
                scale_k_per_tile=tile_k // 32,
            )

    # The routing and the activation quant are launched: a caller's hook
    # (``after_routing_launched``) may fork work onto another stream here, so it
    # runs beside the expert GEMMs and not beside the routing.
    _routing_hook = _take_routing_hook()
    if _routing_hook is not None:
        _routing_hook()

    # Fuse gemm1 activation + MX quantization + scale preshuffle into the
    # kernel epilogue, eliminating the standalone
    # flydsl_moe_fused_quant_preshuffle call between gemm1 and gemm2.
    disable_gemm1_requant = _as_bool(
        os.environ.get("AITER_FLYDSL_DISABLE_GEMM1_REQUANT"), False
    )
    _fuse_quant = _b1 is None and not disable_gemm1_requant
    w1_u8 = _grouped_weight_uint8(w1)
    w1s_i32 = w1_scale.reshape(-1).view(torch.int32)
    # FHMoE (see fhmoe_shared_weights): the last expert's tiles read fp8 weights.
    sh1 = sh2 = {}
    if shared is not None:
        sw1, sw2, sw1s, sw2s = shared
        sh1 = {"shared_w": sw1, "shared_w_scales": sw1s, "shared_rows": token_num}
        sh2 = {"shared_w": sw2, "shared_w_scales": sw2s, "shared_rows": token_num}
        persistent_workers = persistent_workers2 = 0
        if _sh_bf16:
            # The shared expert on bf16 activations. Routed in token order (see
            # _sh_token_order), its segment's row r is token r: its stage-1 A is
            # hidden_states itself and its stage-1 SiLU output a bf16 side
            # buffer in token order, which stage 2 reads.
            if (
                topids_to_rows is None
                or int(tile_m2) != int(tile_m)
                or hidden_states.dtype != torch.bfloat16
            ):
                raise NotImplementedError(
                    "FHMoE bf16 shared activations need the TP route kernels, "
                    "bf16 hidden states and equal stage tile_m"
                )
            act_sh = torch.empty(
                (int(token_num), inter_dim), dtype=torch.bfloat16, device=device
            )
            x_sh = hidden_states.reshape(-1, model_dim).contiguous()
            sh1 = dict(sh1, shared_a=x_sh, shared_c=act_sh)
            sh2 = dict(sh2, shared_a=act_sh)

    if _fuse_quant:
        # Pre-allocate MX payload + preshuffled e8m0 scale for gemm1 output.
        # These are written directly by the kernel's fused quant epilogue.
        payload_bytes = inter_dim // 2 if _is_fp4 else inter_dim
        scale_bytes = inter_dim // 32  # one e8m0 byte per 32-element MX block
        a2_payload = torch.empty(
            (1, contiguous_m, payload_bytes), dtype=torch.uint8, device=device
        )
        a2_scale = torch.empty(
            (1, contiguous_m // wmma_rep2, scale_bytes * wmma_rep2),
            dtype=torch.uint8,
            device=device,
        )
        # The gemm1 kernel writes fp8 payload to `a2_payload` (passed as
        # `out` / arg_c) and preshuffled e8m0 scale to `a2_scale` (passed via
        # quant_scale / arg_quant_scale).
    _c12 = None
    if _fuse_quant and os.environ.get("AITER_MOE_CLUSTER12", "0") == "1":
        from aiter.ops.flydsl.moe_cluster12 import cluster12_config

        _c12 = cluster12_config(
            token_num=token_num,
            N1=two_inter,
            K1=model_dim,
            N2=model_dim,
            K2=inter_dim,
            tile_m=tile_m,
            tile_m2=tile_m2,
            m_warp=m_warp,
            m_warp2=m_warp2,
            wmma_rep2=wmma_rep2,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            cluster_m2=cluster_m2,
            cluster_n2=cluster_n2,
            persistent_workers=persistent_workers,
            persistent_workers2=persistent_workers2,
            a_row_map=_a_row_map,
            row_major_ascale=_row_major_ascale,
            tdm_as_in_prologue=tdm_as_in_prologue,
            a_is_fp4=_a_is_fp4,
            disallowed=(
                enable_ep_scatter
                or _compact
                or _is_ep
                or shared is not None
                or _b1 is not None
                or _b2 is not None
                or kernel_bench_callable is not None
            ),
        )
    _f12 = None
    if _c12 is None and _fuse_quant and os.environ.get("AITER_MOE_FUSED12", "0") == "1":
        from aiter.ops.flydsl.moe_fused12 import (
            fused12_eligible,
            fused12_overrides,
            fused12_stage2_waves,
        )

        # Fused-launch tile overrides (scheduling only, bitwise): s1 keeps its
        # tile_m / m_warp (the a2 scale layout), the rest may change.
        _f12c = dict(
            tile_n=tile_n, tile_k=tile_k, n_warp=n_warp, num_buffers=num_buffers,
            tile_n2=tile_n2, tile_k2=tile_k2, n_warp2=n_warp2,
            num_buffers2=num_buffers2, waves_per_tensor_tdm=waves_per_tensor_tdm,
            waves_per_tensor_tdm2=waves_per_tensor_tdm2,
        )
        _f12o = fused12_overrides(_get_padded_m(token_num))
        _f12c.update({k: int(v) for k, v in (_f12o or {}).items() if k in _f12c})
        _f12_w2 = (
            None
            if _f12o is None
            else fused12_stage2_waves(
                m_warp, _f12c["n_warp"], _f12c["tile_n2"], m_warp2, _f12c["n_warp2"]
            )
        )
        if (
            _f12_w2 is not None
            and not (enable_ep_scatter or _compact or _is_ep or shared is not None)
            and _b1 is None
            and _b2 is None
            and kernel_bench_callable is None
            and tile_m2 // _f12_w2[0] // 16 == wmma_rep2
            and fused12_eligible(
                token_num=token_num, tile_m=tile_m, tile_m2=tile_m2,
                cluster_m=cluster_m, cluster_n=cluster_n, cluster_m2=cluster_m2,
                cluster_n2=cluster_n2, persistent_workers=persistent_workers,
                persistent_workers2=persistent_workers2,
                n_tiles1=(two_inter + _f12c["tile_n"] - 1) // _f12c["tile_n"],
                n_tiles2=(model_dim + _f12c["tile_n2"] - 1) // _f12c["tile_n2"],
                device=device,
            )
        ):
            _f12 = _f12_w2
    if _c12 is not None:
        from aiter.ops.flydsl.moe_cluster12 import flydsl_moe_cluster12_a8w4

        grouped_out = torch.empty(
            (1, contiguous_m, model_dim), dtype=dtype, device=device
        )
        flydsl_moe_cluster12_a8w4(
            grouped_out,
            a1_payload,
            w1_u8,
            a1_scale,
            w1s_i32,
            a2_payload,
            a2_scale,
            _grouped_weight_uint8(w2),
            w2_scale.reshape(-1).view(torch.int32),
            psum,
            n_experts=E,
            contiguous_m=contiguous_m,
            N1=two_inter,
            K1=model_dim,
            N2=model_dim,
            K2=inter_dim,
            out_is_f16=out_is_f16,
            a_is_fp4=_a_is_fp4,
            stage1_act=stage1_act,
            swiglu_limit=sl,
            quant_wmma_rep=wmma_rep2,
            next_stage_prefetch=next_stage_prefetch,
            tdm_b_th=tdm_b_th,
            lds_soa_load_interleave=lds_soa_load_interleave,
            rolled_drain=rolled_drain,
            max_routes=int(token_num) * int(topk),
            **_c12,
            **_situ_kw,
        )
        _f12 = True  # skip unfused s2 below
    elif _f12 is not None:
        from aiter.ops.flydsl.moe_fused12 import flydsl_moe_fused12_a8w4

        grouped_out = torch.empty(
            (1, contiguous_m, model_dim), dtype=dtype, device=device
        )
        flydsl_moe_fused12_a8w4(
            grouped_out,
            a1_payload,
            w1_u8,
            a1_scale,
            w1s_i32,
            a2_payload,
            a2_scale,
            _grouped_weight_uint8(w2),
            w2_scale.reshape(-1).view(torch.int32),
            psum,
            n_experts=E,
            contiguous_m=contiguous_m,
            N1=two_inter,
            K1=model_dim,
            N2=model_dim,
            K2=inter_dim,
            tile_m=tile_m,
            tile_n=_f12c["tile_n"],
            tile_k=_f12c["tile_k"],
            m_warp=m_warp,
            n_warp=_f12c["n_warp"],
            num_buffers=_f12c["num_buffers"],
            tile_n2=_f12c["tile_n2"],
            tile_k2=_f12c["tile_k2"],
            m_warp2=_f12[0],
            n_warp2=_f12[1],
            num_buffers2=_f12c["num_buffers2"],
            out_is_f16=out_is_f16,
            a_is_fp4=_a_is_fp4,
            stage1_act=stage1_act,
            swiglu_limit=sl,
            quant_wmma_rep=wmma_rep2,
            waves_per_tensor_tdm=_f12c["waves_per_tensor_tdm"],
            waves_per_tensor_tdm2=_f12c["waves_per_tensor_tdm2"],
            next_stage_prefetch=next_stage_prefetch,
            tdm_as_in_prologue=tdm_as_in_prologue,
            tdm_b_th=tdm_b_th,
            lds_soa_load_interleave=lds_soa_load_interleave,
            rolled_drain=rolled_drain,
            row_major_ascale=_row_major_ascale,
            a_row_stride_bytes=_a1_wire_stride,
            a_scale_row_stride_bytes=_a1_wire_stride,
            a_row_map=_a_row_map,
            max_routes=int(token_num) * int(topk),
            **_situ_kw,
        )
    elif _fuse_quant:
        flydsl_grouped_gemm_a8w4_masked(
            a2_payload.view(torch.uint8),
            a1_payload,
            w1_u8,
            a1_scale,
            w1s_i32,
            psum,
            n_experts=E,
            contiguous_m=contiguous_m,
            N=two_inter,
            K=model_dim,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            out_is_f16=out_is_f16,
            a_is_fp4=_a_is_fp4,
            stage1_act=stage1_act,
            **sh1,
            bias=_b1,
            swiglu_limit=sl,
            num_buffers=num_buffers,
            stage1_quant_out=1,
            quant_scale=a2_scale,
            quant_wmma_rep=wmma_rep2,
            persistent_workers=persistent_workers,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            waves_per_tensor_tdm=waves_per_tensor_tdm,
            next_stage_prefetch=next_stage_prefetch,
            tdm_as_in_prologue=tdm_as_in_prologue,
            tdm_b_th=tdm_b_th,
            lds_soa_load_interleave=lds_soa_load_interleave,
            rolled_drain=rolled_drain,
            row_major_ascale=_row_major_ascale,
            a_row_stride_bytes=_a1_wire_stride,
            a_scale_row_stride_bytes=_a1_wire_stride,
            a_row_map=_a_row_map,
            gather_scale_prologue=gather_scale_prologue,
            **_situ_kw,
        )
    else:
        # Original path: bf16 intermediate + separate quant kernel.
        y = torch.empty((1, contiguous_m, inter_dim), dtype=dtype, device=device)
        flydsl_grouped_gemm_a8w4_masked(
            y,
            a1_payload,
            w1_u8,
            a1_scale,
            w1s_i32,
            psum,
            n_experts=E,
            contiguous_m=contiguous_m,
            N=two_inter,
            K=model_dim,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            out_is_f16=out_is_f16,
            a_is_fp4=_a_is_fp4,
            stage1_act=stage1_act,
            **sh1,
            bias=_b1,
            swiglu_limit=sl,
            num_buffers=num_buffers,
            persistent_workers=persistent_workers,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            waves_per_tensor_tdm=waves_per_tensor_tdm,
            next_stage_prefetch=next_stage_prefetch,
            tdm_as_in_prologue=tdm_as_in_prologue,
            tdm_b_th=tdm_b_th,
            lds_soa_load_interleave=lds_soa_load_interleave,
            rolled_drain=rolled_drain,
            row_major_ascale=_row_major_ascale,
            a_row_stride_bytes=_a1_wire_stride,
            a_scale_row_stride_bytes=_a1_wire_stride,
            a_row_map=_a_row_map,
            gather_scale_prologue=gather_scale_prologue,
            **_situ_kw,
        )
        a2_payload, a2_scale = flydsl_moe_fused_quant_preshuffle(
            y,
            1,
            contiguous_m,
            wmma_rep=wmma_rep2,
            quant_mode=_quant_mode,
            masked_m=None,
            topids_to_rows=None,
        )

    if _f12 is None:
        grouped_out = torch.empty(
            (1, contiguous_m, model_dim), dtype=dtype, device=device
        )
    w2_u8 = _grouped_weight_uint8(w2)
    w2s_i32 = w2_scale.reshape(-1).view(torch.int32)
    if _f12 is None:
        flydsl_grouped_gemm_a8w4_masked(
            grouped_out,
            a2_payload,
            w2_u8,
            a2_scale,
            w2s_i32,
            psum,
            n_experts=E,
            contiguous_m=contiguous_m,
            N=model_dim,
            K=inter_dim,
            tile_m=tile_m2,
            tile_n=tile_n2,
            tile_k=tile_k2,
            m_warp=m_warp2,
            n_warp=n_warp2,
            out_is_f16=out_is_f16,
            a_is_fp4=_a_is_fp4,
            stage1_act=0,
            **sh2,
            bias=_b2,
            num_buffers=num_buffers2,
            persistent_workers=persistent_workers2,
            cluster_m=cluster_m2,
            cluster_n=cluster_n2,
            waves_per_tensor_tdm=waves_per_tensor_tdm2,
            next_stage_prefetch=next_stage_prefetch,
            tdm_as_in_prologue=tdm_as_in_prologue,
            tdm_b_th=tdm_b_th,
            lds_soa_load_interleave=lds_soa_load_interleave,
            rolled_drain=rolled_drain,
            **_ep_gemm2_kwargs,
        )

    if kernel_bench_callable is not None:
        kernel_bench_callable.append(
            (
                "quant_a1",
                functools.partial(
                    flydsl_moe_fused_quant_preshuffle,
                    hidden_states.reshape(1, token_num, _src_width),
                    1,
                    contiguous_m,
                    wmma_rep=wmma_rep,
                    quant_mode=_quant_mode,
                    masked_m=None,
                    topids_to_rows=topids_to_rows,
                    source_topk=topk,
                    num_valid_routes=_ep_nvr,
                    prequantized_scale=src_a1_scale if _prequantized else None,
                    out_payload=a1_payload,
                    out_scale=a1_scale,
                    row_major_scale=_row_major_a1,
                ),
            )
        )
        if not _fuse_quant:
            kernel_bench_callable.append(
                (
                    "quant_a2",
                    functools.partial(
                        flydsl_moe_fused_quant_preshuffle,
                        y,
                        1,
                        contiguous_m,
                        wmma_rep=wmma_rep2,
                        quant_mode=_quant_mode,
                        masked_m=None,
                        topids_to_rows=None,
                        out_payload=a2_payload,
                        out_scale=a2_scale,
                    ),
                )
            )
        if _fuse_quant:
            kernel_bench_callable.append(
                (
                    "gemm1",
                    functools.partial(
                        flydsl_grouped_gemm_a8w4_masked,
                        a2_payload.view(torch.uint8),
                        a1_payload,
                        w1_u8,
                        a1_scale,
                        w1s_i32,
                        psum,
                        n_experts=E,
                        contiguous_m=contiguous_m,
                        N=two_inter,
                        K=model_dim,
                        tile_m=tile_m,
                        tile_n=tile_n,
                        tile_k=tile_k,
                        m_warp=m_warp,
                        n_warp=n_warp,
                        out_is_f16=out_is_f16,
                        a_is_fp4=_a_is_fp4,
                        stage1_act=stage1_act,
                        **sh1,
                        bias=_b1,
                        swiglu_limit=sl,
                        num_buffers=num_buffers,
                        stage1_quant_out=1,
                        quant_scale=a2_scale,
                        quant_wmma_rep=wmma_rep2,
                        persistent_workers=persistent_workers,
                        cluster_m=cluster_m,
                        cluster_n=cluster_n,
                        waves_per_tensor_tdm=waves_per_tensor_tdm,
                        next_stage_prefetch=next_stage_prefetch,
                        tdm_as_in_prologue=tdm_as_in_prologue,
                        tdm_b_th=tdm_b_th,
                        lds_soa_load_interleave=lds_soa_load_interleave,
                        row_major_ascale=_row_major_ascale,
                        rolled_drain=rolled_drain,
                        **_situ_kw,
                    ),
                )
            )
        else:
            kernel_bench_callable.append(
                (
                    "gemm1",
                    functools.partial(
                        flydsl_grouped_gemm_a8w4_masked,
                        y,
                        a1_payload,
                        w1_u8,
                        a1_scale,
                        w1s_i32,
                        psum,
                        n_experts=E,
                        contiguous_m=contiguous_m,
                        N=two_inter,
                        K=model_dim,
                        tile_m=tile_m,
                        tile_n=tile_n,
                        tile_k=tile_k,
                        m_warp=m_warp,
                        n_warp=n_warp,
                        out_is_f16=out_is_f16,
                        a_is_fp4=_a_is_fp4,
                        stage1_act=stage1_act,
                        **sh1,
                        bias=_b1,
                        swiglu_limit=sl,
                        num_buffers=num_buffers,
                        persistent_workers=persistent_workers,
                        cluster_m=cluster_m,
                        cluster_n=cluster_n,
                        waves_per_tensor_tdm=waves_per_tensor_tdm,
                        next_stage_prefetch=next_stage_prefetch,
                        tdm_as_in_prologue=tdm_as_in_prologue,
                        tdm_b_th=tdm_b_th,
                        lds_soa_load_interleave=lds_soa_load_interleave,
                        row_major_ascale=_row_major_ascale,
                        rolled_drain=rolled_drain,
                        **_situ_kw,
                    ),
                )
            )
        kernel_bench_callable.append(
            (
                "gemm2",
                functools.partial(
                    flydsl_grouped_gemm_a8w4_masked,
                    grouped_out,
                    a2_payload,
                    w2_u8,
                    a2_scale,
                    w2s_i32,
                    psum,
                    n_experts=E,
                    contiguous_m=contiguous_m,
                    N=model_dim,
                    K=inter_dim,
                    tile_m=tile_m2,
                    tile_n=tile_n2,
                    tile_k=tile_k2,
                    m_warp=m_warp2,
                    n_warp=n_warp2,
                    out_is_f16=out_is_f16,
                    a_is_fp4=_a_is_fp4,
                    stage1_act=0,
                    **sh2,
                    bias=_b2,
                    num_buffers=num_buffers2,
                    persistent_workers=persistent_workers2,
                    cluster_m=cluster_m2,
                    cluster_n=cluster_n2,
                    waves_per_tensor_tdm=waves_per_tensor_tdm2,
                    next_stage_prefetch=next_stage_prefetch,
                    tdm_as_in_prologue=tdm_as_in_prologue,
                    tdm_b_th=tdm_b_th,
                    lds_soa_load_interleave=lds_soa_load_interleave,
                    rolled_drain=rolled_drain,
                ),
            )
        )

    if enable_ep_scatter:
        # GEMM2 already P2P-wrote every route-weighted result into the peers'
        # combine buffers, so this only satisfies the custom-op's return contract;
        # MegaMoE ignores its contents and consumes comb_inp instead.
        return torch.empty((token_num, model_dim), dtype=dtype, device=device)

    moe_out = torch.empty((token_num, model_dim), dtype=dtype, device=device)
    if _is_ep:
        # Route kernel already produced gather weights (dropped routes zeroed);
        # the dead-tail (tokens >= total_recv) is skipped via num_valid_tokens, and
        # non-local routes read through a zero-sized descriptor (DROPPED_ROUTE_ROW),
        # so a token whose every route is remote reduces to zeros.
        gather_w = _gather_w_buf
    else:
        gather_w = (
            torch.ones((token_num, topk), dtype=topk_weight.dtype, device=device)
            if doweight_stage1
            else topk_weight.contiguous()
        )
    _defer = _take_gather_defer_request() if allow_gather_defer else None
    if _defer is not None and grouped_out.dim() == 3 and topids_to_rows is not None:
        # The caller reduces the routed rows itself (its fused gather + tail
        # norm), from exactly what the reduce below would read.
        _defer.grouped = grouped_out.view(-1, model_dim)
        _defer.route_rows = topids_to_rows
        _defer.weights = gather_w
        _defer.num_valid_tokens = _ep_nvt
        _defer.placeholder = moe_out
        return moe_out
    flydsl_moe_gather_reduce(
        grouped_out,
        topids_to_rows,
        gather_w,
        out=moe_out,
        # EP's dead tail and TP's pad rows alike; None when no count was given.
        num_valid_tokens=_ep_nvt,
    )
    return moe_out


def fhmoe_shared_weights(
    w1: torch.Tensor,
    shared_w1: torch.Tensor,
    shared_w2: torch.Tensor,
    shared_w1_scale: torch.Tensor,
    shared_w2_scale: torch.Tensor,
    shared_expert_id: int,
    clamp_shared: bool = True,
):
    """Check the gfx1250 FHMoE shared expert and return its grouped-GEMM operands.

    The shared expert is expert ``E - 1``: a dummy row of the routed weights,
    which the grouped GEMMs never read. Each token routes to it, with the shared
    expert gate as its top-k weight. Its weights are fp8 e4m3 in the routed
    weight layout: ``shared_w1`` [1, 2*I, D] is
    ``moe_shuffle_weight(raw, experts_cnt=1, is_guinterleave=True, gate_up=True)``
    and ``shared_w2`` [1, D, I] is ``moe_shuffle_weight(raw, experts_cnt=1)``.
    The scales are e8m0 per 32 along K in the routed scale layout:
    ``moe_shuffle_scale(raw, experts_cnt=1, is_guinterleave=True, gate_up=True)``
    for w1 and ``moe_shuffle_scale(raw, experts_cnt=1)`` for w2.

    Returns (w1 bytes [2*I, D], w2 bytes [D, I], w1 scales, w2 scales).
    """
    from aiter import dtypes

    tensors = (shared_w1, shared_w2, shared_w1_scale, shared_w2_scale)
    if any(t is None for t in tensors):
        raise ValueError("FHMoE needs shared_w1, shared_w2 and both scales")
    experts = w1.shape[0]
    if shared_expert_id != experts - 1:
        raise ValueError(
            f"FHMoE needs shared_expert_id == E - 1 = {experts - 1}, "
            f"got {shared_expert_id}"
        )
    if not clamp_shared:
        raise NotImplementedError("gfx1250 FHMoE has no unclamped shared SiLU")
    if shared_w1.dtype != dtypes.fp8 or shared_w2.dtype != dtypes.fp8:
        raise ValueError(f"FHMoE shared weights must be {dtypes.fp8}")
    two_inter, model_dim = shared_w1.shape[-2:]
    model_dim2, inter = shared_w2.shape[-2:]
    if two_inter != 2 * inter or model_dim != model_dim2:
        raise ValueError(
            f"FHMoE shared weights: w1 {tuple(shared_w1.shape)} does not match "
            f"w2 {tuple(shared_w2.shape)}"
        )
    for name, t, rows, k in (
        ("shared_w1_scale", shared_w1_scale, two_inter, model_dim),
        ("shared_w2_scale", shared_w2_scale, model_dim, inter),
    ):
        if t.numel() * t.element_size() != rows * (k // 32):
            raise ValueError(f"{name}: {rows * (k // 32)} e8m0 bytes expected")
    return (
        shared_w1.view(torch.uint8).reshape(two_inter, model_dim),
        shared_w2.view(torch.uint8).reshape(model_dim, inter),
        shared_w1_scale.reshape(-1).view(torch.int32),
        shared_w2_scale.reshape(-1).view(torch.int32),
    )


def grouped_gemm_gfx1250_a8w4(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    E: int,
    model_dim: int,
    inter_dim: int,
    dtype: torch.dtype,
    activation: ActivationType,
    quant_type: QuantType,
    q_dtype_a,
    q_dtype_w,
    isG1U1: bool,
    doweight_stage1: bool,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    expert_mask: torch.Tensor | None,
    hidden_pad: int,
    intermediate_pad: int,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    swiglu_limit: float | None = None,
    num_local_tokens: torch.Tensor | None = None,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    stage2_scatter: Stage2ScatterContext | None = None,
    a1_scale: torch.Tensor | None = None,
    num_valid_routes: torch.Tensor | None = None,
    allow_gather_defer: bool = True,
    shared=None,
):
    """Grouped a8w4/a4w4 MoE on the TDM batched GEMM (gfx1250).

    ``shared``: the FHMoE shared expert, from ``fhmoe_shared_weights``.

    ``w1`` MUST be GUGU: gate/up row-interleaved ([g0,u0,g1,u1,...]), i.e. what
    ``moe_shuffle_weight(..., is_guinterleave=True, gate_up=True)`` produces.
    The TDM kernel reads that layout unconditionally -- passing GGUU (separated
    gate/up) weights is not detected and yields wrong results.

    Returns ``None`` when the shape/dtype/arch is not served here, so the caller
    can fall back to the generic MoE.
    """

    # Read once per call: the "inputs" message below formats every argument, so
    # building it eagerly cost host time on every layer even with debug off.
    _dbg_on = os.environ.get("AITER_GROUPED_DEBUG", "0") not in (
        "",
        "0",
        "false",
        "False",
    )

    def _grouped_dbg(msg: str, stacklevel: int = 1):
        if _dbg_on:
            import inspect

            frame = inspect.stack()[stacklevel]
            print(
                f"[grouped-gemm-debug] {frame.filename}:{frame.lineno} {msg}",
                flush=True,
            )

    def _fmt(v):
        if isinstance(v, torch.Tensor):
            return f"Tensor(shape={tuple(v.shape)}, dtype={v.dtype})"
        return repr(v)

    if _dbg_on:
        _grouped_dbg(
            "inputs: "
            + ", ".join(
                f"{k}={_fmt(v)}"
                for k, v in [
                    ("hidden_states", hidden_states),
                    ("w1", w1),
                    ("w2", w2),
                    ("topk_weight", topk_weight),
                    ("topk_ids", topk_ids),
                    ("E", E),
                    ("model_dim", model_dim),
                    ("inter_dim", inter_dim),
                    ("dtype", dtype),
                    ("activation", activation),
                    ("quant_type", quant_type),
                    ("q_dtype_a", q_dtype_a),
                    ("q_dtype_w", q_dtype_w),
                    ("isG1U1", isG1U1),
                    ("doweight_stage1", doweight_stage1),
                    ("w1_scale", w1_scale),
                    ("w2_scale", w2_scale),
                    ("expert_mask", expert_mask),
                    ("hidden_pad", hidden_pad),
                    ("intermediate_pad", intermediate_pad),
                    ("bias1", bias1),
                    ("bias2", bias2),
                ]
            )
        )
    _grouped_dbg("enter grouped helper")
    # Main opt-in plus legacy kill switch.
    if not _use_grouped_gemm_enabled():
        _grouped_dbg("AITER_USE_GROUPED_GEMM not enabled; skip grouped mode")
        return None
    if os.environ.get("AITER_DISABLE_GROUPED_A8W4", "0") == "1":
        _grouped_dbg("AITER_DISABLE_GROUPED_A8W4 enabled; skip grouped mode")
        return None
    _is_ep = expert_mask is not None
    if _is_ep and _dbg_on:
        _grouped_dbg(f"EP enabled: expert_mask numel={expert_mask.numel()}, E={E}")
    if hidden_pad != 0 or intermediate_pad != 0:
        hidden_pad = 0
        intermediate_pad = 0
        _grouped_dbg("haspad")
        # return None
    if not isG1U1 or quant_type != QuantType.per_1x32:
        _grouped_dbg("not g1u1 or not 1x32")
        return None
    if activation not in (
        ActivationType.Silu,
        ActivationType.Swiglu,
        ActivationType.Situv2,
    ):
        _grouped_dbg("unsupported activation")
        return None
    # mxfp4 weights arrive as fp4x2 or as the uint8 view of the same bytes --
    # ATOM's loader keeps them uint8, and MegaMoE accepts both. Requiring the
    # packed dtype on the a4w4 arm alone silently routed a4w4-with-uint8-weights
    # to the 2-stage fallback.
    w_is_mxfp4 = q_dtype_w == dtypes.fp4x2 or w1.dtype == torch.uint8
    is_grouped_a4w4 = q_dtype_a == dtypes.fp4x2 and w_is_mxfp4
    is_grouped_a8w4 = q_dtype_a == dtypes.fp8 and w_is_mxfp4
    if not (is_grouped_a4w4 or is_grouped_a8w4):
        return None
    data_format = "fp4" if is_grouped_a4w4 else "a8w4"
    q_dtype_w_key = dtypes.fp4x2 if w_is_mxfp4 else q_dtype_w
    if _dbg_on:
        _grouped_dbg(f"eligible data_format={data_format}")
    if w1_scale is None or w2_scale is None:
        return None
    _gfx_env = ";".join(
        str(os.environ.get(k, "")).lower()
        for k in ("GPU_ARCHS", "TARGET_ARCH", "AITER_GPU_ARCHS")
    )
    _force_gfx1250 = os.environ.get("AITER_FORCE_GFX1250", "0") in _TRUTHY_ENV
    if get_gfx() != "gfx1250" and "gfx1250" not in _gfx_env and not _force_gfx1250:
        return None

    device = hidden_states.device
    token_num, topk = topk_ids.shape
    _cctx = _flydsl_dispatch_context()
    _csv_tokens = token_num
    if _cctx is not None and getattr(_cctx, "compact_layout", False):
        # Dummy topk_ids are (1, topk) so fused_moe does not treat compact_cap
        # as the token count. CSV still keys off the recv-token bucket -- this
        # step's, when the caller bounded it. Keying off the arena capacity
        # instead ran every decode step on the tile tuned for a full prefill
        # arena, which is also the tile the compact plan then pads to.
        _csv_tokens = int(getattr(_cctx, "compact_recv_bound", 0) or 0) or (
            int(_cctx.max_tokens_per_rank) * int(_cctx.world_size)
        )
    if token_num == 0:
        # No tokens to compute (common in EP when a rank receives 0 dispatched
        # tokens). The grouped route/GEMM kernels would launch with a zero-sized
        # grid -> hipErrorInvalidValue, so short-circuit to an empty output.
        return torch.zeros((0, model_dim), dtype=dtype, device=device)
    # Defaults for the tile knobs the TDM path reads; the CSV row overrides them.
    tile_m = 64
    n_warp = 4
    num_buffers = 2
    cfg_row = _find_grouped_config(
        token_num=_get_padded_m(_csv_tokens),
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=E,
        # In EP each rank only holds a subset of experts, so the caller-visible
        # topk is not a stable tuning key; use -1 to match EP-agnostic CSV rows.
        topk=(-1 if _is_ep else topk),
        activation=activation,
        dtype=dtype,
        q_dtype_a=q_dtype_a,
        q_dtype_w=q_dtype_w_key,
        quant_type=quant_type,
        ep_fused=stage2_scatter is not None,
    )
    if cfg_row is not None:
        tile_m = _as_int(cfg_row.get("tile_m"), tile_m)
        n_warp = _as_int(cfg_row.get("n_warp"), n_warp)
        num_buffers = _as_int(cfg_row.get("num_buffers"), num_buffers)
        if _dbg_on:
            _grouped_dbg(f"using grouped CSV config: {cfg_row}")
    else:
        logger.info(
            "no grouped CSV config matched (token=%d model_dim=%d inter_dim=%d "
            "experts=%d topk=%d act=%s dtype=%s q_dtype_a=%s q_dtype_w=%s "
            "quant_type=%s); using defaults tile_m=%d n_warp=%d "
            "num_buffers=%d",
            _get_padded_m(_csv_tokens),
            model_dim,
            inter_dim,
            E,
            topk,
            activation,
            dtype,
            q_dtype_a,
            q_dtype_w_key,
            quant_type,
            tile_m,
            n_warp,
            num_buffers,
        )
    # TDM batched kernel dispatch. EP (expert_mask) goes through the same TDM
    # GEMM; its route/quant/gather wiring lives in _grouped_a8w4_tdm_moe.
    # doweight_stage1 is not supported with EP here (the route kernel owns the
    # gather weights), so those calls return None for the generic fallback.
    if expert_mask is None or not doweight_stage1:
        _tdm_kw = {}
        if cfg_row is not None:
            _tdm_kw["tile_m"] = _as_int(cfg_row.get("tile_m"), tile_m)
            _tdm_kw["tile_n"] = _as_int(cfg_row.get("tile_n"), int(n_warp) * 64)
            _tdm_kw["tile_k"] = _as_int(cfg_row.get("tile_k"), 128)
            _tdm_kw["m_warp"] = _as_int(cfg_row.get("m_warp"), 1)
            _tdm_kw["n_warp"] = _as_int(cfg_row.get("n_warp"), n_warp)
            _tdm_kw["num_buffers"] = _as_int(cfg_row.get("num_buffers"), num_buffers)
            _tdm_kw["tile_m2"] = _as_int(cfg_row.get("tile_m2"), _tdm_kw["tile_m"])
            _tdm_kw["tile_n2"] = _as_int(cfg_row.get("tile_n2"), _tdm_kw["tile_n"])
            _tdm_kw["tile_k2"] = _as_int(cfg_row.get("tile_k2"), _tdm_kw["tile_k"])
            _tdm_kw["m_warp2"] = _as_int(cfg_row.get("m_warp2"), _tdm_kw["m_warp"])
            _tdm_kw["n_warp2"] = _as_int(cfg_row.get("n_warp2"), _tdm_kw["n_warp"])
            _tdm_kw["num_buffers2"] = _as_int(
                cfg_row.get("num_buffer_stage2"), _tdm_kw["num_buffers"]
            )
            _tdm_kw["cluster_m"] = _as_int(cfg_row.get("cluster_m"), -1)
            _tdm_kw["cluster_n"] = _as_int(cfg_row.get("cluster_n"), -1)
            _tdm_kw["cluster_m2"] = _as_int(cfg_row.get("cluster_m2"), -1)
            _tdm_kw["cluster_n2"] = _as_int(
                cfg_row.get("cluster_n2"), _tdm_kw["cluster_n"]
            )
            _tdm_kw["waves_per_tensor_tdm"] = _as_int(
                cfg_row.get("waves_per_tensor_tdm"), -1
            )
            _tdm_kw["waves_per_tensor_tdm2"] = _as_int(
                cfg_row.get("waves_per_tensor_tdm2"),
                _tdm_kw["waves_per_tensor_tdm"],
            )
            _tdm_kw["next_stage_prefetch"] = _as_int(
                cfg_row.get("next_stage_prefetch"), 0
            )
            _tdm_kw["tdm_as_in_prologue"] = _as_int(
                cfg_row.get("tdm_as_in_prologue"), 0
            )
            _tdm_kw["tdm_b_th"] = _as_int(cfg_row.get("tdm_b_th"), 0)
            _tdm_kw["lds_soa_load_interleave"] = _as_int(
                cfg_row.get("lds_soa_load_interleave"), 0
            )
            _tdm_kw["rolled_drain"] = _as_int(cfg_row.get("rolled_drain"), 0)
            # GEMM1 always has a local epilogue; stage2_scatter only changes
            # GEMM2, so it does not restrict GEMM1's persistent scheduler.
            _tdm_kw["persistent_workers"] = _as_int(
                cfg_row.get("persistent_workers"), 0
            )
            # The persistent GEMM2 scheduler supports an ordinary EP scatter,
            # but quantized scatter requires the nonpersistent grid.
            if stage2_scatter is None or not stage2_scatter.combine_quant_bits:
                _tdm_kw["persistent_workers2"] = _as_int(
                    cfg_row.get("persistent_workers2"), 0
                )

        # Opt-in (default off, 100% bitwise): tuned A8W4 decode tiles for Qwen3.6 (H=2048, I=512, E=256)
        # at M=24..96 (Stage-2 tn256/w4/b2 saves -28..-39 us/step; Stage-1 tn256/tk256/w4/b2 at M>56 saves -14 us/step).
        if (
            os.environ.get("AITER_MOE_A8W4_S2_OPT", "0") == "1"
            and data_format != "fp4"
            and expert_mask is None
            and stage2_scatter is None
            and model_dim == 2048
            and inter_dim == 512
            and E == 256
            and 24 <= token_num <= 160
        ):
            _tdm_kw["tile_m"] = 16
            _tdm_kw["tile_m2"] = 16
            _tdm_kw["tile_n2"] = 256
            _tdm_kw["tile_k2"] = 128
            _tdm_kw["m_warp2"] = 1
            _tdm_kw["n_warp2"] = 4
            _tdm_kw["num_buffers2"] = 2
            if token_num > 56:
                _tdm_kw["tile_n"] = 256
                _tdm_kw["tile_k"] = 256
                _tdm_kw["m_warp"] = 1
                _tdm_kw["n_warp"] = 4
                _tdm_kw["num_buffers"] = 2

        # Env overrides for tuning (present-check so any set value wins over CSV /
        # defaults). Stage2 (*2) falls back to the stage1 value when unset. Set
        # AITER_TDM_TILE_M / _TILE_N / _TILE_K / _NUM_BUFFERS (+ *_M2/_N2/_K2/
        # _NUM_BUFFERS2) to sweep the felix TDM batched GEMM tiles, and
        # AITER_TDM_M_WARP / _N_WARP (+ *_M_WARP2/_N_WARP2) to sweep the wave grid.
        def _tdm_env(name):
            v = os.environ.get(name)
            return int(v) if (v is not None and v != "") else None

        _ov_m = _tdm_env("AITER_TDM_TILE_M")
        _ov_n = _tdm_env("AITER_TDM_TILE_N")
        _ov_k = _tdm_env("AITER_TDM_TILE_K")
        _ov_nb = _tdm_env("AITER_TDM_NUM_BUFFERS")
        _ov_m2 = _tdm_env("AITER_TDM_TILE_M2")
        _ov_n2 = _tdm_env("AITER_TDM_TILE_N2")
        _ov_k2 = _tdm_env("AITER_TDM_TILE_K2")
        _ov_nb2 = _tdm_env("AITER_TDM_NUM_BUFFERS2")
        if any(
            v is not None
            for v in (_ov_m, _ov_n, _ov_k, _ov_nb, _ov_m2, _ov_n2, _ov_k2, _ov_nb2)
        ):
            _base_m = _ov_m if _ov_m is not None else _tdm_kw.get("tile_m", tile_m)
            _base_n = (
                _ov_n if _ov_n is not None else _tdm_kw.get("tile_n", int(n_warp) * 64)
            )
            _base_k = _ov_k if _ov_k is not None else _tdm_kw.get("tile_k", 128)
            _base_nb = (
                _ov_nb
                if _ov_nb is not None
                else _tdm_kw.get("num_buffers", num_buffers)
            )
            _tdm_kw["tile_m"] = _base_m
            _tdm_kw["tile_n"] = _base_n
            _tdm_kw["tile_k"] = _base_k
            _tdm_kw["num_buffers"] = _base_nb
            # Stage2 ties to the (possibly overridden) stage1 base unless its own
            # *_M2/_N2/_K2/_NUM_BUFFERS2 override is set. This intentionally
            # discards any CSV stage2 value so an env sweep stays self-consistent.
            _tdm_kw["tile_m2"] = _ov_m2 if _ov_m2 is not None else _base_m
            _tdm_kw["tile_n2"] = _ov_n2 if _ov_n2 is not None else _base_n
            _tdm_kw["tile_k2"] = _ov_k2 if _ov_k2 is not None else _base_k
            _tdm_kw["num_buffers2"] = _ov_nb2 if _ov_nb2 is not None else _base_nb

        # Wave grid overrides, same stage1 -> stage2 fallback as the tiles above.
        _ov_mw = _tdm_env("AITER_TDM_M_WARP")
        _ov_nw = _tdm_env("AITER_TDM_N_WARP")
        _ov_mw2 = _tdm_env("AITER_TDM_M_WARP2")
        _ov_nw2 = _tdm_env("AITER_TDM_N_WARP2")
        if any(v is not None for v in (_ov_mw, _ov_nw, _ov_mw2, _ov_nw2)):
            _base_mw = _ov_mw if _ov_mw is not None else _tdm_kw.get("m_warp", 1)
            _base_nw = _ov_nw if _ov_nw is not None else _tdm_kw.get("n_warp", n_warp)
            _tdm_kw["m_warp"] = _base_mw
            _tdm_kw["n_warp"] = _base_nw
            _tdm_kw["m_warp2"] = _ov_mw2 if _ov_mw2 is not None else _base_mw
            _tdm_kw["n_warp2"] = _ov_nw2 if _ov_nw2 is not None else _base_nw
        # AITER_MOE_GATHER_CFG (see moe_gather_cfg): MoE1's tiles when it
        # gathers A (AITER_MOE_GATHER_A), per token-count bucket; MoE2 keeps
        # its own.
        _gspec = (
            moe_gather_cfg(int(token_num), "fp4" if data_format == "fp4" else "fp8")
            if (
                moe_gather_a()
                # A/B of a tile config without the gather (benchmarks).
                or os.environ.get("AITER_MOE_GEMM1_CFG_ANY", "0") == "1"
            )
            else None
        )
        if _gspec == "off":
            _tdm_kw["moe_gather"] = False
        elif _gspec is not None:
            _gcfg, _gsp = _gspec
            if _gsp is not None:
                _tdm_kw["gather_scale_prologue"] = _gsp
            _s1 = {
                "tile_m": _tdm_kw.get("tile_m", tile_m),
                "tile_n": _tdm_kw.get("tile_n", int(n_warp) * 64),
                "tile_k": _tdm_kw.get("tile_k", 128),
                "m_warp": _tdm_kw.get("m_warp", 1),
                "n_warp": _tdm_kw.get("n_warp", n_warp),
                "num_buffers": _tdm_kw.get("num_buffers", num_buffers),
            }
            # MoE2 keeps the tiles it had (its own, or MoE1's before this).
            for _k1 in _s1:
                _k2 = _k1 + "2"
                if _tdm_kw.get(_k2) is None:
                    _tdm_kw[_k2] = _s1[_k1]
            for _k1, _v in zip(_s1, _gcfg):
                _tdm_kw[_k1] = _v
        return _grouped_a8w4_tdm_moe(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            E=E,
            model_dim=model_dim,
            inter_dim=inter_dim,
            dtype=dtype,
            activation=activation,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            bias1=bias1,
            bias2=bias2,
            swiglu_limit=swiglu_limit,
            doweight_stage1=doweight_stage1,
            data_format=data_format,
            expert_mask=expert_mask,
            num_local_tokens=num_local_tokens,
            num_valid_routes=num_valid_routes,
            stage2_scatter=stage2_scatter,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            a1_scale=a1_scale,
            allow_gather_defer=allow_gather_defer,
            shared=shared,
            **_tdm_kw,
        )

    # Only the TDM grouped path is kept; the previous non-TDM grouped
    # GEMM (gemm_mxscale_gfx1250 / moe_grouped_gemm_mxscale_gfx1250) was
    # removed. Anything the TDM path cannot serve falls back to the caller's
    # generic MoE via None.
    # TODO(aot): AOT has no coverage for the TDM batched GEMM
    # (batched_gemm_mxfp4); grouped kernels are JIT-compiled at first use
    # until that is added back.
    if shared is not None:
        raise NotImplementedError("FHMoE needs the grouped TDM MoE path")
    return None


# --- Functions moved from moe_kernels.py for grouped gemm ---
@functools.cache
@fast_jit_result
def _get_compiled_gather_reduce(
    model_dim: int,
    topk: int,
    out_dtype: str,
    split_k: int = 1,
    vec_dwords: int = 2,
    w_dtype: str = "f32",
):
    """Compile and cache the one-pass MoE gather-reduce kernel."""
    from aiter.ops.flydsl.kernels.moe_gather_reduce import (
        build_moe_gather_reduce_module,
    )

    return build_moe_gather_reduce_module(
        model_dim, topk, out_dtype, split_k, vec_dwords, w_dtype
    )


def _choose_gather_reduce_vec(token_num: int, model_dim: int) -> int:
    """Prefer CTA parallelism first; use wider vec only once CTA count is ample."""
    out_dwords = int(model_dim) // 2
    n_iters_v4 = (out_dwords + 256 * 4 - 1) // (256 * 4)
    return 4 if int(token_num) * n_iters_v4 >= 256 else 2


@functools.cache
@fast_jit_result
def _get_compiled_route_maps():
    """Compile and cache the atomic route -> grouped-row map kernel."""
    from aiter.ops.flydsl.kernels.moe_route_maps import build_moe_route_maps_module

    return build_moe_route_maps_module()


@functools.cache
@fast_jit_result
def _get_compiled_contiguous_psum():
    """Compile and cache the contiguous M-tile prefix-sum kernel."""
    from aiter.ops.flydsl.kernels.moe_contiguous_psum import (
        build_moe_contiguous_psum_module,
    )

    return build_moe_contiguous_psum_module()


@functools.cache
@fast_jit_result
def _get_compiled_contiguous_psum_remap():
    """Compile and cache the contiguous prefix-sum + row-remap kernel."""
    from aiter.ops.flydsl.kernels.moe_contiguous_psum import (
        build_moe_contiguous_psum_remap_module,
    )

    return build_moe_contiguous_psum_remap_module()


@functools.cache
@fast_jit_result
def _get_compiled_route_psum_fused(shared_expert: int = -1, topk: int = 0):
    """Compile and cache the single-TG fused route+atomic+psum+remap kernel."""
    from aiter.ops.flydsl.kernels.moe_contiguous_psum import (
        build_moe_route_psum_fused_module,
    )

    return build_moe_route_psum_fused_module(shared_expert, topk)


# One workgroup handles every route. NUMEL is advisory -- the route sweep is
# grid-stride, so a larger count is correct but stops being worth fusing.
# EXPERTS is a hard limit, enforced below: the scan and the LDS route counter
# are both one slot per lane.
_FUSED_ROUTE_PSUM_MAX_NUMEL = 4096
_FUSED_ROUTE_PSUM_MAX_EXPERTS = 512


def fused_route_psum_remap(
    topk_ids: torch.Tensor,
    experts: int,
    max_m: int,
    tile_m: int,
    shared_expert: int = -1,
):
    """Single-launch route+atomic+psum+remap for small token counts.

    Equivalent to ``flydsl_moe_topids_to_rows`` followed by
    ``contiguous_psum_remap``, but fused into one workgroup. Returns
    (masked_m, topids_to_rows[token_num, topk], psum).
    """
    device = topk_ids.device
    token_num, topk = topk_ids.shape
    numel = token_num * topk
    experts = int(experts)
    # Unlike contiguous_psum/_remap, this kernel's scan is still single-pass:
    # its LDS route counter is one slot per expert, so widening E needs a bigger
    # allocation, not just a carry. Fail loudly rather than silently drop the
    # experts past the block, which is the bug the chunked scan fixed there.
    if experts > _FUSED_ROUTE_PSUM_MAX_EXPERTS:
        raise ValueError(
            f"fused_route_psum_remap supports at most "
            f"{_FUSED_ROUTE_PSUM_MAX_EXPERTS} experts, got {experts}; "
            f"use flydsl_moe_topids_to_rows + contiguous_psum_remap instead"
        )
    topids_to_rows = torch.empty(numel, dtype=torch.int32, device=device)
    masked_m = torch.empty(experts, dtype=torch.int32, device=device)
    starts = torch.empty(experts, dtype=torch.int32, device=device)
    psum = torch.empty(experts, dtype=torch.int32, device=device)
    launch = (
        _get_compiled_route_psum_fused()
        if shared_expert < 0
        else _get_compiled_route_psum_fused(int(shared_expert), int(topk))
    )
    launch(
        ptr_arg(topk_ids.to(torch.int32).reshape(-1)),
        ptr_arg(topids_to_rows),
        ptr_arg(masked_m),
        ptr_arg(starts),
        ptr_arg(psum),
        int(numel),
        experts,
        int(max_m),
        int(tile_m),
        stream=torch.cuda.current_stream(),
    )
    return masked_m, topids_to_rows.view(token_num, topk), psum


class _DeferredTopk:
    """A ``topk_softmax`` whose buffers the grouped MoE fills (see
    ``defer_topk_softmax``)."""

    __slots__ = (
        "gating_output",
        "num_shared",
        "num_valid_rows",
        "prepared",
        "renormalize",
        "topk_ids",
        "topk_weights",
    )

    def __init__(
        self,
        topk_weights,
        topk_ids,
        gating_output,
        renormalize,
        nvr,
        num_shared=0,
        prepared=None,
    ):
        self.topk_weights = topk_weights
        self.topk_ids = topk_ids
        self.gating_output = gating_output
        self.renormalize = renormalize
        self.num_valid_rows = nvr
        self.num_shared = num_shared
        self.prepared = prepared

    def resolve(self):
        from aiter import topk_softmax

        ids = self.topk_ids
        if self.num_shared:
            # The shared columns: ids after the routed experts, weights the
            # sigmoid of their logits (topk_softmax scores them).
            n_routed = ids.shape[1] - self.num_shared
            n_experts = self.gating_output.shape[1] - self.num_shared
            ids[:, n_routed:].copy_(
                torch.arange(
                    n_experts,
                    n_experts + self.num_shared,
                    dtype=ids.dtype,
                    device=ids.device,
                ).expand(ids.shape[0], -1)
            )
            ids = ids[:, :n_routed]
        token_expert_indices = torch.empty(
            ids.shape, dtype=ids.dtype, device=ids.device
        )
        topk_softmax(
            self.topk_weights,
            ids,
            token_expert_indices,
            self.gating_output,
            self.renormalize,
            self.num_shared,
            "sigmoid" if self.num_shared else "",
            self.num_valid_rows,
        )


_deferred_topk_state = threading.local()


def defer_topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool,
    num_valid_rows: torch.Tensor | None = None,
    num_fused_shared_experts: int = 0,
    prepared=None,
) -> None:
    """Leave ``topk_softmax(topk_weights, topk_ids, gating_output,
    renormalize, num_valid_rows=...)`` to the next ``fused_moe`` on these
    buffers.

    ``num_fused_shared_experts=1`` (FHMoE): ``gating_output`` ends in the
    shared expert's gate logit and the buffers in its column (id after the
    routed experts, weight the sigmoid of the logit), as ``topk_softmax`` with
    one fused shared expert and sigmoid scoring fills them.

    On gfx1250 the TP grouped path then computes the top-k, the routing and the
    activation quant in one launch (``fused_topk_route_quant``) when it can,
    and runs the plain top-k first when it cannot; any other path runs the
    plain top-k before it reads the buffers. Nothing may read them in between,
    and the next MoE call (or ``resolve_deferred_topk``) must follow: a
    deferral replaces the previous one only after filling its buffers.

    ``prepared`` (``((align_m, contiguous_m, wmma_rep), routed, num_valid_rows)``):
    the buffers are already filled and ``routed`` is ``fused_topk_route_quant``'s
    result for that geometry and row count (the folded router kernel); the decode path uses it in place of the
    launch when its geometry matches (else the plain top-k refills the buffers).
    """
    resolve_deferred_topk()
    if num_fused_shared_experts not in (0, 1):
        raise NotImplementedError("one fused shared expert at most")
    _deferred_topk_state.pending = _DeferredTopk(
        topk_weights,
        topk_ids,
        gating_output,
        renormalize,
        num_valid_rows,
        num_fused_shared_experts,
        prepared,
    )


def resolve_deferred_topk() -> None:
    """Fill a pending deferred top-k's buffers with the plain kernel."""
    pending = getattr(_deferred_topk_state, "pending", None)
    if pending is not None:
        _deferred_topk_state.pending = None
        pending.resolve()


def _take_deferred_topk(topk_ids: torch.Tensor, topk_weights: torch.Tensor):
    """The pending deferral if it is for these buffers (consumed), else None
    after filling any other pending one."""
    pending = getattr(_deferred_topk_state, "pending", None)
    if pending is None:
        return None
    _deferred_topk_state.pending = None
    if (
        pending.topk_ids.data_ptr() == topk_ids.data_ptr()
        and pending.topk_weights.data_ptr() == topk_weights.data_ptr()
        and pending.topk_ids.shape == topk_ids.shape
        and topk_weights.dtype == torch.float32
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    ):
        return pending
    pending.resolve()
    return None


def _same_count(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    """Whether two optional row-count tensors are the same storage."""
    if a is None or b is None:
        return a is None and b is None
    return a.data_ptr() == b.data_ptr()


class GatherReduceDeferral:
    """What the grouped MoE's gather-reduce would have read, handed to a caller
    that reduces the routed rows itself (``defer_gather_reduce``):
    ``routed[t] = sum_k weights[t, k] * grouped[route_rows[t, k]]`` for tokens
    below ``num_valid_tokens`` (a (1,) int32, or None for all), exactly as
    ``flydsl_moe_gather_reduce(grouped.view(1, *grouped.shape), route_rows,
    weights, num_valid_tokens=num_valid_tokens)`` computes it."""

    __slots__ = ("grouped", "num_valid_tokens", "placeholder", "route_rows", "weights")

    def __init__(self):
        self.placeholder = None  # the unwritten tensor the MoE call returned
        self.grouped = None
        self.route_rows = None
        self.weights = None
        self.num_valid_tokens = None

    @property
    def taken(self) -> bool:
        return self.grouped is not None


_gather_defer_state = threading.local()


class defer_gather_reduce:  # a context manager, named as one
    """Within the scope, the next gfx1250 grouped MoE that ends in its weighted
    gather-reduce (not the EP scatter epilogue, not the compact layout, no
    caller ``output``) skips that reduce: it fills the yielded ``GatherReduceDeferral`` and
    returns an unwritten [tokens, model_dim] tensor instead of the routed sum.
    A call that cannot defer leaves the deferral untaken and reduces as usual,
    so the caller checks ``.taken``. One MoE call a scope."""

    def __enter__(self) -> GatherReduceDeferral:
        self.prev = getattr(_gather_defer_state, "req", None)
        self.req = GatherReduceDeferral()
        _gather_defer_state.req = self.req
        return self.req

    def __exit__(self, *exc):
        _gather_defer_state.req = self.prev


_routing_hook_state = threading.local()


class after_routing_launched:  # a context manager, named as one
    """Call ``fn()`` once, on the host, inside the next grouped MoE call on this
    thread: after its routing / activation-quant launches, before its first
    expert GEMM. A caller forks a side stream there (e.g. the shared expert),
    so the side work overlaps the expert GEMMs. Paths that never reach the
    GEMMs leave the hook uncalled; the caller checks ``called``."""

    def __init__(self, fn):
        self.fn = fn
        self.called = False

    def _run(self):
        self.called = True
        self.fn()

    def __enter__(self):
        self.prev = getattr(_routing_hook_state, "hook", None)
        _routing_hook_state.hook = self._run
        return self

    def __exit__(self, *exc):
        _routing_hook_state.hook = self.prev


def _take_routing_hook():
    hook = getattr(_routing_hook_state, "hook", None)
    _routing_hook_state.hook = None
    return hook


def _take_gather_defer_request() -> GatherReduceDeferral | None:
    """The scope's untaken deferral, if any."""
    req = getattr(_gather_defer_state, "req", None)
    return None if req is None or req.taken else req


@functools.cache
@fast_jit_result
def _get_compiled_topk_route_quant(
    experts: int,
    topk: int,
    feat_dim: int,
    wmma_rep: int,
    align_m: int,
    quant_mode: str,
    local: bool,
    max_rows: int,
    shared: bool = False,
):
    from aiter.ops.flydsl.kernels.moe_topk_route_quant import (
        build_moe_topk_route_quant_module,
    )

    return build_moe_topk_route_quant_module(
        experts=experts,
        topk=topk,
        feat_dim=feat_dim,
        wmma_rep=wmma_rep,
        align_m=align_m,
        quant_mode=quant_mode,
        max_rows=max_rows,
        local=local,
        shared=shared,
    )


@functools.cache
def topk_route_quant_decode_max_rows() -> int:
    """Rows up to which the one-launch decode kernel serves the fused top-k /
    route / quant; larger steps take the prefill kernel. Default its
    ``MAX_ROWS``; AITER_TOPK_ROUTE_QUANT_DECODE_MAX_ROWS lowers it."""
    from aiter.ops.flydsl.kernels.moe_topk_route_quant import MAX_ROWS

    raw = os.environ.get("AITER_TOPK_ROUTE_QUANT_DECODE_MAX_ROWS", "")
    return min(MAX_ROWS, int(raw)) if raw.strip() else MAX_ROWS


def fused_topk_route_quant_supported(
    gating_output: torch.Tensor,
    hidden_states: torch.Tensor,
    topk: int,
    renormalize: bool,
    shared: bool = False,
) -> bool:
    """Whether ``fused_topk_route_quant`` serves this call (gfx1250, bf16, 256
    routed experts, renormalized top-k, at most
    ``topk_route_quant_decode_max_rows()`` rows; ``shared``: the logits end in
    one shared expert's gate column)."""
    MAX_ROWS = topk_route_quant_decode_max_rows()

    return (
        renormalize
        and 1 <= topk <= 16
        and gating_output.dim() == 2
        and gating_output.shape[1] == 256 + int(shared)
        and gating_output.dtype == torch.bfloat16
        and gating_output.stride(1) == 1
        and hidden_states.dim() == 2
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and 0 < hidden_states.shape[0] <= MAX_ROWS
        and gating_output.shape[0] == hidden_states.shape[0]
        and hidden_states.shape[1] % 256 == 0
        and get_gfx() == "gfx1250"
    )


# (token_num, feat_dim, topk) -> (align_m, contiguous_m, wmma_rep) of the grouped MoE's
# decode fp4 calls, recorded by fused_topk_route_quant: what a router kernel that computes
# the routing itself (fused_gemm_a16w16_router_shared_expert_topk) must produce.
_TOPK_ROUTE_QUANT_GEOMETRY: dict = {}


def topk_route_quant_decode_geometry(
    token_num: int, feat_dim: int, topk: int, quant_mode: str = "fp4"
):
    """``(align_m, contiguous_m, wmma_rep)`` of this row count's decode call in
    ``quant_mode`` ("fp4" or "fp8"), once an unfused call has run (e.g. the
    warmup), else None."""
    return _TOPK_ROUTE_QUANT_GEOMETRY.get(
        (int(token_num), int(feat_dim), int(topk), quant_mode)
    )


def fused_topk_route_quant(
    gating_output: torch.Tensor,
    hidden_states: torch.Tensor,
    topk: int,
    *,
    align_m: int,
    contiguous_m: int,
    wmma_rep: int,
    quant_mode: str = "fp4",
    num_valid_rows: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    shared: bool = False,
):
    """One launch for ``topk_softmax(renormalize)`` + ``fused_route_psum_remap``
    + ``flydsl_moe_fused_quant_preshuffle(topids_to_rows=...)`` at small M.

    ``shared`` (FHMoE): ``gating_output`` ends in one shared expert's gate
    column and ``topk`` counts the routed experts only. The outputs get the
    shared route last (id and weight as ``topk_softmax`` with one sigmoid-scored
    shared expert writes them), its grouped rows in token order after the
    routed experts, its ``masked_m`` / ``psum`` entry last and no quant.

    ``gating_output`` is (M, 256) bf16 with unit column stride (any row stride,
    e.g. the routed columns of a router GEMM that also emits a shared-expert
    gate column). ``num_valid_rows`` as for ``topk_softmax``: rows at or past it
    get ids -1 / weights 0, claim no grouped row and are not quantized.

    Returns (topk_weights, topk_ids, masked_m, topids_to_rows, psum, payload,
    scale), in the layouts the split path produces.
    """
    device = hidden_states.device
    token_num, feat_dim = hidden_states.shape
    experts = int(gating_output.shape[1]) - int(shared)
    n_out = int(topk) + int(shared)
    if not shared:
        _TOPK_ROUTE_QUANT_GEOMETRY.setdefault(
            (int(token_num), int(feat_dim), int(topk), quant_mode),
            (int(align_m), int(contiguous_m), int(wmma_rep)),
        )
    if topk_weights is None:
        topk_weights = torch.empty(
            (token_num, n_out), dtype=torch.float32, device=device
        )
    if topk_ids is None:
        topk_ids = torch.empty((token_num, n_out), dtype=torch.int32, device=device)
    topids_to_rows = torch.empty(token_num * n_out, dtype=torch.int32, device=device)
    masked_m = torch.empty(experts + int(shared), dtype=torch.int32, device=device)
    psum = torch.empty(experts + int(shared), dtype=torch.int32, device=device)
    payload_bytes = feat_dim if quant_mode == "fp8" else feat_dim // 2
    payload = torch.empty(
        (1, contiguous_m, payload_bytes), dtype=torch.uint8, device=device
    )
    scale = torch.empty(
        (1, contiguous_m // wmma_rep, (feat_dim // 32) * wmma_rep),
        dtype=torch.uint8,
        device=device,
    )
    if num_valid_rows is None:
        nvr = torch.empty(0, dtype=torch.int32, device=device)
    else:
        nvr = num_valid_rows.reshape(-1)[:1].to(dtype=torch.int32)
    from aiter.ops.flydsl.kernels.moe_topk_route_quant import (
        CLUSTER,
        LOCAL_MAX_ROWS,
        topk_route_quant_max_rows,
        topk_route_quant_tokens_per_block,
    )

    tpb = topk_route_quant_tokens_per_block(feat_dim, quant_mode)
    local = token_num <= LOCAL_MAX_ROWS
    if local:
        grid = -(-token_num // tpb)
        exchange = torch.empty(0, dtype=torch.int32, device=device)
        scale_exchange = exchange
    else:
        # The payload clusters, then the scale cluster.
        clusters = -(-token_num // (CLUSTER * tpb)) + 1
        grid = clusters * CLUSTER
        # Clusters past the first publish their ids here (the first uses
        # topk_ids); only a cluster's own workgroups ever read its row.
        exchange = torch.empty(
            (clusters - 1, token_num * n_out), dtype=torch.int32, device=device
        )
        # The scale cluster's per-token e8m0 rows (a dword per 4 MX blocks).
        scale_exchange = torch.empty(
            (token_num, feat_dim // 128), dtype=torch.int32, device=device
        )
    launch = _get_compiled_topk_route_quant(
        experts,
        int(topk),
        int(feat_dim),
        int(wmma_rep),
        int(align_m),
        quant_mode,
        local,
        topk_route_quant_max_rows(token_num, local),
        bool(shared),
    )
    launch(
        ptr_arg(gating_output),
        ptr_arg(hidden_states),
        ptr_arg(nvr),
        ptr_arg(topk_weights),
        ptr_arg(topk_ids),
        ptr_arg(topids_to_rows),
        ptr_arg(masked_m),
        ptr_arg(psum),
        ptr_arg(payload),
        ptr_arg(scale),
        ptr_arg(exchange),
        ptr_arg(scale_exchange),
        int(token_num),
        int(gating_output.stride(0)),
        int(grid),
        stream=torch.cuda.current_stream(),
    )
    return (
        topk_weights,
        topk_ids,
        masked_m,
        topids_to_rows.view(token_num, n_out),
        psum,
        payload,
        scale,
    )


@functools.cache
@fast_jit_result
def _get_compiled_topk_route_quant_prefill(
    experts: int,
    topk: int,
    feat_dim: int,
    align_m: int,
    slots: int,
    waves: int,
    quant_mode: str,
    shared: bool = False,
    row_major_scale: bool = False,
    gather_payload: bool = False,
    tdm_store: bool = False,
):
    from aiter.ops.flydsl.kernels.moe_topk_route_quant_prefill import (
        build_moe_topk_route_quant_prefill_module,
    )

    return build_moe_topk_route_quant_prefill_module(
        experts=experts,
        topk=topk,
        feat_dim=feat_dim,
        align_m=align_m,
        slots=slots,
        waves=waves,
        quant_mode=quant_mode,
        shared=shared,
        row_major_scale=row_major_scale,
        gather_payload=gather_payload,
        tdm_store=tdm_store,
    )


@functools.cache
def moe_gather_a() -> bool:
    """AITER_MOE_GATHER_A=1: at prefill sizes (the prefill top-k / route /
    quant with row-major scales) the activation's MXFP4 rows are written once a
    token and MoE1 TDM-gathers its A rows by index, instead of reading the
    top-k copies the route/quant writes otherwise."""
    return os.environ.get("AITER_MOE_GATHER_A", "0") in _TRUTHY_ENV


def moe_gather_cfg(token_num: int, quant_mode: str = "fp4"):
    """MoE1's tile for a ``token_num``-row call from AITER_MOE_GATHER_CFG
    (``quant_mode`` "fp4") or AITER_MOE_GATHER_CFG_FP8 (``quant_mode`` "fp8",
    the a8w4 MoE: MXFP8 rows are twice as wide, so its tiles are its own; unset,
    every fp8 call keeps its CSV tile):
    None keeps the CSV tile (which gathers A when it can), ``"off"`` turns the
    gather off, otherwise ``((tile_m, tile_n, tile_k, m_warp, n_warp,
    num_buffers), scale_prologue or None)``.

    AITER_MOE_GATHER_CFG is ``entry[;entry...]``, each ``[min_tokens:]spec``
    with ``spec`` one of ``tile_m,tile_n,tile_k,m_warp,n_warp,num_buffers``
    (an optional 7th value: the gather's scale prologue 0..3, as
    AITER_TDM_GATHER_SCALE_PROLOGUE), ``csv`` or ``off``. An entry holds from
    its ``min_tokens`` up to the next larger bound; an entry without one starts
    at AITER_MOE_GATHER_CFG_MIN_TOKENS (default 2048), so the single-tile form
    ``AITER_MOE_GATHER_CFG=128,256,256,2,4,3`` keeps its meaning. Below the
    smallest bound the CSV tile runs."""
    raw = os.environ.get(
        "AITER_MOE_GATHER_CFG" if quant_mode == "fp4" else "AITER_MOE_GATHER_CFG_FP8", ""
    )
    if not raw.strip():
        return None
    entries = _parse_moe_gather_cfg(
        raw, int(os.environ.get("AITER_MOE_GATHER_CFG_MIN_TOKENS", "2048"))
    )
    spec = None
    for bound, value in entries:
        if int(token_num) < bound:
            break
        spec = value
    return None if spec == "csv" else spec


@functools.lru_cache(maxsize=16)
def _parse_moe_gather_cfg(raw: str, default_min: int):
    """AITER_MOE_GATHER_CFG's entries as ((min_tokens, spec), ...) sorted by
    bound (see moe_gather_cfg)."""
    entries = {}
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        bound, sep, spec = part.rpartition(":")
        bound = int(bound) if sep else int(default_min)
        spec = spec.strip().lower()
        if spec not in ("csv", "off"):
            vals = tuple(int(v) for v in spec.split(","))
            # Fewer than six values override a prefix, as the single-tile form
            # always did.
            if not 1 <= len(vals) <= 7:
                raise ValueError(
                    "AITER_MOE_GATHER_CFG: a tile is tile_m,tile_n,tile_k,m_warp,"
                    f"n_warp,num_buffers[,scale_prologue], got {part!r}"
                )
            sp = vals[6] if len(vals) == 7 else None
            if sp is not None and sp not in (0, 1, 2, 3):
                raise ValueError(
                    f"AITER_MOE_GATHER_CFG: the scale prologue is 0..3, got {part!r}"
                )
            spec = (vals[:6], sp)
        if bound in entries:
            raise ValueError(f"AITER_MOE_GATHER_CFG: bound {bound} given twice")
        entries[bound] = spec
    return tuple(sorted(entries.items()))


@functools.cache
def topk_route_quant_prefill_row_major_scale() -> bool:
    """AITER_TOPK_ROUTE_QUANT_PREFILL_ROW_MAJOR_SCALE=1: the prefill top-k /
    route / quant writes each route's e8m0 row row-major next to its payload
    and MoE1 reads the scales row-major: no scale preshuffle launch."""
    return os.environ.get("AITER_TOPK_ROUTE_QUANT_PREFILL_ROW_MAJOR_SCALE", "0") in (
        _TRUTHY_ENV
    )


@functools.cache
@fast_jit_result
def _get_compiled_prefill_scale_preshuffle(row_bytes: int, wmma_rep: int):
    from aiter.ops.flydsl.kernels.moe_topk_route_quant_prefill import (
        build_moe_prefill_scale_preshuffle_module,
    )

    return build_moe_prefill_scale_preshuffle_module(row_bytes, wmma_rep)


_PREFILL_STATUS: dict[str, torch.Tensor] = {}


def _topk_route_quant_prefill_status(device) -> torch.Tensor:
    """The prefill kernel's status words (per-expert running counts, arrival
    and departure counters, a sticky timeout flag). Zeroed once here; every
    launch leaves it zero again (its last workgroup out resets it), so graph
    replays need no memset. One per device: launches on one device must not
    overlap (one stream, as the MoE runs)."""
    key = str(device)
    buf = _PREFILL_STATUS.get(key)
    if buf is None:
        from aiter.ops.flydsl.kernels.moe_topk_route_quant_prefill import (
            status_words,
        )

        buf = torch.zeros(status_words(256), dtype=torch.int32, device=device)
        _PREFILL_STATUS[key] = buf
    return buf


def topk_route_quant_prefill_timed_out(device) -> bool:
    """Whether a prefill launch's arrival wait ever timed out (sticky)."""
    from aiter.ops.flydsl.kernels.moe_topk_route_quant_prefill import (
        _status_error,
    )

    buf = _PREFILL_STATUS.get(str(device))
    return buf is not None and int(buf[_status_error(256)].item()) != 0


@functools.cache
def _num_cus(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _prefill_geometry(token_num: int, device) -> tuple[int, int, int, int]:
    """(grid, tokens per workgroup, slots, waves) of the prefill kernel: one
    workgroup a CU at most, a contiguous run of tokens each, the fewest waves
    that hold them (a wave launch is not free: 32 waves on every CU take
    several us to start)."""
    from aiter.ops.flydsl.kernels.moe_topk_route_quant_prefill import WAVE_CHOICES

    idx = device.index if device.index is not None else torch.cuda.current_device()
    grid = max(1, min(_num_cus(idx), int(token_num)))
    # AITER_TOPK_ROUTE_QUANT_PREFILL_MIN_TOKENS_PER_WG: fewer, fuller workgroups
    # (fewer arrivals at the all-workgroup wait) for small steps.
    tpw = max(
        -(-int(token_num) // grid),
        int(os.environ.get("AITER_TOPK_ROUTE_QUANT_PREFILL_MIN_TOKENS_PER_WG", "1")),
    )
    grid = -(-int(token_num) // tpw)
    waves = next((w for w in WAVE_CHOICES if w >= tpw), WAVE_CHOICES[-1])
    return grid, tpw, -(-tpw // waves), waves


def _prefill_tdm_geometry(
    tpw: int,
    feat_dim: int,
    topk: int,
    quant_mode: str = "fp4",
    gather_payload: bool = False,
):
    """(slots, waves) of the TDM-store variant, or None to keep the register
    store. It replaces the 32-wave launches (more than 16 tokens a workgroup)
    by 16 waves holding twice the slots; AITER_MOE_PREFILL_TDM_STORE=0 opts out.

    Same outputs as the register store with ``shared``, ``row_major_scale`` and
    fp8 (MXFP8 rows: fewer slots fit in LDS, so 32768 tokens keep the register
    store). Never with ``gather_payload`` (AITER_MOE_GATHER_A): that path writes
    each token's payload row once, before the all-workgroup wait, and has no
    per-route payload stores for the TDM store to replace, so it keeps its own
    kernel and geometry unchanged."""
    from aiter.ops.flydsl.kernels.moe_topk_route_quant_prefill import tdm_store_fits

    if (
        gather_payload
        or os.environ.get("AITER_MOE_PREFILL_TDM_STORE", "1") == "0"
        or tpw <= 16
    ):
        return None
    waves = 16
    slots = -(-int(tpw) // waves)
    return (
        (slots, waves)
        if tdm_store_fits(feat_dim, topk, slots, waves, quant_mode)
        else None
    )


def fused_topk_route_quant_prefill_supported(
    gating_output: torch.Tensor,
    hidden_states: torch.Tensor,
    topk: int,
    renormalize: bool,
    shared: bool = False,
) -> bool:
    """Whether ``fused_topk_route_quant_prefill`` serves this call: the decode
    kernel's operand rules, more than ``topk_route_quant_decode_max_rows()``
    rows and at most ``MAX_SLOTS * 32`` a CU."""
    from aiter.ops.flydsl.kernels.moe_topk_route_quant_prefill import (
        MAX_SLOTS,
        WAVE_CHOICES,
    )

    if not (
        renormalize
        and 1 <= topk <= 16
        and gating_output.dim() == 2
        and gating_output.shape[1] == 256 + int(shared)
        and gating_output.dtype == torch.bfloat16
        and gating_output.stride(1) == 1
        and hidden_states.dim() == 2
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and gating_output.shape[0] == hidden_states.shape[0]
        and hidden_states.shape[1] % 256 == 0
        # Two 32-row stages of hidden rows in LDS.
        and hidden_states.shape[1] * 2 * 32 * 2 <= 300 * 1024
        and get_gfx() == "gfx1250"
    ):
        return False
    m = int(hidden_states.shape[0])
    idx = hidden_states.device.index
    if idx is None:
        idx = torch.cuda.current_device()
    return (
        topk_route_quant_decode_max_rows()
        < m
        <= _num_cus(idx) * MAX_SLOTS * WAVE_CHOICES[-1]
    )


def fused_topk_route_quant_prefill(
    gating_output: torch.Tensor,
    hidden_states: torch.Tensor,
    topk: int,
    *,
    align_m: int,
    contiguous_m: int,
    wmma_rep: int,
    quant_mode: str = "fp4",
    num_valid_rows: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    shared: bool = False,
    row_major_scale: bool = False,
    gather_payload: bool = False,
):
    """Two launches for the prefill front end of the grouped MoE, in place of
    eight: ``topk_softmax(renormalize)`` + the route/psum/remap + the
    token-multidest quant (payload to every route's grouped row, compact e8m0
    rows) in one kernel, then the e8m0 rows into MoE1's WMMA-interleaved
    layout (``moe_scatter_preshuffle_scale``'s pass, bounded by psum). Same
    returns and layouts as ``fused_topk_route_quant`` (rows inside an expert in
    another order). ``quant_mode`` "fp4" (MXFP4 rows, the fp4 MoE) or "fp8"
    (MXFP8 rows, the a8w4 MoE); the e8m0 rows are the same either way.
    ``shared`` as for ``fused_topk_route_quant``.

    ``row_major_scale``: one launch; the scale comes back row-major
    (1, contiguous_m, feat_dim // 32) for MoE1's ``row_major_ascale`` (tile
    padding rows unwritten: MoE1 bounds them by the expert's rows).

    ``gather_payload`` (with ``row_major_scale``): the payload comes back
    token-major (1, token_num, payload_bytes), one row a token, and an eighth
    return value is ``row_to_token`` (contiguous_m,) int32 (route rows only;
    tile padding unwritten) for MoE1's TDM gather of its A rows.

    Above 16 tokens a workgroup the payload goes out by TDM gather stores from
    LDS (16 waves, see ``_prefill_tdm_geometry``; not with ``gather_payload``);
    AITER_MOE_PREFILL_TDM_STORE=0 keeps the register store.
    """
    if gather_payload and not row_major_scale:
        raise ValueError("gather_payload needs row_major_scale")
    if quant_mode not in ("fp4", "fp8"):
        raise NotImplementedError(f"the prefill route/quant writes fp4 or fp8, not {quant_mode}")
    device = hidden_states.device
    token_num, feat_dim = hidden_states.shape
    experts = int(gating_output.shape[1]) - int(shared)
    n_out = int(topk) + int(shared)
    from aiter.ops.flydsl.kernels.moe_topk_route_quant_prefill import COUNT_BITS

    assert token_num * topk < (1 << COUNT_BITS), "status words count 20-bit routes"
    if topk_weights is None:
        topk_weights = torch.empty(
            (token_num, n_out), dtype=torch.float32, device=device
        )
    if topk_ids is None:
        topk_ids = torch.empty((token_num, n_out), dtype=torch.int32, device=device)
    topids_to_rows = torch.empty(token_num * n_out, dtype=torch.int32, device=device)
    masked_m = torch.empty(experts + int(shared), dtype=torch.int32, device=device)
    psum = torch.empty(experts + int(shared), dtype=torch.int32, device=device)
    payload_bytes = feat_dim if quant_mode == "fp8" else feat_dim // 2
    payload = torch.empty(
        (1, token_num if gather_payload else contiguous_m, payload_bytes),
        dtype=torch.uint8,
        device=device,
    )
    # The kernel writes row_to_token for every route row and -1 on each
    # expert's tile padding; the preshuffle bounds the rest by psum, so
    # neither buffer needs a fill.
    if row_major_scale:
        compact = torch.empty(
            (1, int(contiguous_m), feat_dim // 32), dtype=torch.uint8, device=device
        )
        row_to_token = (
            torch.empty(int(contiguous_m), dtype=torch.int32, device=device)
            if gather_payload
            else compact  # not written
        )
    else:
        compact = torch.empty(
            (token_num, feat_dim // 32), dtype=torch.uint8, device=device
        )
        row_to_token = torch.empty(int(contiguous_m), dtype=torch.int32, device=device)
    if num_valid_rows is None:
        nvr = torch.empty(0, dtype=torch.int32, device=device)
    else:
        nvr = num_valid_rows.reshape(-1)[:1].to(dtype=torch.int32)
    grid, tpw, slots, waves = _prefill_geometry(token_num, device)
    tdm = _prefill_tdm_geometry(
        tpw, int(feat_dim), int(topk), quant_mode, bool(gather_payload)
    )
    if tdm is not None:
        slots, waves = tdm
    _get_compiled_topk_route_quant_prefill(
        experts,
        int(topk),
        int(feat_dim),
        int(align_m),
        slots,
        waves,
        quant_mode,
        bool(shared),
        bool(row_major_scale),
        bool(gather_payload),
        tdm is not None,
    )(
        ptr_arg(gating_output),
        ptr_arg(hidden_states),
        ptr_arg(nvr),
        ptr_arg(topk_weights),
        ptr_arg(topk_ids),
        ptr_arg(topids_to_rows),
        ptr_arg(masked_m),
        ptr_arg(psum),
        ptr_arg(payload),
        ptr_arg(compact),
        ptr_arg(row_to_token),
        ptr_arg(_topk_route_quant_prefill_status(device)),
        int(token_num),
        int(gating_output.stride(0)),
        int(tpw),
        int(grid),
        stream=torch.cuda.current_stream(),
    )
    if row_major_scale:
        return (
            topk_weights,
            topk_ids,
            masked_m,
            topids_to_rows.view(token_num, topk),
            psum,
            payload,
            compact,
        ) + ((row_to_token,) if gather_payload else ())
    scale_w = feat_dim // 32
    scale = torch.empty(
        (1, contiguous_m // wmma_rep, scale_w * wmma_rep),
        dtype=torch.uint8,
        device=device,
    )
    _get_compiled_prefill_scale_preshuffle(scale_w, int(wmma_rep))(
        ptr_arg(compact),
        ptr_arg(scale),
        ptr_arg(row_to_token),
        # The last routed expert's end (the shared rows have no MX scales).
        ptr_arg(psum[experts - 1 :]),
        int(contiguous_m) // (int(wmma_rep) * 16),
        stream=torch.cuda.current_stream(),
    )
    return (
        topk_weights,
        topk_ids,
        masked_m,
        topids_to_rows.view(token_num, n_out),
        psum,
        payload,
        scale,
    )


def contiguous_psum(masked_m: torch.Tensor, experts: int, tile_m: int):
    """Tile-aligned exclusive prefix sum over per-expert counts."""
    device = masked_m.device
    experts = int(experts)
    masked_m_i32 = masked_m[:experts].to(torch.int32)
    starts = torch.empty(experts, dtype=torch.int32, device=device)
    psum = torch.empty(experts, dtype=torch.int32, device=device)
    contiguous_m_t = torch.empty(1, dtype=torch.int32, device=device)
    launch = _get_compiled_contiguous_psum()
    launch(
        ptr_arg(masked_m_i32),
        ptr_arg(starts),
        ptr_arg(psum),
        ptr_arg(contiguous_m_t),
        experts,
        int(tile_m),
        stream=torch.cuda.current_stream(),
    )
    return starts, psum, contiguous_m_t


@functools.cache
@fast_jit_result
def _get_compiled_contiguous_psum_remap_ep():
    """psum + remap fused with the gemm2 EP ep_rowmap build."""
    from aiter.ops.flydsl.kernels.moe_contiguous_psum import (
        build_moe_contiguous_psum_remap_ep_module,
    )

    return build_moe_contiguous_psum_remap_ep_module()


def contiguous_psum_remap(
    masked_m: torch.Tensor,
    topids_to_rows: torch.Tensor,
    experts: int,
    route_max_m: int,
    tile_m: int,
    num_valid_routes: torch.Tensor | None = None,
    ep_scatter_params: dict | None = None,
):
    """Tile-aligned psum and in-place masked-row -> contiguous-row remap.

    With ``ep_scatter_params`` (gather_w/tis/ep_rowmap/topk/max_tok/slot_stride)
    the same pass also scatters the gemm2-fused EP row map, reusing the final row
    it just computed.
    """
    device = masked_m.device
    experts = int(experts)
    masked_m_i32 = masked_m[:experts].to(torch.int32)
    starts = torch.empty(experts, dtype=torch.int32, device=device)
    psum = torch.empty(experts, dtype=torch.int32, device=device)
    contiguous_m_t = torch.empty(1, dtype=torch.int32, device=device)
    topids_flat = topids_to_rows.reshape(-1)
    # Only remap the valid routes; dead-tail rows are unwritten and must not be
    # used as a row index. Default (no truncation) covers every route.
    if num_valid_routes is None:
        # A 0-element tensor has data_ptr() == 0; the kernel reads that null
        # pointer as "no truncation".
        num_valid_routes_i32 = torch.empty(0, dtype=torch.int32, device=device)
    else:
        num_valid_routes_i32 = (
            num_valid_routes.reshape(-1)[:1]
            .to(device=device, dtype=torch.int32)
            .contiguous()
        )
    if ep_scatter_params is not None:
        launch = _get_compiled_contiguous_psum_remap_ep()
        # ep_rowmap sentinel fill was done by the route kernel (g2l_lds),
        # interleaved with route work for free.  No host .fill_() needed.
        launch(
            ptr_arg(masked_m_i32),
            ptr_arg(topids_flat),
            ptr_arg(starts),
            ptr_arg(psum),
            ptr_arg(contiguous_m_t),
            experts,
            int(route_max_m),
            int(tile_m),
            ptr_arg(num_valid_routes_i32),
            ptr_arg(ep_scatter_params["gather_w"].reshape(-1)),
            ptr_arg(ep_scatter_params["tis"].reshape(-1)),
            ptr_arg(ep_scatter_params["ep_rowmap"].reshape(-1)),
            int(ep_scatter_params["topk"]),
            int(ep_scatter_params["max_tok"]),
            int(ep_scatter_params["slot_stride"]),
            stream=torch.cuda.current_stream(),
        )
        return starts, psum, contiguous_m_t
    from aiter.ops.flydsl.kernels.moe_contiguous_psum import MAX_REMAP_EXPERTS

    assert experts <= MAX_REMAP_EXPERTS, (
        f"contiguous_psum_remap holds one start per expert in LDS: "
        f"experts={experts} exceeds MAX_REMAP_EXPERTS={MAX_REMAP_EXPERTS}"
    )
    launch = _get_compiled_contiguous_psum_remap()
    launch(
        ptr_arg(masked_m_i32),
        ptr_arg(topids_flat),
        ptr_arg(starts),
        ptr_arg(psum),
        ptr_arg(contiguous_m_t),
        int(topids_flat.numel()),
        experts,
        int(route_max_m),
        int(tile_m),
        ptr_arg(num_valid_routes_i32),
        stream=torch.cuda.current_stream(),
    )
    return starts, psum, contiguous_m_t


def build_route_maps(topk_ids: torch.Tensor, E: int, max_m: int):
    """Atomic-scatter route maps. Returns (topids_to_rows, rows_to_tokens, masked_m)."""
    device = topk_ids.device
    token_num, topk = topk_ids.shape
    numel = token_num * topk
    topk_ids_i32 = topk_ids.reshape(-1).to(torch.int32).contiguous()
    atomic_buffer = torch.zeros(E, dtype=torch.int32, device=device)
    topids_to_rows = torch.empty(numel, dtype=torch.int32, device=device)
    rows_to_tokens = torch.full((E * max_m,), -1, dtype=torch.int32, device=device)
    grid_blocks = (numel + 255) // 256
    launch = _get_compiled_route_maps()
    launch(
        topk_ids_i32,
        atomic_buffer,
        topids_to_rows,
        rows_to_tokens,
        numel,
        topk,
        max_m,
        grid_blocks,
        stream=torch.cuda.current_stream(),
    )
    masked_m = atomic_buffer
    return topids_to_rows.view(token_num, topk), rows_to_tokens, masked_m


def flydsl_moe_gather_reduce(
    grouped_out: torch.Tensor,  # (E,max_m,D) or (split_k,E,max_m,D) bf16/f16
    topids_to_rows: torch.Tensor,  # (token_num, topk) int32 grouped flat rows
    gather_w: torch.Tensor,  # (token_num, topk) route weight, f32/bf16/f16
    out: torch.Tensor | None = None,
    num_valid_tokens: (
        torch.Tensor | None
    ) = None,  # (1,) int32; skip output tokens >= this (EP dead-tail)
) -> torch.Tensor:
    """One-pass gather-reduce: out[t] = sum_k w[t,k] * grouped[topids_to_rows[t,k]].

    ``gather_w`` may be f32 (native route weights, no host-side cast) or match
    ``grouped_out``'s bf16/f16; the kernel accumulates in f32 either way. Slots
    holding ``moe_route_maps.DROPPED_ROUTE_ROW`` (EP routes with no grouped row)
    contribute 0 without touching ``grouped_out``.
    """
    if grouped_out.dim() == 4:
        split_k, E, max_m, model_dim = grouped_out.shape
    else:
        split_k = 1
        E, max_m, model_dim = grouped_out.shape
    token_num, topk = topids_to_rows.shape
    device = grouped_out.device
    if grouped_out.dtype == torch.bfloat16:
        out_dtype = "bf16"
    elif grouped_out.dtype == torch.float16:
        out_dtype = "f16"
    else:
        raise ValueError(f"unsupported dtype {grouped_out.dtype}; need bf16/f16")
    if gather_w.dtype == torch.float32:
        w_dtype = "f32"
    elif gather_w.dtype == torch.bfloat16:
        w_dtype = "bf16"
    elif gather_w.dtype == torch.float16:
        w_dtype = "f16"
    else:
        raise ValueError(
            f"unsupported gather_w dtype {gather_w.dtype}; need f32/bf16/f16"
        )

    grouped_out_flat = grouped_out.contiguous().view(split_k * E * max_m, model_dim)
    if out is None:
        out = torch.empty(
            (token_num, model_dim), dtype=grouped_out.dtype, device=device
        )

    gather_vec = _choose_gather_reduce_vec(token_num, model_dim)
    launch = _get_compiled_gather_reduce(
        model_dim, topk, out_dtype, split_k, gather_vec, w_dtype
    )
    slice_stride_dw = E * max_m * (model_dim // 2)
    # Skip dead-tail output tokens whose route map is unwritten. Default (no
    # truncation) processes every token.
    if num_valid_tokens is None:
        # A 0-element tensor has data_ptr() == 0; the kernel reads that null
        # pointer as "no truncation".
        num_valid_tokens_i32 = torch.empty(0, dtype=torch.int32, device=device)
    else:
        num_valid_tokens_i32 = (
            num_valid_tokens.reshape(-1)[:1]
            .to(device=device, dtype=torch.int32)
            .contiguous()
        )
    launch(
        ptr_arg(grouped_out_flat),
        ptr_arg(topids_to_rows),
        ptr_arg(gather_w),
        ptr_arg(out),
        token_num,
        slice_stride_dw,
        ptr_arg(num_valid_tokens_i32),
        stream=torch.cuda.current_stream(),
    )
    return out


# MoE route-gather (scatter-copy) input layout helpers


@functools.cache
@fast_jit_result
def _get_compiled_scatter_copy(row_bytes: int):
    """Compile and cache the one-pass row scatter-copy kernel (per row width)."""
    from aiter.ops.flydsl.kernels.moe_scatter_copy_token import (
        build_moe_scatter_copy_token_module,
    )

    return build_moe_scatter_copy_token_module(row_bytes)


def flydsl_moe_scatter_copy_token(
    a1_payload: torch.Tensor,  # (token_num, payload_w) uint8
    a1_scale_token_u8: torch.Tensor | None,  # (token_num, scale_w) uint8 or None
    rows_to_tokens: torch.Tensor,  # (E*max_m,) int32 grouped row -> token (-1 pad)
    E: int,
    max_m: int,
    grouped_a1: torch.Tensor | None = None,  # (E, max_m, payload_w) uint8 out
    a1_scale_raw: torch.Tensor | None = None,  # (E, max_m, scale_w) uint8 out
):
    """Copy token payload/scale into grouped layout via rows_to_tokens map.

    Returns (grouped_a1, a1_scale_raw)."""
    device = a1_payload.device
    payload_w = a1_payload.shape[1]
    num_dst = E * max_m

    if grouped_a1 is None:
        grouped_a1 = torch.zeros(
            (E, max_m, payload_w), dtype=torch.uint8, device=device
        )
    launch_p = _get_compiled_scatter_copy(payload_w)
    launch_p(
        a1_payload.contiguous().view(-1, payload_w),
        grouped_a1.view(num_dst, payload_w),
        rows_to_tokens,
        num_dst,
        stream=torch.cuda.current_stream(),
    )

    if a1_scale_token_u8 is not None:
        scale_w = a1_scale_token_u8.shape[1]
        if a1_scale_raw is None:
            a1_scale_raw = torch.zeros(
                (E, max_m, scale_w), dtype=torch.uint8, device=device
            )
        launch_s = _get_compiled_scatter_copy(scale_w)
        launch_s(
            a1_scale_token_u8.contiguous().view(-1, scale_w),
            a1_scale_raw.view(num_dst, scale_w),
            rows_to_tokens,
            num_dst,
            stream=torch.cuda.current_stream(),
        )

    return grouped_a1, a1_scale_raw


@functools.cache
@fast_jit_result
def _get_compiled_scatter_preshuffle_scale(
    row_bytes: int, wmma_rep: int, scale_k_per_tile: int, gather: bool = True
):
    """Compile and cache the WMMA-preshuffle scale kernel (with/without gather)."""
    from aiter.ops.flydsl.kernels.moe_scatter_copy_preshuffle_scale import (
        build_moe_scatter_copy_preshuffle_scale_module,
    )

    return build_moe_scatter_copy_preshuffle_scale_module(
        row_bytes, wmma_rep, scale_k_per_tile, gather=gather
    )


def flydsl_moe_scatter_preshuffle_scale(
    a1_scale_token_u8: torch.Tensor,  # (token_num, scale_w) uint8
    rows_to_tokens: torch.Tensor,  # (E*max_m,) int32 grouped row -> token (-1 pad)
    E: int,
    max_m: int,
    *,
    wmma_rep: int,
    scale_k_per_tile: int,
    grouped_a1_scale: (
        torch.Tensor | None
    ) = None,  # (E, max_m//wmma_rep, scale_w*wmma_rep)
):
    """Fused route-gather + WMMA preshuffle for e8m0 scale rows.

    Returns ``grouped_a1_scale``.
    """
    device = a1_scale_token_u8.device
    scale_w = a1_scale_token_u8.shape[1]
    rows_per_tile = wmma_rep * 16
    assert (
        max_m % rows_per_tile == 0
    ), f"max_m ({max_m}) must be a multiple of wmma_rep*16 ({rows_per_tile})"
    tiles_per_expert = max_m // rows_per_tile

    if grouped_a1_scale is None:
        grouped_a1_scale = torch.empty(
            (E, max_m // wmma_rep, scale_w * wmma_rep), dtype=torch.uint8, device=device
        )

    launch = _get_compiled_scatter_preshuffle_scale(
        scale_w, wmma_rep, scale_k_per_tile, True
    )
    launch(
        a1_scale_token_u8.contiguous().view(-1, scale_w),
        grouped_a1_scale.view(E * (max_m // wmma_rep), scale_w * wmma_rep),
        rows_to_tokens,
        max_m,
        E,
        tiles_per_expert,
        stream=torch.cuda.current_stream(),
    )
    return grouped_a1_scale


def flydsl_moe_preshuffle_scale(
    scale_grouped_u8: torch.Tensor,  # (E, max_m, scale_w) or (E*max_m, scale_w) uint8
    E: int,
    max_m: int,
    *,
    wmma_rep: int,
    scale_k_per_tile: int,
    out: torch.Tensor | None = None,  # (E, max_m//wmma_rep, scale_w*wmma_rep)
):
    """Preshuffle grouped row-major e8m0 scale into WMMA layout. Returns out."""
    device = scale_grouped_u8.device
    scale_w = scale_grouped_u8.shape[-1]
    rows_per_tile = wmma_rep * 16
    assert (
        max_m % rows_per_tile == 0
    ), f"max_m ({max_m}) must be a multiple of wmma_rep*16 ({rows_per_tile})"
    tiles_per_expert = max_m // rows_per_tile

    if out is None:
        out = torch.empty(
            (E, max_m // wmma_rep, scale_w * wmma_rep), dtype=torch.uint8, device=device
        )

    launch = _get_compiled_scatter_preshuffle_scale(
        scale_w, wmma_rep, scale_k_per_tile, False
    )
    launch(
        scale_grouped_u8.contiguous().view(E * max_m, scale_w),
        out.view(E * (max_m // wmma_rep), scale_w * wmma_rep),
        max_m,
        E,
        tiles_per_expert,
        stream=torch.cuda.current_stream(),
    )
    return out
