# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 MoE router: ``flydsl_moe_router_topk`` runs ``topk_gating(
tgemm.mm(x, w), ...)`` in one FlyDSL launch. Models call
``aiter.router_topk_gating`` (``aiter/ops/topk.py``), which runs it through
``try_flydsl_moe_router_topk`` where it takes the call and the GEMM and
``topk_gating`` elsewhere.
"""

from __future__ import annotations

import csv
import functools

import torch

from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)

_LAUNCH = ("split_k", "prefetch", "waves", "tile_m")


@functools.lru_cache(maxsize=1)
def _tuned_rows() -> dict:
    from aiter.jit.core import AITER_CONFIGS

    with open(AITER_CONFIGS.AITER_CONFIG_MOE_ROUTER_TOPK_FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    key = ("cu_num", "M", "N", "K", "topk")
    return {
        (r["gfx"], *(int(r[c]) for c in key)): (
            tuple(int(r[c]) for c in _LAUNCH) if r["fused"] == "1" else ()
        )
        for r in rows
    }


@functools.lru_cache(maxsize=4096)
def router_topk_config(m: int, n: int, k: int, topk: int) -> dict | None:
    """``split_k`` / ``prefetch`` / ``waves`` / ``tile_m`` of the fused launch
    from the tuned table (``AITER_CONFIG_MOE_ROUTER_TOPK``, padded M), or None
    where it has no fused row for this shape on this GPU."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
    from aiter.ops.gemm_op_common import find_padded_m_row

    gfx, cu_num = get_gfx_runtime(), get_cu_num()
    row, _ = find_padded_m_row(
        _tuned_rows(), lambda pm: (gfx, cu_num, pm, n, k, topk), m, n, k
    )
    return dict(zip(_LAUNCH, row)) if row else None


def _unsupported_reason(
    x: torch.Tensor,
    w: torch.Tensor,
    topk: int,
    correction_bias: torch.Tensor | None,
    score_func: str,
    num_valid_rows: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor | None,
    tuned: bool,
) -> str | None:
    """Why ``flydsl_moe_router_topk`` cannot take this call, or None."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx1250":
        return "gfx1250 only"
    from aiter.ops.flydsl.kernels.moe_router_topk_gfx1250 import (
        EXPERT_COUNTS,
        MAX_TOPK,
        SCORE_FUNCS,
    )

    if score_func not in SCORE_FUNCS:
        return f"score_func {score_func!r} is not one of {SCORE_FUNCS}"
    if x.dim() != 2 or w.dim() != 2 or x.shape[1] != w.shape[1]:
        return f"x {tuple(x.shape)} and w {tuple(w.shape)} are not [M, K] and [E, K]"
    m, k = x.shape
    experts = w.shape[0]
    if experts not in EXPERT_COUNTS:
        return f"{experts} experts is not one of {EXPERT_COUNTS}"
    if not 1 <= topk <= MAX_TOPK:
        return f"topk {topk} is not in [1, {MAX_TOPK}]"
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        return "x and w must be bfloat16"
    if x.stride(1) != 1 or x.stride(0) % 8 or not w.is_contiguous():
        return "x needs unit column stride and an 8-element row stride; w contiguous"
    tensors = [x, w]
    if correction_bias is not None:
        if (
            correction_bias.dtype != torch.float32
            or correction_bias.shape != (experts,)
            or not correction_bias.is_contiguous()
        ):
            return f"correction_bias must be a contiguous float32 [{experts}]"
        tensors.append(correction_bias)
    if num_valid_rows is not None:
        if num_valid_rows.dtype != torch.int32 or num_valid_rows.numel() < 1:
            return "num_valid_rows must be an int32 tensor"
        tensors.append(num_valid_rows)
    for out, dtype in ((topk_weights, torch.float32), (topk_ids, torch.int32)):
        if out is not None:
            if (
                out.shape != (m, topk)
                or out.dtype != dtype
                or out.stride(1) != 1
                or (m > 1 and out.stride(0) < topk)
            ):
                return (
                    f"topk outputs must be [{m}, {topk}] float32 / int32 with "
                    "unit column stride and rows at least topk apart"
                )
            tensors.append(out)
    if (
        topk_weights is not None
        and topk_ids is not None
        and m > 1
        and topk_weights.stride(0) != topk_ids.stride(0)
    ):
        return "topk_weights and topk_ids must share a row stride"
    if not x.is_cuda or any(t.device != x.device for t in tensors):
        return "every tensor must be on the same GPU"
    if tuned and router_topk_config(m, experts, k, topk) is None:
        return (
            f"no fused row for M {m}, E {experts}, K {k}, top-{topk} in "
            "AITER_CONFIG_MOE_ROUTER_TOPK"
        )
    return None


def flydsl_moe_router_topk_supported(
    x: torch.Tensor,
    w: torch.Tensor,
    topk: int,
    correction_bias: torch.Tensor | None = None,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    score_func: str = "sigmoid",
    *,
    num_valid_rows: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
) -> bool:
    """Whether ``flydsl_moe_router_topk`` takes these arguments (the op's own):
    implemented (score_func, expert count, topk, dtypes, layouts, gfx1250) and
    tuned faster than ``tgemm.mm`` + ``topk_gating`` for this shape on this
    GPU. False means keep the unfused pair."""
    return (
        _unsupported_reason(
            x,
            w,
            topk,
            correction_bias,
            score_func,
            num_valid_rows,
            topk_weights,
            topk_ids,
            tuned=True,
        )
        is None
    )


# Whether this process asked for the warm-up of these kernels (or needs none).
_warmed_up = False


def _warm_up() -> None:
    """No build prebuilds these kernels, and they have no AOT cache: the first
    launch of a process runs the replay of the tuned table's fused rows into
    FlyDSL's cache (``aiter.aot.flydsl.moe_router_topk``,
    ``sources.WARM_UP_MODULES``), so each launcher then only traces. Not
    settled under ``COMPILE_ONLY``: a later launch asks."""
    global _warmed_up
    from aiter.aot.flydsl.aot_warm_up import warm_up_module

    _warmed_up = warm_up_module("moe_router_topk") is not None


def _router_launcher(**kwargs):
    """The launcher of a key (``_build_router_launcher``), after this process's
    warm-up."""
    if not _warmed_up:
        _warm_up()
    return _build_router_launcher(**kwargs)


@functools.lru_cache(maxsize=256)
def _build_router_launcher(**kwargs):
    from aiter.ops.flydsl.kernels.moe_router_topk_gfx1250 import (
        build_moe_router_topk_module,
    )

    return build_moe_router_topk_module(**kwargs)


def _launch(
    x: torch.Tensor,
    w: torch.Tensor,
    topk: int,
    correction_bias: torch.Tensor | None,
    need_renorm: bool,
    routed_scaling_factor: float,
    score_func: str,
    num_valid_rows: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor | None,
    split_k: int | None = None,
    prefetch: int | None = None,
    waves: int | None = None,
    tile_m: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The launch of a call ``_unsupported_reason`` passed."""
    m, k = x.shape
    experts = w.shape[0]
    if split_k is None:
        cfg = router_topk_config(m, experts, k, topk)
        split_k = cfg["split_k"]
        prefetch = cfg["prefetch"] if prefetch is None else prefetch
        waves = cfg["waves"] if waves is None else waves
        tile_m = cfg["tile_m"] if tile_m is None else tile_m
    waves = 1 if waves is None else waves
    tile_m = 16 if tile_m is None else tile_m
    dev = x.device
    # Both outputs share one row stride: a missing one takes the given one's.
    given = topk_weights if topk_weights is not None else topk_ids
    ldo = given.stride(0) if given is not None and m > 1 else topk
    if topk_weights is None:
        topk_weights = torch.empty((m, ldo), dtype=torch.float32, device=dev)
        topk_weights = topk_weights[:, :topk]
    if topk_ids is None:
        topk_ids = torch.empty((m, ldo), dtype=torch.int32, device=dev)[:, :topk]
    if m == 0:
        return topk_weights, topk_ids
    tiles = (m + tile_m - 1) // tile_m
    ws = torch.empty(
        tiles * split_k * tile_m * experts, dtype=torch.float32, device=dev
    )
    has_bias = correction_bias is not None
    launch = _router_launcher(
        K=k,
        split_k=split_k,
        topk=topk,
        need_renorm=bool(need_renorm),
        routed_scaling_factor=float(routed_scaling_factor),
        has_bias=has_bias,
        prefetch=8 if prefetch is None else prefetch,
        score_func=score_func,
        experts=experts,
        waves=waves,
        tile_m=tile_m,
    )
    with torch.cuda.device(dev):
        _run_compiled(
            launch,
            ptr_arg(x),
            ptr_arg(w),
            ptr_arg(correction_bias if has_bias else ws),
            ptr_arg(num_valid_rows if num_valid_rows is not None else ws),
            ptr_arg(ws),
            ptr_arg(topk_weights),
            ptr_arg(topk_ids),
            m,
            x.stride(0),
            ldo,
            int(num_valid_rows is not None),
            current_stream_arg(dev),
            specialization_key=(dev.index,),
        )
    return topk_weights, topk_ids


def try_flydsl_moe_router_topk(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    correction_bias: torch.Tensor | None,
    need_renorm: bool,
    routed_scaling_factor: float,
    score_func: str,
    num_valid_rows: torch.Tensor | None,
) -> bool:
    """``flydsl_moe_router_topk`` into ``topk_weights`` / ``topk_ids`` where
    ``flydsl_moe_router_topk_supported``; else nothing, and False."""
    topk = topk_weights.shape[-1]
    args = (x, w, topk, correction_bias, score_func, num_valid_rows)
    if _unsupported_reason(*args, topk_weights, topk_ids, tuned=True) is not None:
        return False
    _launch(
        *args[:4],
        need_renorm,
        routed_scaling_factor,
        score_func,
        num_valid_rows,
        topk_weights,
        topk_ids,
    )
    return True


def flydsl_moe_router_topk(
    x: torch.Tensor,
    w: torch.Tensor,
    topk: int,
    correction_bias: torch.Tensor | None = None,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    score_func: str = "sigmoid",
    *,
    num_valid_rows: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    split_k: int | None = None,
    prefetch: int | None = None,
    waves: int | None = None,
    tile_m: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``topk_gating(topk_weights, topk_ids, tgemm.mm(x, w), correction_bias,
    need_renorm, routed_scaling_factor, score_func,
    num_valid_rows=num_valid_rows)`` in one launch: returns ``(topk_weights
    fp32 [M, topk], topk_ids int32 [M, topk])``, allocated when not given;
    given outputs may be views whose rows are further apart than topk.

    x is [M, K] and w [E, K], both bfloat16. The logits are summed in fp32 in
    this kernel's order and rounded to bf16, so near ties may rank otherwise
    than after ``tgemm.mm``. Raises ValueError where
    ``flydsl_moe_router_topk_supported`` is False. ``split_k`` / ``prefetch`` /
    ``waves`` / ``tile_m`` replace the tuned launch (the tuner and op test);
    then no row is needed."""
    reason = _unsupported_reason(
        x,
        w,
        topk,
        correction_bias,
        score_func,
        num_valid_rows,
        topk_weights,
        topk_ids,
        tuned=split_k is None,
    )
    if reason is not None:
        raise ValueError(f"flydsl_moe_router_topk: {reason}")
    return _launch(
        x,
        w,
        topk,
        correction_bias,
        need_renorm,
        routed_scaling_factor,
        score_func,
        num_valid_rows,
        topk_weights,
        topk_ids,
        split_k,
        prefetch,
        waves,
        tile_m,
    )


__all__ = [
    "flydsl_moe_router_topk",
    "flydsl_moe_router_topk_supported",
    "try_flydsl_moe_router_topk",
]
