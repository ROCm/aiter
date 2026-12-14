# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Two-stage Gated-Residual ``combine_and_mix`` op.

The fused two-stage kernel uses ``K1`` for combine + grouped-RMSNorm + down GEMM
+ SiLU (:func:`~.k1.flydsl_k1_combine_norm_down`) and ``K2`` for the up GEMM +
gated mean (:func:`~.k2.flydsl_up_gate_mix_norm`). K2 re-forms ``xn`` from
stored ``r2``, so ``xn`` never touches HBM. On 80-CU gfx942 (MI308X), folded
decode calls (2-64 tokens, or up to :data:`~.splitk.SPLITK_MAX_M` with packed
weights) take the split-K MFMA path in :mod:`.splitk` instead.

Every entry point accepts an optional ``stream``. All temporaries, including a
merged/folded weight built on the fly, are created on that stream.
"""

from __future__ import annotations

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from .common import (
    arch_name,
    check_hidden,
    check_norm_weight,
    check_tensor,
    merge_down_inject,
    require_supported_arch,
    split_down_inject,
    stream_scope,
)
from .k1 import (
    _SKINNY_TWO_KERNEL,
    DECODE_MAX_M,
    _build_combine_rms,
    _k1_combine_norm_down,
    flydsl_k1k2_skinny_decode,
    skinny_decode_supported,
    validate_k1_inputs,
)
from .k2 import _up_gate_mix_norm, _validate_w_up
from .splitk import (
    check_packed_weights,
    flydsl_gr_splitk_decode,
    splitk_decode_supported,
)

# Architectures whose folded decode takes the split-K path. MI300's XCDs do not
# share L2, which is what the skinny path's cross-workgroup counter pays for.
_SPLITK_ARCHS = ("gfx942",)
# Its row limits were measured on MI308X only; other gfx942 parts are unmeasured.
_SPLITK_CU_NUMS = (80,)


def _merged_pad(width: int) -> int:
    """Round a down-output width up to the pipeline's 64-wide N block."""
    return ((width + 63) // 64) * 64


def merge_gr_two_stage_weight(
    w_down: torch.Tensor,
    w_inject: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    """Pack the down (+ inject) projection into the merged weight K1 wants.

    ``w_inject=None`` is the final mixer (``Nd=r``, no inject columns): the merged
    weight is just ``w_down`` zero-padded to a 64-multiple. A model stores this
    once and passes it as ``w_down_merged`` to keep the merge off the timed path.
    """
    if w_down.ndim != 2:
        raise ValueError("w_down must be 2-D [lowrank, hidden]")
    lowrank, hidden = w_down.shape
    if w_inject is None:
        n_pad = _merged_pad(lowrank)
        merged = torch.zeros(
            n_pad, w_down.shape[1], dtype=w_down.dtype, device=w_down.device
        )
        merged[:lowrank] = w_down
        return merged
    check_tensor(
        "w_inject",
        w_inject,
        (hc_count, hidden),
        w_down.device,
        dtype=w_down.dtype,
        contiguous=False,
    )
    return merge_down_inject(w_down, w_inject, _merged_pad(lowrank + hc_count))


def fold_norm_weight(
    w_down_merged: torch.Tensor, norm_weight: torch.Tensor, hc_count: int
) -> torch.Tensor:
    """Bake grouped-RMSNorm ``(1 + w)`` into each column of the merged down weight.

    With this fold K1 skips the per-element ``(1 + w)`` multiply (``fold_w=True``);
    a static weight transform a model applies once. ``norm_weight`` is ``[stream_dim]``
    (shared across streams) or the full ``[hidden]``.
    """
    hidden = w_down_merged.shape[1]
    if hc_count <= 0 or hidden % hc_count:
        raise ValueError(f"hidden={hidden} must be a multiple of hc_count={hc_count}")
    check_norm_weight(norm_weight, hidden // hc_count, hidden, w_down_merged.device)
    w = norm_weight.reshape(-1).float()
    w_full = w.repeat(hidden // w.numel()) if w.numel() != hidden else w
    return (
        (w_down_merged.float() * (1.0 + w_full)[None, :])
        .to(w_down_merged.dtype)
        .contiguous()
    )


def _resolve_merged(w_down, w_inject, w_down_merged, norm_weight, hc_count, fold_w):
    """Merged down weight; a caller-supplied ``w_down_merged`` is used as-is.

    CONTRACT: when ``fold_w=True`` the merged weight MUST already have ``(1+w)``
    folded in -- K1's down and the skinny decode both skip the affine and assume it
    is baked into the weight. A caller passing ``fold_w=True`` with a *non-folded*
    ``w_down_merged`` gets silently wrong output (the fold state cannot be detected
    from the tensor). Build it with :func:`fold_norm_weight`, or pass
    ``w_down_merged=None`` and let this fold it.
    """
    if w_down_merged is not None:
        return w_down_merged  # caller owns the fold state (see fold_norm_weight)
    merged = merge_gr_two_stage_weight(w_down, w_inject, hc_count)
    return fold_norm_weight(merged, norm_weight, hc_count) if fold_w else merged


def _validate_mix_inputs(
    residual,
    block_output,
    injection,
    norm_weight,
    w_up,
    merged,
    lowrank,
    hc_count,
    need_inj,
    packed_weights=None,
):
    """Validate every tensor before dispatch so skinny and tiled paths agree."""
    validate_k1_inputs(
        residual, block_output, injection, norm_weight, merged, lowrank, hc_count
    )
    _validate_w_up(w_up, residual.shape[1], lowrank, residual.device)
    if need_inj and merged.shape[0] < lowrank + hc_count:
        raise ValueError(
            f"w_down_merged has {merged.shape[0]} rows; the inject columns need "
            f"lowrank + hc_count = {lowrank + hc_count}"
        )
    if packed_weights is not None:
        check_packed_weights(packed_weights, merged, w_up)


def _k1_then_k2(
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_up: torch.Tensor,
    w_down_merged: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    need_inj: bool,
    stream: int,
    fold_w: bool = False,
    packed_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fully-fused two-stage: K1 (combine+norm+down) then K2 (up + gated mean),
    with ``xn`` re-formed from ``r2`` inside K2.

    K1 emits ``(r2, packed)`` plus the per-stream ``rrms``; K2 rebuilds
    ``xn = r2*rrms*(1+w)`` on the fly -- so neither ``xn`` nor an interim
    norm-rebuild launch ever exists. ``block_output=None`` skips the combine.

    Inputs are validated and ``stream`` is current; see the public entry points.
    """
    tokens, hidden = residual.shape
    if tokens == 0:
        r2 = residual if block_output is None else residual.new_empty(0, hidden)
        block_input = residual.new_empty(0, hidden // hc_count)
        inj_next = residual.new_empty(0, hc_count) if need_inj else None
        return r2, block_input, inj_next
    # MI308X decode: split-K MFMA kernels; the down GEMM needs (1 + w) folded.
    if (
        fold_w
        and arch_name() in _SPLITK_ARCHS
        and get_cu_num() in _SPLITK_CU_NUMS
        and splitk_decode_supported(
            tokens,
            hidden,
            w_down_merged.shape[0],
            hc_count,
            lowrank,
            need_inj,
            packed_weights is not None,
        )
    ):
        return flydsl_gr_splitk_decode(
            residual,
            block_output,
            injection,
            norm_weight,
            w_up,
            w_down_merged,
            lowrank,
            hc_count,
            eps,
            need_inj,
            stream,
            packed_weights=packed_weights,
        )
    # The skinny path avoids row padding. Limit it to DECODE_MAX_M because each
    # lane holds one accumulator per row; shapes its builders cannot tile use
    # the tiled path. Only the two-kernel schedule takes an unfolded weight.
    if (
        (fold_w or _SKINNY_TWO_KERNEL)
        and tokens <= DECODE_MAX_M
        and skinny_decode_supported(hidden, w_down_merged.shape[0], hc_count, lowrank)
    ):
        return flydsl_k1k2_skinny_decode(
            residual,
            block_output,
            injection,
            norm_weight,
            w_up,
            w_down_merged,
            lowrank,
            hc_count,
            eps,
            need_inj,
            stream=stream,
            fold_w=fold_w,
        )
    # GEMM stages use a padded row count while the combine prologue reads only
    # real tokens. K1-to-K2 buffers retain the padded shape until the final slice.
    PAD = 64
    pad_tokens = ((tokens + PAD - 1) // PAD) * PAD
    gemm_pad = None if pad_tokens == tokens else pad_tokens
    rrms = residual.new_empty((pad_tokens, hc_count), dtype=torch.float32)
    # K1 reads a strided injection (the previous layer's inj_next view) directly.
    r2, packed = _k1_combine_norm_down(
        residual,
        block_output,
        injection,
        norm_weight,
        w_down_merged,
        lowrank,
        hc_count,
        eps,
        stream,
        rrms_out=rrms,
        fold_w=fold_w,
        gemm_pad=gemm_pad,
    )
    # Views, not copies: K2 reads lora with K1's packed row stride (only the
    # inner lowrank dim must be contiguous), and the next layer's prologue reads
    # inj_next strided (same zero-copy contract as the skinny decode path). This
    # drops a full ``.contiguous()`` of the [P, lowrank] lora between K1 and K2.
    if need_inj:
        lora, inj_next = split_down_inject(packed, lowrank, hc_count)
    else:
        lora, inj_next = packed[:, :lowrank], None
    block_input = _up_gate_mix_norm(lora, r2, rrms, norm_weight, w_up, hc_count, stream)
    if gemm_pad is not None:
        r2, block_input = r2[:tokens], block_input[:tokens]
        inj_next = inj_next[:tokens] if inj_next is not None else None
    return r2, block_input, inj_next


def flydsl_gr_two_stage_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
    hc_count: int,
    eps: float = 1e-6,
    w_down_merged: torch.Tensor | None = None,
    fold_w: bool = False,
    stream: torch.cuda.Stream | None = None,
    packed_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Combine a pending block output, then mix (the fused two-stage kernel).

    Returns ``(r2, block_input, inj_next)`` (``inj_next`` is ``None`` on the final
    mixer, ``w_inject=None``). Matches :func:`.reference.gr_combine_and_mix`.

    ``fold_w=True`` bakes ``(1 + norm_weight)`` into the down weight so K1 skips
    the per-element affine; pass a pre-folded ``w_down_merged`` (see
    :func:`fold_norm_weight`) to keep the fold off the timed path, or let this
    build it. ``fold_w=False`` (default) applies the affine inside K1.

    ``packed_weights`` is :func:`pack_gr_decode_weights` of the (folded)
    ``w_down_merged`` and ``w_up``. Only the MI308X decode path reads it: with
    ``fold_w=True`` that path takes 2-64 tokens, or 1 to
    :data:`~.splitk.SPLITK_MAX_M` tokens given ``packed_weights``, whose
    MFMA-ordered loads make it 15-20% faster on MI308X. The copies are as large
    as the weights they pack.
    """
    require_supported_arch()
    lowrank = w_down.shape[0]
    need_inj = w_inject is not None
    ctx, stream = stream_scope(stream, residual.device)
    with ctx:
        merged = _resolve_merged(
            w_down, w_inject, w_down_merged, norm_weight, hc_count, fold_w
        )
        _validate_mix_inputs(
            residual,
            block_output,
            injection,
            norm_weight,
            w_up,
            merged,
            lowrank,
            hc_count,
            need_inj,
            packed_weights,
        )
        return _k1_then_k2(
            residual,
            block_output,
            injection,
            norm_weight,
            w_up,
            merged,
            lowrank,
            hc_count,
            eps,
            need_inj,
            stream,
            fold_w=fold_w,
            packed_weights=packed_weights,
        )


def flydsl_gr_two_stage_mix(
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
    hc_count: int,
    eps: float = 1e-6,
    w_down_merged: torch.Tensor | None = None,
    fold_w: bool = False,
    stream: torch.cuda.Stream | None = None,
    packed_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """No pending combine: normalize ``residual`` directly, then mix.

    Returns ``(residual, block_input, inj_next)``. The kernels skip the combine,
    so no block output or injection is read and no ``r2`` copy is written.
    ``packed_weights`` is as in :func:`flydsl_gr_two_stage_combine_and_mix`.
    """
    require_supported_arch()
    lowrank = w_down.shape[0]
    need_inj = w_inject is not None
    ctx, stream = stream_scope(stream, residual.device)
    with ctx:
        merged = _resolve_merged(
            w_down, w_inject, w_down_merged, norm_weight, hc_count, fold_w
        )
        _validate_mix_inputs(
            residual,
            None,
            None,
            norm_weight,
            w_up,
            merged,
            lowrank,
            hc_count,
            need_inj,
            packed_weights,
        )
        _r2, block_input, inj_next = _k1_then_k2(
            residual,
            None,
            None,
            norm_weight,
            w_up,
            merged,
            lowrank,
            hc_count,
            eps,
            need_inj,
            stream,
            fold_w=fold_w,
            packed_weights=packed_weights,
        )
    return residual, block_input, inj_next


def flydsl_gr_two_stage_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    eps: float = 1e-6,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Write-only combine: inject the pending block output, return ``R2``.

    Runs K1's combine prologue without the RMS. ``norm_weight`` and ``eps``
    are unused because the combine result is not normalized.
    """
    require_supported_arch()
    if residual.ndim != 2 or residual.dtype != torch.bfloat16:
        raise ValueError("residual must be a 2-D bf16 tensor")
    if not residual.is_contiguous():
        raise ValueError("residual must be row-major contiguous")
    tokens, hidden = residual.shape
    stream_dim = check_hidden(hidden, hc_count)
    dev = residual.device
    check_tensor("block_output", block_output, (tokens, stream_dim), dev)
    check_tensor("injection", injection, (tokens, hc_count), dev, contiguous=False)
    if injection.stride(-1) != 1:
        raise ValueError("injection must have a contiguous inner dimension")
    ctx, stream = stream_scope(stream, dev)
    with ctx:
        r2 = torch.empty_like(residual)
        if tokens == 0:
            return r2
        inj_stride = injection.stride(0) if tokens > 1 else hc_count
        launch = _build_combine_rms(
            hc_count,
            stream_dim,
            0.0,
            0 if inj_stride == hc_count else inj_stride,
            write_rrms=False,
        )
        # The rrms argument is unread without write_rrms; any tensor fills it.
        _run_compiled(
            launch, residual, block_output, injection, r2, r2, fx.Stream(stream)
        )
    return r2
