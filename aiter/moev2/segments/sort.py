# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Token sorting: route each token to its experts in blocks of `block_m` rows.

`moe_sorting` is the one implementation, moved here from aiter/fused_moe.py, which
imports it with its helpers: the backend comes from the same environment variables
(Opus by default, CK with AITER_USE_CK_MOE_SORTING=1, FlyDSL with
AITER_USE_FLYDSL_MOE_SORTING=1), and it also runs the local topk ids, the auxiliary
outputs (the adaptive sort) and FLAT's unsorted input. Segment `sort` runs the plain
sort through it, segment `sort.aux` the auxiliary sort of the MXFP4 kernels (or takes
a caller's matching presort in its place, `presorted_routing`), segment
`sort.flat` the pass-through of the 1-stage FLAT kernels and segment `sort.post_reduce`
the sort of the 1-stage post-reduction kernels; `hooks.set_sort_impl` replaces it
there. Two decode sorts are fused with the stage-1 activation quant: MXFP4 per-1x32
(`_fused_decode_sort_quant`, segment `sort.quant_a1`) and fp8 per-1x128
(`_fused_decode_sort_quant_fp8`, segment `sort.quant_a1_fp8`); they share their buffer
allocation (`_fused_decode_sort_buffers`). Their legacy gates
(`_is_fused_decode_sort_quant_enabled`, `_is_fused_decode_sort_quant_fp8_enabled`) stay
in aiter/fused_moe.py, where tests patch its globals; both pipelines check the same
parts here: what the call's tensors decide (`fused_decode_inputs` /
`fused_decode_fp8_inputs`, one predicate `_decode_inputs`, which
`hooks.disable_fused_decode_sort_quant` turns off) and what the problem and its plan
decide (`fused_decode_config` / `fused_decode_fp8_config`). The fp8 gate starts with
an inline `per_1x128` test, then `fused_decode_fp8_route` (route and arch, scalars
only), so a call of another format pays one comparison and a per_1x128 call of
another shape or arch builds no kwargs and reads no tensor.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
`moe_sorting` and the helpers aiter.fused_moe imports from here are shared with the
legacy MoE path (re-exported from aiter.fused_moe, run by every legacy MoE call):
changes to them must keep legacy behavior
(`python tests/moe_dispatch/snapshot.py --check`). Please coordinate any change in this
module with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import functools
import os
from collections.abc import Callable
from typing import NamedTuple

import torch

import aiter
from aiter import QuantType, dtypes, logger, mxfp4_moe_sort_fwd
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.asm import fused_decode_sort_quant_1x128 as _asm_fp8
from aiter.ops.flydsl.mxfp4_kname import parse_g2_kname_any
from aiter.ops.moe_mxfp4_aux import _mxfp4_moe_sort_internal_is_supported
from aiter.ops.opus import moe_stage2_a8w4 as _opus_a8w4
from aiter.presorted_moe import aux_sort_capacity, match_presorted_moe

from .. import hooks
from ..archs import GFX942, GFX950
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..execute.metadata import AsmMoeMode
from ..problem import scale_spec
from .base import Cap, Params, Segment
from .defaults import BLOCK_SIZE_M

_USE_CK_MOE_SORTING = os.environ.get("AITER_USE_CK_MOE_SORTING", "0") == "1"
_USE_FLYDSL_MOE_SORTING = os.environ.get("AITER_USE_FLYDSL_MOE_SORTING", "0") == "1"
# Adaptive sort has no shape fallback, so output_aux is limited to generated shapes.
_MOE_SORT_BACKEND = os.environ.get("AITER_MOE_SORT_BACKEND", "auto").lower()

# The `output_aux` that asks for the Opus auxiliary sort (`_aux_uses_opus` may still
# pick the fused one at block size 16).
AUX_SORT_OPUS = "opus"


def _aux_uses_opus(output_aux, block_size, routed_rows=None, num_experts=None):
    """Pick the auxiliary sort: Opus (one CTA per expert) or the fused one.

    block_size 16 has no three-stage sort instance -- codegen emits `aux_sort3s_*`
    only for MB in {32, 64, 128}, so it falls back to sort_quant_kernel_impl,
    whose whole sort runs under `blockIdx.x == 0`. That single CTA costs
    O(routed_rows); Opus spends one CTA per expert. So the fused sort wins while
    the routed rows are few relative to the experts and loses linearly after,
    which is why block_size 16 was originally pinned away from Opus wholesale.

    Switch on which side of that crossover we are: routed_rows >= num_experts is
    "at least one routed row per expert on average". Measured on kimi-k3 a4w4
    (NE=896, topk=16, gfx950) the prologue crosses between token 32 and 64 --
    fused is 2.2us faster at 32, Opus 0.9us faster at 64 and 10.6us faster at
    512 -- and the rule puts the boundary at token 56.

    Callers that cannot supply the shape keep the old conservative answer.
    """
    if output_aux != AUX_SORT_OPUS:
        return False
    if block_size != 16:
        return True
    if routed_rows is None or num_experts is None:
        return False
    return 3 * routed_rows >= 4 * num_experts  # crossover ~1.3 rows per expert


# (num_experts, topk) pairs the HIP kernel is instantiated for; must stay in
# sync with AITER_MXFP4_SORT_QUANT_ROUTES in moe_sorting_opus_kernels.cu.
_FUSED_DECODE_SORT_QUANT_ROUTES = {(512, 10), (513, 11)}
_FUSED_DECODE_SORT_QUANT_MAX_M = 128
_FUSED_DECODE_SORT_QUANT_MODEL_DIMS = frozenset({4096})
# The fp8 per-1x128 variant (`_fused_decode_sort_quant_fp8`): (num_experts, topk,
# model_dim, block_m) rows; must stay in sync with AITER_FP8_1X128_SORT_QUANT_ROUTES
# in moe_sorting_opus_kernels.cu.
_FUSED_DECODE_SORT_QUANT_FP8_ROUTES = frozenset({(512, 10, 2560, 16)})
_FUSED_DECODE_SORT_QUANT_FP8_MAX_M = 320
_FUSED_DECODE_SORT_QUANT_FP8_MODEL_DIMS = frozenset(
    route[2] for route in _FUSED_DECODE_SORT_QUANT_FP8_ROUTES
)
# The routes without block_m, for the moev2 call facts (read before a plan sets it).
_FUSED_DECODE_SORT_QUANT_FP8_SHAPES = frozenset(
    route[:3] for route in _FUSED_DECODE_SORT_QUANT_FP8_ROUTES
)
# The quant types of a call legacy runs as `per_1x128` (`policy.quant_remap`), as the
# enum or its value: what `CallFacts.decode_inputs_fp8` is computed for.
FUSED_DECODE_FP8_QUANT_TYPES = (
    QuantType.per_1x128,
    QuantType.per_128x128,
    int(QuantType.per_1x128),
    int(QuantType.per_128x128),
)


def _on_arch(arch) -> bool:
    try:
        return get_gfx_runtime() == arch
    except (KeyError, OSError, RuntimeError):
        return False


def _decode_inputs(hidden_states, topk_ids, topk_weights, *, max_m, model_dims) -> bool:
    """The part of a fused decode sort+quant gate that reads the call's tensors: bf16
    activations of 1 to `max_m` rows of a width in `model_dims`,
    int32 topk ids and fp32 weights, contiguous, one row per token, and the kernels not
    turned off (`hooks.disable_fused_decode_sort_quant`). The shape and dtype clauses
    come before the contiguity reads and the arch. The activations are contiguous by the
    time legacy checks it: it copies them first wherever the gate can pass."""
    tokens = hidden_states.shape[0] if hidden_states.ndim == 2 else 0
    return (
        1 <= tokens <= max_m
        and hidden_states.shape[1] in model_dims
        and hidden_states.dtype == dtypes.bf16
        and topk_ids.dtype == dtypes.i32
        and topk_weights.dtype == dtypes.fp32
        and topk_ids.ndim == 2
        and topk_ids.shape[0] == tokens
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and not hooks.fused_decode_sort_quant_disabled()
    )


def fused_decode_inputs(hidden_states, topk_ids, topk_weights) -> bool:
    """The legacy gate of the direct-scale HIP route-sort/quant kernel, the part that
    reads the call's tensors (`CallFacts.decode_inputs`): `_decode_inputs` with 1 to
    `_FUSED_DECODE_SORT_QUANT_MAX_M` rows of 4096 values."""
    return _decode_inputs(
        hidden_states,
        topk_ids,
        topk_weights,
        max_m=_FUSED_DECODE_SORT_QUANT_MAX_M,
        model_dims=_FUSED_DECODE_SORT_QUANT_MODEL_DIMS,
    ) and _on_arch(GFX950)


def fused_decode_config(
    *,
    global_experts: int,
    topk: int,
    block_m: int,
    quant_type: QuantType,
    q_dtype_a: torch.dtype,
    q_dtype_w: torch.dtype,
    activation: str,
    is_g1u1: bool,
    is_ep: bool,
    need_local_topk_ids: bool,
    run_1stage: bool,
    stage1_is_flydsl: bool,
    hidden_pad: int,
    ksplit: int,
) -> bool:
    """The rest of that gate: the problem and its plan."""
    return (
        (global_experts, topk) in _FUSED_DECODE_SORT_QUANT_ROUTES
        and block_m == 32
        and quant_type == QuantType.per_1x32
        and q_dtype_a == dtypes.fp4x2
        and q_dtype_w == dtypes.fp4x2
        and activation == "silu"
        and is_g1u1
        and not is_ep
        and not need_local_topk_ids
        and not run_1stage
        and stage1_is_flydsl
        and hidden_pad == 0
        # ksplit > 1 makes fused_moe_2stages hand stage 1 unquantized BF16
        # activations (the kernel quantizes inline), so prequantizing here
        # would feed the wrong dtype.
        and ksplit <= 1
    )


def fused_decode_fp8_route(
    global_experts, topk, model_dim, block_m=None, arch=None, tokens=None
) -> bool:
    """The first part of the gate of the fp8 per-1x128 decode sort+quant kernel, scalars
    only, tested before any kwargs are built or tensor is read: an instantiated
    (num_experts, topk, model_dim, block_m) route, or a gfx942 row. Callers test the quant
    type first, inline (`per_1x128` after `quant_remap`), so a call of another format
    pays one comparison and no call. `block_m=None` (the moev2 call facts, read before
    a plan sets it) matches the route's other three values; `arch=None` reads the
    runtime arch, the resolver passes the problem's."""
    if (
        (global_experts, topk, model_dim) in _FUSED_DECODE_SORT_QUANT_FP8_SHAPES
        if block_m is None
        else (global_experts, topk, model_dim, block_m)
        in _FUSED_DECODE_SORT_QUANT_FP8_ROUTES
    ):
        return _on_arch(GFX950) if arch is None else arch == GFX950
    return (
        _asm_fp8.covers(global_experts, topk, model_dim, tokens)
        and block_m in (None, 16, 32)
        and (
            _on_arch(GFX942) and _asm_fp8.enabled() if arch is None else arch == GFX942
        )
    )


def fused_decode_fp8_inputs(
    hidden_states,
    topk_ids,
    topk_weights,
    num_local_tokens=None,
    dispatch_policy=0,
    expert_mask=None,
) -> bool:
    """The tensor part of the gate of the fp8 per-1x128 decode sort+quant kernel
    (`CallFacts.decode_inputs_fp8`): `_decode_inputs` with 1 to
    `_FUSED_DECODE_SORT_QUANT_FP8_MAX_M` rows of a model dim the kernel is built for,
    and the activations 16-byte aligned where they are contiguous (the kernel loads
    them with 16-byte loads and refuses a misaligned pointer; neither pipeline copies
    contiguous activations, while strided ones are copied, which aligns them)."""
    asm = _on_arch(GFX942)
    if asm and (
        num_local_tokens is not None
        or dispatch_policy not in (0, 2)
        or _USE_CK_MOE_SORTING
        or _USE_FLYDSL_MOE_SORTING
        or not _asm_fp8.mask_ok(expert_mask)
    ):
        return False
    max_m, model_dims = (
        _asm_fp8.limits()
        if asm
        else (
            _FUSED_DECODE_SORT_QUANT_FP8_MAX_M,
            _FUSED_DECODE_SORT_QUANT_FP8_MODEL_DIMS,
        )
    )
    return (
        _decode_inputs(
            hidden_states, topk_ids, topk_weights, max_m=max_m, model_dims=model_dims
        )
        and (not hidden_states.is_contiguous() or hidden_states.data_ptr() % 16 == 0)
        and (asm or _on_arch(GFX950))
    )


def fused_decode_fp8_config(
    *,
    q_dtype_a: torch.dtype,
    q_dtype_w: torch.dtype,
    has_a1_scale: bool,
    is_ep: bool,
    run_1stage: bool,
    stage1_is_ck: bool,
    hidden_pad: int,
    ksplit: int,
    arch: str | None = None,
) -> bool:
    """The plan part of that gate, read once `fused_decode_fp8_route` holds: an fp8
    CK 2-stage plan whose stage 1 reads the activations quantized by
    `get_hip_quant(per_1x128)` (dynamic, plain row-major scales)."""
    return (
        q_dtype_a == dtypes.fp8
        and q_dtype_w == dtypes.fp8
        # the kernel derives dynamic scales; a caller's a1_scale stays with the
        # generic quant
        and not has_a1_scale
        and not run_1stage
        # the asm stage 1 reads transposed scales, the others are not fp8 1x128
        and stage1_is_ck
        and hidden_pad == 0
        # ksplit > 1 hands stage 1 the BF16 activations, except on gfx942
        and (
            (ksplit <= 1 and not is_ep)
            or (_on_arch(GFX942) if arch is None else arch == GFX942)
        )
    )


def _fused_decode_sort_buffers(
    tokens: int,
    route_count: int,
    *,
    model_dim: int,
    global_experts: int,
    block_m: int,
    moebuf_dtype: torch.dtype,
    accumulate: bool,
    device: torch.device,
    output: torch.Tensor | None = None,
):
    """The sorted-routing buffers and `moe_buf` of the fused decode sorts (MXFP4 and
    fp8 per-1x128): `sorted_ids` holds the routes plus up to `block_m - 1` pad entries
    for each expert that can be hit, rounded up to `block_m`; `moe_buf` is `output`
    where given, else a new [tokens, model_dim] buffer when stage 2 accumulates, else
    empty."""
    active_experts = min(global_experts, route_count)
    max_sorted = (
        (route_count + active_experts * (block_m - 1) + block_m - 1)
        // block_m
        * block_m
    )
    sorted_ids = torch.empty(max_sorted, dtype=dtypes.i32, device=device)
    sorted_weights = torch.empty(max_sorted, dtype=dtypes.fp32, device=device)
    sorted_expert_ids = torch.empty(
        max_sorted // block_m, dtype=dtypes.i32, device=device
    )
    num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
    if not accumulate:
        moe_buf = torch.empty((0, 0), dtype=moebuf_dtype, device=device)
    elif output is not None:
        moe_buf = output
    else:
        moe_buf = torch.empty((tokens, model_dim), dtype=moebuf_dtype, device=device)
    return sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf


def _inplace_output_usable(output, hidden_states, model_dim, dtype) -> bool:
    """Whether a caller `output` can be the fp8 fused decode sort's `moe_buf`: what
    fused_moe would have allocated, and 16-byte aligned (the kernel zeroes it with
    16-byte stores). That it does not overlap `hidden_states` is fused_moe's entry
    check (`_validate_output_buffer_no_overlap`); the kernel checks it again."""
    return (
        output is not None
        and tuple(output.shape) == (hidden_states.shape[0], model_dim)
        and output.dtype == dtype
        and output.device == hidden_states.device
        and output.is_contiguous()
        and output.data_ptr() % 16 == 0
    )


def _fused_decode_sort_quant_fp8(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    model_dim: int,
    global_experts: int,
    block_m: int,
    moebuf_dtype: torch.dtype,
    accumulate: bool,
    num_local_tokens: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    expert_mask: torch.Tensor | None = None,
):
    """Standard sorted metadata plus the fp8 per-1x128 stage-1 input, in one launch.

    A caller `output` the kernel can zero (`_inplace_output_usable`) is the
    accumulating stage 2's `moe_buf`, so the result needs no copy into it."""
    device = hidden_states.device
    tokens = hidden_states.shape[0]
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
        _fused_decode_sort_buffers(
            tokens,
            topk_ids.numel(),
            model_dim=model_dim,
            global_experts=global_experts,
            block_m=block_m,
            moebuf_dtype=moebuf_dtype,
            accumulate=accumulate or expert_mask is not None,
            device=device,
            output=(
                output
                if _inplace_output_usable(
                    output, hidden_states, model_dim, moebuf_dtype
                )
                else None
            ),
        )
    )
    a1 = torch.empty((tokens, model_dim), dtype=dtypes.fp8, device=device)
    a1_scale = torch.empty((tokens, model_dim // 128), dtype=dtypes.fp32, device=device)
    fwd = (
        functools.partial(_asm_fp8.moe_sort_quant_fp8, expert_mask=expert_mask)
        if _on_arch(GFX942)
        else aiter.fp8_1x128_moe_sort_quant_fwd
    )
    fwd(
        hidden_states,
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        a1,
        a1_scale,
        global_experts,
        block_m,
        num_local_tokens,
    )
    return (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        a1,
        a1_scale,
    )


def _fused_decode_sort_quant(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    model_dim: int,
    global_experts: int,
    block_m: int,
    moebuf_dtype: torch.dtype,
    accumulate: bool,
    compact_scale: bool = False,
    num_local_tokens: torch.Tensor | None = None,
):
    """Return standard sorted metadata plus the pre-quantized stage-1 input."""
    device = hidden_states.device
    tokens = hidden_states.shape[0]
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
        _fused_decode_sort_buffers(
            tokens,
            topk_ids.numel(),
            model_dim=model_dim,
            global_experts=global_experts,
            block_m=block_m,
            moebuf_dtype=moebuf_dtype,
            accumulate=accumulate,
            device=device,
        )
    )
    activation_quant = torch.empty(
        (tokens, model_dim // 2), dtype=dtypes.fp4x2, device=device
    )
    activation_scale_token = torch.empty(
        (tokens, model_dim // 32), dtype=dtypes.fp8_e8m0, device=device
    )
    aiter.mxfp4_moe_sort_quant_fwd(
        hidden_states,
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        activation_quant,
        activation_scale_token,
        global_experts,
        num_local_tokens,
    )
    activation_scale = activation_scale_token
    if not compact_scale:
        activation_scale = mxfp4_moe_sort_fwd(
            activation_scale_token,
            sorted_ids=sorted_ids,
            num_valid_ids=num_valid_ids,
            token_num=tokens,
            cols=model_dim,
        )
    return (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        activation_quant,
        activation_scale,
    )


def _moe_prepare_unsorted_input(
    topk_ids, topk_weights, model_dim, moebuf_dtype, num_local_tokens=None
):
    device = topk_ids.device
    M = topk_ids.shape[0]
    # FLAT/EMSORT kernels zero their own output rows on-device and publish a
    # dispatch stamp just past the rows. The EMSORT stack zeroes O from 8 leader
    # TGs (idy 504..511) and each leader writes its own 8-byte stamp slot, so the
    # region is 8 slots x 8 bytes = 64 bytes. We over-allocate as a flat byte
    # buffer and expose only the row part.
    #
    # The trailing region does not need initialisation: every slot is rewritten
    # by a leader each dispatch before a waiter accepts it.
    elem_size = torch.empty(0, dtype=moebuf_dtype).element_size()
    row_bytes = M * model_dim * elem_size
    flag_bytes = 64
    flat_buf = torch.empty(row_bytes + flag_bytes, dtype=torch.uint8, device=device)
    moe_buf = flat_buf[:row_bytes].view(moebuf_dtype).view(M, model_dim)
    topk_ids_i32 = (
        topk_ids
        if topk_ids.dtype == dtypes.i32 and topk_ids.is_contiguous()
        else topk_ids.to(dtypes.i32).contiguous()
    )
    topk_weights_f32 = (
        topk_weights
        if topk_weights.dtype == dtypes.fp32 and topk_weights.is_contiguous()
        else topk_weights.to(dtypes.fp32).contiguous()
    )
    # sorted_expert_ids is unread; alias topk_ids so the pointer is valid.
    # XC is one dword. A CUDA num_local_tokens is that storage. Otherwise the
    # pointer is null (no allocation, no store) and the kernel keeps kernarg
    # token_cnt, which is M.
    if isinstance(num_local_tokens, torch.Tensor) and num_local_tokens.is_cuda:
        num_valid_ids = num_local_tokens
    else:
        num_valid_ids = torch.empty(0, dtype=dtypes.i32, device=device)
    return topk_ids_i32, topk_weights_f32, topk_ids_i32, num_valid_ids, moe_buf


def _adaptive_output_usable(output, M, model_dim, dtype, device):
    """Whether a caller ``output`` can be the adaptive sort's atomic moe_buf.

    The BM16 sort zeroes moe_buf with 4-byte stores, so the buffer has to be
    4-byte aligned on top of matching what fused_moe would have allocated.
    """
    return (
        output is not None
        and tuple(output.shape) == (M, model_dim)
        and output.dtype == dtype
        and output.device == device
        and output.is_contiguous()
        and output.data_ptr() % 4 == 0
    )


def _adaptive_moe_sort(
    topk_ids,
    topk_weights,
    num_experts,
    topk,
    block_size,
    model_dim,
    *,
    atomic=False,
    emit_aux=False,
    skip_quant=False,
    moebuf_dtype=dtypes.bf16,
    num_local_tokens=None,
    output=None,
):
    device = topk_ids.device
    M = topk_ids.shape[0]
    BM = block_size
    max_sorted = aux_sort_capacity(M, topk, num_experts, BM)

    sorted_token_ids = torch.empty(max_sorted, dtype=dtypes.i32, device=device)
    sorted_expert_ids = torch.empty(max_sorted // BM, dtype=dtypes.i32, device=device)
    num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
    sorted_weights = torch.empty(max_sorted, dtype=dtypes.fp32, device=device)
    reverse_sorted = torch.empty(M * topk, dtype=dtypes.i32, device=device)
    m_indices = torch.empty(max_sorted, dtype=dtypes.i32, device=device)
    if atomic and _adaptive_output_usable(output, M, model_dim, moebuf_dtype, device):
        # The sort kernel zeroes (BM16) or we zero below (other BM) whatever buffer
        # it is handed, so a caller output can stand in for moe_buf: stage2
        # accumulates straight into it and _return_output skips the copy.
        moe_buf = output
    elif atomic:
        moe_buf = torch.empty((M, model_dim), dtype=moebuf_dtype, device=device)
    else:
        moe_buf = torch.empty((0, 0), dtype=moebuf_dtype, device=device)
    # BM16 sort fuses output zeroing; three-stage sort only sorts.
    # Atomic GEMM2 needs a zeroed destination on every invocation.
    if atomic and BM != 16:
        moe_buf.zero_()
    empty_bf16 = _empty_bf16(device)
    bf16_zero = moe_buf if (atomic and (BM == 16 or skip_quant)) else empty_bf16

    # threestage-sort scratch (prologue==1). Previously allocated via
    # torch::empty inside the kernel; now passed in so the C++ TU is torch-free.
    # Size = NE*kSplitSortCtas + NE int32; kSplitSortCtas=16 mirrors
    # csrc/kernels/mxfp4_moe/moe_aux/codegen/mxfp4_moe_aux_dispatch.h.
    sort3stage_ws = (
        torch.empty(0, dtype=dtypes.i32, device=device)
        if BM == 16 or skip_quant
        else torch.empty(num_experts * 17, dtype=dtypes.i32, device=device)
    )

    aiter.mxfp4_moe_sort(
        topk_ids=topk_ids,
        topk_weight=topk_weights,
        sorted_token_ids=sorted_token_ids,
        sorted_expert_ids=sorted_expert_ids,
        cumsum_tensor=num_valid_ids,
        reverse_sorted=reverse_sorted,
        sorted_weights=sorted_weights,
        m_indices=m_indices,
        bf16_zero_out=bf16_zero,
        bf16_zero_workspace=empty_bf16,
        sort3stage_ws=sort3stage_ws,
        M_logical=M,
        NE=num_experts,
        TOPK=topk,
        D_HIDDEN=model_dim,
        D_INTER=1,  # (void)D_INTER in the sort path; unused
        MB=BM,
        prologue=0 if BM == 16 or skip_quant else 1,
        num_local_tokens=num_local_tokens,
    )
    std = (sorted_token_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf)
    if emit_aux:
        return (*std, m_indices, reverse_sorted)
    return std


def unsorted_routes_inputs(topk_ids, topk_weights, global_experts) -> bool:
    """`CallFacts.unsorted_routes`: legacy's conditions on the call's routing tensors
    for an MXMOE stage 1 that routes the call itself: int32 ids and fp32 weights,
    contiguous, and no more routes than experts (both GEMM grids are sized for a block
    per expert)."""
    return (
        topk_ids.numel() <= global_experts
        and topk_ids.dtype == dtypes.i32
        and topk_weights.dtype == dtypes.fp32
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    )


def unsorted_routes(topk_ids, model_dim, dtype, output=None):
    """The sort outputs, unfilled, for GEMM1 to write in place of the BM16 sort:
    sorted block b is route b alone, so sorted_expert_ids is topk_ids itself.
    Returns (sorted_token_ids, sorted_weights, sorted_expert_ids, num_valid_ids,
    moe_buf); GEMM1 also zeroes moe_buf, which a usable ``output`` stands in for.
    """
    device = topk_ids.device
    M = topk_ids.shape[0]
    rows = topk_ids.numel() * 16
    if _adaptive_output_usable(output, M, model_dim, dtype, device):
        moe_buf = output
    else:
        moe_buf = torch.empty((M, model_dim), dtype=dtype, device=device)
    return (
        torch.empty(rows, dtype=dtypes.i32, device=device),
        torch.empty(rows, dtype=dtypes.fp32, device=device),
        topk_ids.view(-1),
        torch.empty(2, dtype=dtypes.i32, device=device),
        moe_buf,
    )


@functools.cache
def _mxfp4_aux_instance_supported(experts, topk, hidden, block_m, zero_init):
    return _mxfp4_moe_sort_internal_is_supported(
        experts, topk, hidden, block_m, zero_init
    )


def _moe_sorting_impl(
    topk_ids,
    topk_weights,
    num_experts,
    model_dim,
    moebuf_dtype,
    block_size,
    expert_mask,
    num_local_tokens,
    dispatch_policy,
    use_opus,
    return_local_topk_ids=False,
    accumulate=True,
    output_aux=False,
    output=None,
):
    device = topk_ids.device
    M, topk = topk_ids.shape

    if (
        output_aux
        and expert_mask is None
        and not _aux_uses_opus(output_aux, block_size, M * topk, num_experts)
        and _mxfp4_aux_instance_supported(
            num_experts, topk, model_dim, block_size, accumulate
        )
        and _MOE_SORT_BACKEND not in ("opus", "ck")
        # only the BM16 (prologue 0) sort reads num_local_tokens
        and (num_local_tokens is None or block_size == 16)
    ):
        # adaptive (fused) sort emits the a4w4 extras (m_indices + reverse_sorted)
        # plus the atomic zero-init; opus single-pass aux is the env-gated fallback.
        # It has no expert_mask support, so EP always takes the Opus aux sort.
        # A suitable caller `output` becomes moe_buf (stage2 accumulates in place);
        # otherwise the sort allocates its own and _return_output copies.
        return _adaptive_moe_sort(
            topk_ids,
            topk_weights,
            num_experts,
            topk,
            block_size,
            model_dim,
            atomic=accumulate,
            emit_aux=True,
            moebuf_dtype=moebuf_dtype,
            num_local_tokens=num_local_tokens,
            output=output,
        )

    max_num_tokens_padded = int(topk_ids.numel() + num_experts * block_size - topk)
    max_num_m_blocks = int((max_num_tokens_padded + block_size - 1) // block_size)
    max_num_tokens_padded = max_num_m_blocks * block_size
    sorted_ids = torch.empty(max_num_tokens_padded, dtype=dtypes.i32, device=device)
    sorted_weights = torch.empty(
        max_num_tokens_padded, dtype=dtypes.fp32, device=device
    )
    sorted_expert_ids = torch.empty(max_num_m_blocks, dtype=dtypes.i32, device=device)
    num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
    # moe_buf shape depends on the downstream stage2 path:
    #  - accumulate (or EP w/ expert_mask): stage2 atomically accumulates into [M, model_dim].
    #  - else (FlyDSL stage2 reduce mode without mask, or the non-atomic
    #    output_aux scatter, which writes every output row itself): caller owns
    #    the intermediate; allocate a placeholder here.
    # A caller buffer can stand in: the sort kernel zeroes what it is handed.
    if accumulate or (expert_mask is not None and not output_aux):
        moe_buf = (
            output
            if output is not None
            else torch.empty((M, model_dim), dtype=moebuf_dtype, device=device)
        )
    else:
        moe_buf = torch.empty((0, 0), dtype=moebuf_dtype, device=device)
    local_topk_ids = torch.empty_like(topk_ids) if return_local_topk_ids else None
    if return_local_topk_ids:
        # CK sorting does not emit local ids; use Opus so callers do not need a slow
        # Python-side remap or a hard failure when local expert ids are required.
        use_opus = True

    aux_m_indices = None
    aux_reverse_sorted = None
    if output_aux:
        use_opus = True
        dispatch_policy = (
            0 if _aux_uses_opus(output_aux, block_size, M * topk, num_experts) else 1
        )
        aux_m_indices = torch.empty(
            max_num_tokens_padded, dtype=dtypes.i32, device=device
        )
        aux_reverse_sorted = torch.empty(M * topk, dtype=dtypes.i32, device=device)

    if use_opus:
        ws_size = aiter.moe_sorting_opus_workspace_bytes(
            M, num_experts, topk, dispatch_policy, topk_ids.get_device()
        )
        workspace = (
            torch.empty(ws_size, dtype=torch.uint8, device=device)
            if ws_size > 0
            else None
        )
        aiter.moe_sorting_opus_fwd(
            topk_ids,
            topk_weights,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            num_experts,
            int(block_size),
            expert_mask,
            num_local_tokens,
            workspace,
            dispatch_policy,
            local_topk_ids,
            aux_m_indices,
            aux_reverse_sorted,
        )
    else:
        aiter.moe_sorting_fwd(
            topk_ids,
            topk_weights,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            num_experts,
            int(block_size),
            expert_mask,
            num_local_tokens,
            dispatch_policy,
        )
    ret = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf)
    if output_aux:
        ret = (*ret, aux_m_indices, aux_reverse_sorted)
    if return_local_topk_ids:
        return (*ret, local_topk_ids)
    return ret


def _flydsl_moe_sorting(
    topk_ids,
    topk_weights,
    num_experts,
    model_dim,
    moebuf_dtype,
    block_size,
    expert_mask,
    num_local_tokens,
    accumulate=True,
    output=None,
    herd_topk=0,
    herd_routed_scaling_factor=1.0,
):
    """FlyDSL sorting dispatch -- called outside torch_compile_guard."""
    from aiter.ops.flydsl.moe_sorting import flydsl_moe_sorting_fwd

    device = topk_ids.device
    M, topk = topk_ids.shape
    topk = herd_topk or topk
    max_num_tokens_padded = int(M * topk + num_experts * block_size - topk)
    max_num_m_blocks = int((max_num_tokens_padded + block_size - 1) // block_size)
    max_num_tokens_padded = max_num_m_blocks * block_size
    sorted_ids = torch.empty(max_num_tokens_padded, dtype=dtypes.i32, device=device)
    sorted_weights = torch.empty(
        max_num_tokens_padded, dtype=dtypes.fp32, device=device
    )
    sorted_expert_ids = torch.empty(max_num_m_blocks, dtype=dtypes.i32, device=device)
    num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
    # moe_buf shape mirrors _moe_sorting_impl: full [M, model_dim] when stage2
    # accumulates (or EP w/ expert_mask), else a (0,0) placeholder for FlyDSL
    # stage2 reduce mode. The kernel no-ops its zero pass on an empty buffer
    # (moe_buf_elems == 0), so reduce mode skips zeroing the [M, model_dim]
    # buffer entirely — the caller owns the [M, topk, model_dim] intermediate.
    # As in _moe_sorting_impl, a caller buffer can stand in.
    if (expert_mask is not None) or accumulate:
        moe_buf = (
            output
            if output is not None
            else torch.empty((M, model_dim), dtype=moebuf_dtype, device=device)
        )
    else:
        moe_buf = torch.empty((0, 0), dtype=moebuf_dtype, device=device)

    ret = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf)
    if herd_topk:
        from aiter.ops.flydsl.moe_sorting import flydsl_moe_sorting_herd

        kept_ids, kept_weights = flydsl_moe_sorting_herd(
            topk_ids,
            topk_weights,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            num_experts,
            int(block_size),
            herd_routed_scaling_factor,
        )
        return (*ret, kept_ids, kept_weights)
    flydsl_moe_sorting_fwd(
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        num_experts,
        int(block_size),
        expert_mask,
        num_local_tokens,
    )
    return ret


def _flydsl_moe_sorting_onewg(topk_ids, topk_weights, num_experts, block_size):
    """One-workgroup FlyDSL sort (E == 128, M <= 512, no output clearing); None when the shape is not covered.

    The order of the (token, slot) pairs inside one expert is unspecified; see ``moe_sorting(unordered=True)``.
    """
    from aiter.ops.flydsl.kernels.moe_sorting_onewg import (
        moe_sorting_onewg,
        onewg_supported,
    )

    M, topk = topk_ids.shape
    if not (
        topk_ids.dtype == dtypes.i32
        and topk_weights.dtype == dtypes.fp32
        and topk_ids.is_cuda
        and topk_weights.device == topk_ids.device
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and onewg_supported(M, num_experts, topk, block_size)
    ):
        return None
    device = topk_ids.device
    # same capacity contract as _moe_sorting_impl / _flydsl_moe_sorting
    max_num_tokens_padded = int(M * topk + num_experts * block_size - topk)
    max_num_m_blocks = int((max_num_tokens_padded + block_size - 1) // block_size)
    max_num_tokens_padded = max_num_m_blocks * block_size
    sorted_ids = torch.empty(max_num_tokens_padded, dtype=dtypes.i32, device=device)
    sorted_weights = torch.empty(
        max_num_tokens_padded, dtype=dtypes.fp32, device=device
    )
    sorted_expert_ids = torch.empty(max_num_m_blocks, dtype=dtypes.i32, device=device)
    num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
    moe_sorting_onewg(
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        num_experts,
        block_size,
    )
    return sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids


def moe_sorting(
    topk_ids,
    topk_weights,
    num_experts,
    model_dim,
    moebuf_dtype,
    block_size=BLOCK_SIZE_M,
    expert_mask=None,
    num_local_tokens=None,
    dispatch_policy=0,
    return_local_topk_ids=False,
    accumulate=True,
    flat: AsmMoeMode | int = AsmMoeMode.SORTED,
    output_aux=False,
    output=None,
    unordered=False,
    impl=None,
):
    """Sort ``topk_ids`` into the padded per-expert layout the MoE GEMMs consume.

    ``impl``: called in place of this module's ``_moe_sorting_impl`` (None: that one).

    ``unordered=True`` (with ``accumulate=False``, no EP mask, E == 128, M <= 512, gfx950) lets the sort use the
    one-workgroup kernel; the order of the pairs inside an expert is then unspecified and may vary from run to
    run (callers must give every (token, slot) pair its own output row), and every id must be in ``[0, E)``.
    """
    # The sorters read packed tensors and ignore strides.
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    if expert_mask is not None:
        expert_mask = expert_mask.contiguous()
    asm_mode = AsmMoeMode(flat)
    if (
        unordered
        and not accumulate
        and dispatch_policy == 0
        and not _USE_CK_MOE_SORTING
        and expert_mask is None
        and num_local_tokens is None
        and not return_local_topk_ids
        and not output_aux
        and asm_mode.requires_host_sort
    ):
        # The caller does not depend on the row order inside an expert (every (token, slot) pair owns its own
        # output row): E == 128 up to 512 tokens sorts in one workgroup, 2-3x faster than the multi-phase sorts.
        sorted_out = _flydsl_moe_sorting_onewg(
            topk_ids, topk_weights, num_experts, block_size
        )
        if sorted_out is not None:
            return (
                *sorted_out,
                torch.empty((0, 0), dtype=moebuf_dtype, device=topk_ids.device),
            )
    if (
        not _USE_CK_MOE_SORTING
        and _USE_FLYDSL_MOE_SORTING
        and not return_local_topk_ids
        and asm_mode.requires_host_sort
        and not output_aux
        and dispatch_policy == 0
    ):
        return _flydsl_moe_sorting(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            accumulate=accumulate,
            output=output,
        )
    # FLAT kernel: in-kernel routing (manifest flat=1 or flat=2); pass through unsorted topk.
    # `output` cannot be written in place: FLAT needs extra bytes appended to moe_buf.
    if not asm_mode.requires_host_sort:
        assert output is None, "FLAT over-allocates moe_buf; the caller copies"
        return _moe_prepare_unsorted_input(
            topk_ids,
            topk_weights,
            model_dim,
            moebuf_dtype,
            num_local_tokens,
        )
    try:
        return (_moe_sorting_impl if impl is None else impl)(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            use_opus=not _USE_CK_MOE_SORTING,
            return_local_topk_ids=return_local_topk_ids,
            accumulate=accumulate,
            output_aux=output_aux,
            output=output,
        )
    except Exception as e:
        logger.error(f"Error in moe_sorting: {e}")
        max_num_tokens_padded = int(
            topk_ids.numel() + num_experts * block_size - topk_ids.shape[1]
        )
        topk = topk_ids.shape[1]
        logger.error(
            f"Moe_sorting info: {max_num_tokens_padded=} {block_size=} {num_experts=} {topk=} {topk_ids.shape=}"
        )
        raise


def _empty_bf16(device):
    return torch.empty((0,), dtype=dtypes.bf16, device=device)


def fp4_sort_scratch(
    stage2: Callable,
    ids: torch.Tensor,
    model_dim: int,
    dtype: torch.dtype,
    num_local_tokens: torch.Tensor | None,
) -> torch.Tensor | None:
    """Let the ordinary Opus sort zero a small A4W4 or A8W4 reduction buffer.

    A separate route check costs more than the writes up to 1 MiB on gfx950.
    The sort clears only local tokens, so leave padded calls to the row check.
    """
    if (
        _USE_CK_MOE_SORTING
        or _USE_FLYDSL_MOE_SORTING
        or num_local_tokens is not None
        or not 0 < ids.numel() * model_dim * dtype.itemsize <= 1 << 20
    ):
        return None
    from .flydsl import _flydsl_stage2_wrapper, _flydsl_v2_stage2_wrapper

    if getattr(stage2, "func", stage2) not in (
        _flydsl_stage2_wrapper,
        _flydsl_v2_stage2_wrapper,
    ):
        return None
    return torch.empty(
        (ids.shape[0], ids.shape[1] * model_dim), dtype=dtype, device=ids.device
    )


class Sorted(NamedTuple):
    """`run.values["sorted"]`: the sort's routing. `topk_ids`: the ids the stages read
    (the rank-local ones where the sort wrote them); `moe_buf`: the sort's output buffer
    (empty where no stage accumulates into it); `m_indices`, `reverse_sorted`: the
    auxiliary outputs of `sort.aux`; `out`: the buffer the plan writes its output into
    (`_sorted` sets it). For small A4W4 and A8W4 reductions `moe_buf` holds
    `zeroed_routes` instead of the final output."""

    ids: torch.Tensor
    weights: torch.Tensor
    expert_ids: torch.Tensor
    num_valid: torch.Tensor
    topk_ids: torch.Tensor | None = None
    moe_buf: torch.Tensor | None = None
    m_indices: torch.Tensor | None = None
    reverse_sorted: torch.Tensor | None = None
    out: torch.Tensor | None = None
    zeroed_routes: torch.Tensor | None = None


def call_params(run) -> tuple[bool, bool]:
    """`route_reduce` and `local_topk_ids` of `run`'s plan, which `resolver.for_call`
    sets on every `per_1x32` 2-stage plan; other plans use neither."""
    if run.c.quant_type != QuantType.per_1x32 or run.metadata.run_1stage:
        return False, False
    return run.plan.params["route_reduce"], run.plan.params["local_topk_ids"]


def _sorted(run, routing):
    """After the sort: legacy's statements up to its first stage; hands on `routing`
    with `out`. A 2-stage plan writes its output into the sort's buffer, or into the
    caller's output or a new one where the sort hands back none. A zero-token 2-stage
    call is done here, before the tuned lookup (`after_sort`) and any launch, as
    `fused_moe_2stages` returns; it hands on `out` itself."""
    c = run.c
    _opus_a8w4.check_route_bucket_metadata(run.metadata, routing.expert_ids, logger)
    two_stage = not run.metadata.run_1stage
    run.done = two_stage and run.token_num == 0
    if run.after_sort is not None and not run.done:
        run.after_sort()
    out = routing.moe_buf
    if two_stage and (out.numel() == 0 or routing.zeroed_routes is not None):
        out = (
            c["output"]
            if c["output"] is not None
            else torch.empty(
                (run.token_num, c.model_dim), dtype=run.dtype, device=run.device
            )
        )
    run.values["sorted"] = routing._replace(out=out)
    if run.done:
        run.values["out"] = out


def presorted_routing(run, accumulate) -> Sorted | None:
    """The routing of the presort the call consumed (`Run.presorted`) where legacy's
    `match_presorted_moe` takes it in place of the auxiliary sort, else None, with
    legacy's warning where it ignores a presort. `accumulate`: GEMM2 accumulates into
    the output, which then starts zeroed: the caller's output where 4-byte aligned (the
    atomics fault on an odd bf16 element), else a new buffer, zeroed unless the caller
    zeroed this very output (`moe_buf_zeroed` with its `moe_buf_ptr`); a new buffer
    may reuse a freed block at that address, so it is always zeroed."""
    c = run.c
    output, topk_ids = c["output"], c["topk_ids"]
    presorted = match_presorted_moe(
        run.presorted,
        topk_ids,
        c["topk_weight"],
        block_m=run.metadata.block_m,
        num_experts=c.global_E,
        topk=c.topk,
        stage_block_m=run.block_size_M,
        expert_mask=c["expert_mask"],
        num_local_tokens=c["num_local_tokens"],
        output=output,
    )
    if presorted is None:
        return None
    if accumulate:
        in_place = output is not None and output.data_ptr() % 4 == 0
        moe_buf = (
            output
            if in_place
            else torch.empty((c.M, c.model_dim), dtype=c.dtype, device=topk_ids.device)
        )
        if not (
            in_place
            and presorted.get("moe_buf_zeroed")
            and int(presorted.get("moe_buf_ptr", 0)) == output.data_ptr()
        ):
            moe_buf.zero_()
    else:
        moe_buf = torch.empty((0, 0), dtype=c.dtype, device=topk_ids.device)
    return Sorted(
        presorted["sorted_token_ids"],
        presorted["sorted_weights"],
        presorted["sorted_expert_ids"],
        presorted["num_valid_ids"],
        topk_ids,
        moe_buf,
        presorted["m_indices"],
        presorted["reverse_sorted"],
    )


class Sort(Segment):
    name = "sort"
    flat = False  # the FLAT pass-through (`SortFlat`)
    post_reduce = False  # the post-reduction sort (`SortPostReduce`)
    covers = (Op.SORT, Op.SORT)
    structure_params = frozenset({"block_m"})
    capabilities = (
        Cap(
            features=frozenset(
                {
                    "ep_mask",
                    "num_local_tokens",
                    "doweight_stage1",
                    "act_scales",
                    "a1_scale",
                    "bias1",
                    "bias2",
                }
            ),
            pads=True,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe", "tuned_table"}),
            shared=True,
        ),
    )

    def reads(self, p):
        return ()

    def produces(self, p, params):
        return Buf("sorted", None, block_m=params.get("block_m"))

    def default_params(self, p):
        """No params of its own: it sorts at the plan's `block_m`, which the stage 1 sets."""
        return Params() if self.reach == "ranked" else None

    def run(
        self,
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask,
        num_local_tokens,
        dispatch_policy,
        output,
        accumulate=True,
        return_local_topk_ids=False,
    ):
        kwargs = {"return_local_topk_ids": True} if return_local_topk_ids else {}
        return hooks.sort_impl(moe_sorting)(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            accumulate=accumulate,
            output=output,
            **kwargs,
        )

    def execute(self, run, params):
        c = run.c
        route_reduce, local_topk_ids = call_params(run)
        scratch = None
        if (
            route_reduce
            and run.q_dtype_a in (dtypes.fp4x2, dtypes.fp8)
            and c["w1"].dtype == dtypes.fp4x2
            # Legacy sorts into no scratch where a stage 2 replaces the plan's own
            # (`local.with_stage2`).
            and "wraps" not in run.plan.starting(Op.GEMM2).params
        ):
            scratch = fp4_sort_scratch(
                run.metadata.stage2,
                c["topk_ids"],
                c.model_dim,
                c.dtype,
                c["num_local_tokens"],
            )
        sorting_ret = self.run(
            c["topk_ids"],
            c["topk_weight"],
            c.global_E,
            c.model_dim,
            c.dtype,
            run.block_size_M,
            c["expert_mask"],
            c["num_local_tokens"],
            c["moe_sorting_dispatch_policy"],
            scratch if scratch is not None else c["output"],
            accumulate=not route_reduce or scratch is not None,
            return_local_topk_ids=local_topk_ids,
        )
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
            sorting_ret[:5]
        )
        _sorted(
            run,
            Sorted(
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                sorting_ret[5] if local_topk_ids else c["topk_ids"],
                moe_buf,
                zeroed_routes=scratch,
            ),
        )


class SortAux(Sort):
    """The sort with the MXFP4 auxiliary outputs (`m_indices`, `reverse_sorted`), or
    no launch where the presort the call consumed matches (`presorted_routing`)."""

    name = "sort.aux"

    def produces(self, p, params):
        return Buf("sorted", None, rows="aux_sorted", block_m=params.get("block_m"))

    def run(
        self,
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask,
        num_local_tokens,
        output_aux,
        accumulate,
        output,
        return_local_topk_ids=False,
    ):
        kwargs = {"return_local_topk_ids": True} if return_local_topk_ids else {}
        return hooks.sort_impl(moe_sorting)(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            accumulate=accumulate,
            output_aux=output_aux,
            output=output,
            **kwargs,
        )

    def execute(self, run, params):
        c = run.c
        metadata = run.metadata
        stage2_kwargs = metadata.stage2.keywords
        kernel_name2 = stage2_kwargs.get("kernelName2") or stage2_kwargs.get(
            "kernelName", ""
        )
        is_opus = run.stage2_func is _opus_a8w4.opus_a8w4_stage2_wrapper
        g2 = None if is_opus else parse_g2_kname_any(kernel_name2)
        if c["expert_mask"] is not None and (is_opus or not g2["v2"]):
            raise NotImplementedError(
                f"MXMOE GEMM2 {kernel_name2!r} does not support expert-parallel; "
                "use a flydsl_moe2_layout_ GEMM2."
            )
        atomic = (
            not _opus_a8w4.stage2_uses_route_reduce(metadata.stage2)
            if is_opus
            else g2["atomic"]
        )
        route_reduce, local_topk_ids = call_params(run)
        presorted = presorted_routing(run, atomic and not route_reduce)
        if presorted is not None:
            _sorted(run, presorted)
            return
        sorting_ret = self.run(
            c["topk_ids"],
            c["topk_weight"],
            c.global_E,
            c.model_dim,
            c.dtype,
            run.block_size_M,
            c["expert_mask"],
            c["num_local_tokens"],
            output_aux=metadata.output_aux,
            accumulate=atomic and not route_reduce,
            output=c["output"],
            return_local_topk_ids=local_topk_ids,
        )
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            m_indices,
            reverse_sorted,
        ) = sorting_ret[:7]
        _sorted(
            run,
            Sorted(
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                sorting_ret[7] if local_topk_ids else c["topk_ids"],
                moe_buf,
                m_indices,
                reverse_sorted,
            ),
        )


class SortFlat(Sort):
    """The FLAT pass-through: the 1-stage FLAT kernels route in the kernel, so the topk
    ids and weights go in the sorted slots and `moe_buf` has 8 spare bytes. Like the
    legacy FLAT sort, it drops `expert_mask` (todo 5.25); a CUDA `num_local_tokens`
    goes in the `num_valid_ids` slot.
    """

    name = "sort.flat"
    reach = "tuned"
    flat = True

    def produces(self, p, params):
        return Buf("sorted", None, rows="flat", block_m=params.get("block_m"))

    def run(
        self,
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask,
        num_local_tokens,
        dispatch_policy,
        output,
        flat=AsmMoeMode.NO_SORT,
    ):
        return hooks.sort_impl(moe_sorting)(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            flat=flat,
            output=output,
        )

    def execute(self, run, params):
        c = run.c
        asm_mode = AsmMoeMode(run.metadata.flat)
        requires_host_sort = asm_mode.requires_host_sort
        flat = {} if requires_host_sort else {"flat": asm_mode}
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
            self.run(
                c["topk_ids"],
                c["topk_weight"],
                c.global_E,
                c.model_dim,
                c.dtype,
                run.block_size_M,
                c["expert_mask"],
                c["num_local_tokens"],
                c["moe_sorting_dispatch_policy"],
                c["output"] if requires_host_sort else None,
                **flat,
            )
        )
        _sorted(
            run,
            Sorted(
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                c["topk_ids"],
                moe_buf,
            ),
        )


class SortPostReduce(Sort):
    """The sort of the 1-stage post-reduction kernels (`flat=3`): host-sorted as
    `sort`, but into an empty buffer without accumulating, which also skips the EP
    zero-fill. The kernel writes one partial per route and its reduction overwrites
    every row of the output, the caller's or a new one, which it hands on as
    `moe_buf`."""

    name = "sort.post_reduce"
    reach = "tuned"
    post_reduce = True

    def produces(self, p, params):
        return Buf("sorted", None, rows="post_reduce", block_m=params.get("block_m"))

    def run(
        self,
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask,
        num_local_tokens,
        dispatch_policy,
        output,
    ):
        return hooks.sort_impl(moe_sorting)(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            accumulate=False,
            flat=AsmMoeMode.POST_REDUCE,
            output=output,
        )

    def execute(self, run, params):
        c = run.c
        device = c["topk_ids"].device
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, _ = self.run(
            c["topk_ids"],
            c["topk_weight"],
            c.global_E,
            c.model_dim,
            c.dtype,
            run.block_size_M,
            c["expert_mask"],
            c["num_local_tokens"],
            c["moe_sorting_dispatch_policy"],
            torch.empty((0, 0), dtype=c.dtype, device=device),
        )
        moe_buf = c["output"]
        if moe_buf is None:
            moe_buf = torch.empty((c.M, c.model_dim), dtype=c.dtype, device=device)
        _sorted(
            run,
            Sorted(
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                c["topk_ids"],
                moe_buf,
            ),
        )


class SortQuantA1(Sort):
    """The decode sort fused with the MXFP4 quantization of the activations
    (`_fused_decode_sort_quant`): one launch for the sort and `quant.a1`. No path lists
    it and the resolver never picks it: `resolver.for_call` puts it in place of both
    where legacy's gate passes for the call (`fused_decode_inputs` and
    `fused_decode_config`). GEMM1 reads its sorted routing, a side output."""

    name = "sort.quant_a1"
    covers = (Op.SORT, Op.QUANT_A1)

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("tokens", scale_spec(QuantType.per_1x32, dtypes.fp4x2))

    def side_outputs(self, p, params):
        return (super().produces(p, params),)

    def run(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        model_dim,
        global_experts,
        block_m,
        moebuf_dtype,
        accumulate,
        num_local_tokens,
    ):
        return _fused_decode_sort_quant(
            hidden_states,
            topk_ids,
            topk_weights,
            model_dim=model_dim,
            global_experts=global_experts,
            block_m=block_m,
            moebuf_dtype=moebuf_dtype,
            accumulate=accumulate,
            compact_scale=False,
            num_local_tokens=num_local_tokens,
        )

    def execute(self, run, params):
        c = run.c
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            a1,
            a1_scale,
        ) = self.run(
            c["hidden_states"],
            c["topk_ids"],
            c["topk_weight"],
            c.model_dim,
            c.global_E,
            run.block_size_M,
            c.dtype,
            not call_params(run)[0],
            c["num_local_tokens"],
            **(
                {"output": c["output"], "expert_mask": c["expert_mask"]}
                if self.takes_output
                else {}
            ),
        )
        _sorted(
            run,
            Sorted(
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                c["topk_ids"],
                moe_buf,
            ),
        )
        run.values["tokens"] = (a1, a1_scale)

    # whether `run` takes the caller's output as its moe_buf, as legacy passes it
    takes_output = False


SORT_QUANT_A1 = SortQuantA1()


class SortQuantA1Fp8(SortQuantA1):
    """The decode sort fused with the fp8 per-1x128 quantization of the activations
    (`_fused_decode_sort_quant_fp8`), for a CK stage 1. Like `sort.quant_a1`, no path
    lists it: `resolver.for_call` puts it in place of `sort` and `quant.a1` where
    `fused_decode_fp8_route`, `fused_decode_fp8_inputs` and `fused_decode_fp8_config`
    pass."""

    name = "sort.quant_a1_fp8"
    takes_output = True

    def produces(self, p, params):
        return Buf("tokens", scale_spec(QuantType.per_1x128, dtypes.fp8))

    def run(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        model_dim,
        global_experts,
        block_m,
        moebuf_dtype,
        accumulate,
        num_local_tokens,
        output=None,
        expert_mask=None,
    ):
        return _fused_decode_sort_quant_fp8(
            hidden_states,
            topk_ids,
            topk_weights,
            model_dim=model_dim,
            global_experts=global_experts,
            block_m=block_m,
            moebuf_dtype=moebuf_dtype,
            accumulate=accumulate,
            num_local_tokens=num_local_tokens,
            output=output,
            expert_mask=expert_mask,
        )


SORT_QUANT_A1_FP8 = SortQuantA1Fp8()
