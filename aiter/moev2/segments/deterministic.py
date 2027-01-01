# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Deterministic mode (`fused_moe(deterministic=True)`): the fixed pipelines legacy
`_fused_moe_impl` runs ahead of its dispatch, and the segments that run them on v2.

Legacy picks a pipeline by the weights (`deterministic_pipeline`), after checks that
raise for what the mode does not run: bf16 weights on gfx942 (`BF16`: the FlyDSL a16w16
whole MoE `deterministic_bf16_moe`), FP8 weights with block or per-channel scales on
gfx942 (`FP8`: the gfx942 FlyDSL prefill pipeline) and MXFP4 weights with MXFP8
activations on gfx950 (`MXFP4`: FlyDSL a8w4 2-stage, its stage 2 reducing the top-k
partials in slot order). It reads no tuned row for the call, and logs no lookup but the
one `fused_moe_2stages` makes after the sort of an MXFP4 call. The checks, the tile
choices and the legacy metadata live here; `aiter.fused_moe` imports them.

On v2 the call fact `CallFacts.deterministic` (`call_pipeline`) holds the pipeline and
the tile its token count picks, and `LocalDispatch` resolves the pipeline's structure
(`STRUCTURES`) with its segments' default params, without the key's lookup
(`resolver.default_plan`): `impl.deterministic` runs the BF16 whole graph, the gfx942
FlyDSL prefill segments (`segments.flydsl_gfx942`) the FP8 pipeline's config, and
`flydsl.gemm1_deterministic` and `flydsl.gemm2_deterministic` the MXFP4 stages. No
problem without the fact takes the deterministic segments, so neither the ranking nor a
tuned row reaches them (`reach = "deterministic"`).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools
from dataclasses import replace

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.fhmoe_contract import FHMOE_BUFFER_MAX_BYTES
from aiter.fused_moe_registry import (
    make_fused_moe_impl_kernel_name,
    resolve_fused_moe_impl,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import activation_clamp

from ..archs import GFX942, GFX950
from ..execute.metadata import MOEMetadata
from ..policy import quant_remap
from ..shapes import get_inter_dim
from .base import RUNTIME_CLAMPS, Params, with_clamps
from .ck import a16w16_caps
from .defaults import default_nt
from .flydsl import (
    _flydsl_mxfp4_layout_is_compatible,
    _flydsl_stage1_wrapper,
    _flydsl_stage2_wrapper,
    _needs_swiglu_bias_support,
)
from .full_impl import FullImpl
from .mxfp4 import FlydslGemm1, FlydslGemm2, a8w4_caps
from .staged import is_staged

# The pipelines (`deterministic_pipeline`).
BF16 = "bf16"
FP8 = "fp8"
MXFP4 = "mxfp4"

# Widest row fused_dynamic_mx_quant_moe_sort quantizes (32 elements per thread,
# 256 threads; csrc/kernels/quant_kernels.cu).
_MX_QUANT_SORT_MAX_COLS = 8192


def _check_deterministic_supported(
    *,
    dtype,
    q_dtype_a,
    q_dtype_a2,
    activation,
    gate_mode,
    gate_up_interleave,
    is_shuffled,
    is_g1u1,
    doweight_stage1,
    expert_mask,
    stage2_scatter,
    a1_scale,
    a2_scale,
    block_size_M,
    model_dim,
    inter_dim,
    hidden_pad,
    intermediate_pad,
    has_bias1,
    has_bias2,
    weight_bytes,
):
    """Raise NotImplementedError naming what fused_moe(deterministic=True) cannot
    run with MXFP4 weights (QuantType.per_1x32, dtypes.fp4x2)."""
    layout = {True: "gate/up-interleaved", False: "separated"}.get(
        gate_up_interleave, "untagged"
    )
    unsupported = [
        why
        for bad, why in (
            (
                # MXFP4 activations lose accuracy against the default.
                q_dtype_a != dtypes.fp8,
                f"activation dtype {q_dtype_a} (MXFP8 only)",
            ),
            (
                q_dtype_a2 is not None and q_dtype_a2 != q_dtype_a,
                (
                    f"stage-2 activation dtype {q_dtype_a2} (must match the stage-1 "
                    f"activation dtype {q_dtype_a})"
                ),
            ),
            (dtype != dtypes.bf16, f"output dtype {dtype} (bf16 only)"),
            (
                # SwiGLU and SiLU are where the default also quantizes the
                # activations (from 256 tokens); SiTUv2's default keeps bf16.
                activation not in (ActivationType.Swiglu, ActivationType.Silu),
                f"activation {activation!s} (SwiGLU or SiLU only)",
            ),
            (
                # The MXFP8-activation (a8w4) kernels take the gate/up-interleaved
                # preshuffle only.
                gate_mode != GateMode.INTERLEAVE
                or not _flydsl_mxfp4_layout_is_compatible(
                    dtypes.fp8, gate_mode, gate_up_interleave
                ),
                (
                    f"{layout} weights with gate_mode={gate_mode.value!r} "
                    "(gate/up-interleaved only)"
                ),
            ),
            (not is_shuffled, "w1 and w2 not both preshuffled"),
            (
                not (is_g1u1 and not doweight_stage1),
                "non-g1u1 weights or doweight_stage1=True",
            ),
            (expert_mask is not None, "expert-parallel masking"),
            (stage2_scatter is not None, "stage2_scatter"),
            (
                a1_scale is not None or a2_scale is not None,
                "prequantized activations",
            ),
            (
                # The token count picks the tile, as for FP8 weights: a value would
                # be accepted at some token counts and refused at the others.
                block_size_M is not None,
                (
                    f"block_size_M={block_size_M} (the token count picks the "
                    "tile; leave it unset)"
                ),
            ),
            (
                # Only multiples of 512 have been validated with the deterministic
                # kernels.
                model_dim % 512 != 0,
                f"hidden size {model_dim} (a multiple of 512 only)",
            ),
            (
                # Both stages quantize their activations to MXFP8 at every token
                # count; at small batches that is the fused quantize-and-sort
                # kernel, which takes at most 8,192 columns.
                max(model_dim, inter_dim) > _MX_QUANT_SORT_MAX_COLS,
                (
                    f"hidden size {model_dim} / intermediate size {inter_dim} "
                    f"(at most {_MX_QUANT_SORT_MAX_COLS})"
                ),
            ),
            (
                # Without a stage-2 bias the padded output columns are not stored
                # before the top-k reduction reads them.
                hidden_pad > 0 and not has_bias2,
                "hidden padding without a stage-2 bias",
            ),
            (
                # Without a stage-1 bias stage 1 skips the padded intermediate
                # columns, while stage 2 with a bias reads them.
                intermediate_pad > 0 and has_bias2 and not has_bias1,
                "intermediate padding with a stage-2 bias but no stage-1 bias",
            ),
            (
                # The kernels address each weight with one 32-bit buffer
                # descriptor, so experts past 4 GiB would read other experts.
                weight_bytes > FHMOE_BUFFER_MAX_BYTES,
                f"weights of {weight_bytes} bytes (at most 4 GiB per projection)",
            ),
            (
                get_gfx_runtime() != GFX950,
                f"MXFP4 weights on gfx={get_gfx_runtime()!r} (gfx950 only)",
            ),
        )
        if bad
    ]
    if unsupported:
        raise NotImplementedError(
            "fused_moe(deterministic=True) does not support: " + "; ".join(unsupported)
        )


def _deterministic_block_m(tokens: int) -> int:
    # At tile_m 32 the a8w4 (MXFP8-activation) stage 1 with tile_n 128 gives a
    # different result from run to run on gfx950, so the tile height starts at 64.
    return 64 if tokens <= 2048 else 128


def _deterministic_kernels(block_m):
    """The stage-1 and stage-2 kernels `_deterministic_metadata` runs at tile height
    `block_m`."""
    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params

    # The a8w4 stage-1 kernels read gate/up-interleaved weights (_gui). The tile
    # width only splits the output columns, so a row's K reduction is the same at
    # both widths; the wider tile is faster from tile_m 128.
    tile_n = 128 if block_m <= 64 else 256
    kn1 = f"flydsl_moe1_afp8_wfp4_bf16_t{block_m}x{tile_n}x256_w2_gui"
    kn2 = f"flydsl_moe2_afp8_wfp4_bf16_t{block_m}x128x256_reduce"
    for kn in (kn1, kn2):
        params = get_flydsl_kernel_params(kn)
        if params is None or params.get("k_batch", 1) != 1:
            raise NotImplementedError(f"{kn} is not registered without split-K")
    return kn1, kn2


def _deterministic_metadata(
    tokens, activation, dtype, quant_type, hidden_pad, intermediate_pad
):
    """FlyDSL a8w4 (MXFP8 x MXFP4) kernels with one K structure for every token count.

    The tuned MXFP4 configurations change the stage-1 K waves, the fused fp4
    output and the stage-2 kernel family (v1 / v2 layout, tile_k 128 / 256) with
    the token count, and each changes how a row's sums are split. Deterministic
    mode always runs stage 1 with a single K wave (k_wave 1; the _w2 in the
    kernel name is waves_per_eu 2) and tile_k 256, and stage 2 with the
    non-atomic reduce epilogue instead of atomic adds of the top-k partials,
    without split-K, skipping dropped routes in the reduction. Only the tile
    height grows with the token count, which does not change a row's reduction.
    """
    block_m = _deterministic_block_m(tokens)
    kn1, kn2 = _deterministic_kernels(block_m)
    enable_bias = _needs_swiglu_bias_support(dtype, quant_type)
    return MOEMetadata(
        functools.partial(
            _flydsl_stage1_wrapper,
            kernelName=kn1,
            activation=activation,
            inter_dim_pad=intermediate_pad,
            model_dim_pad=hidden_pad,
        ),
        functools.partial(
            _flydsl_stage2_wrapper,
            kernelName=kn2,
            inter_dim_pad=intermediate_pad,
            model_dim_pad=hidden_pad,
            # The sort leaves out dropped routes (topk_ids -1, or at or above the
            # expert count), so their rows of the per-slot output are never written;
            # the reduction skips them.
            skip_dropped_routes=True,
        ),
        block_m,
        -1,  # no split-K
        False,
        has_bias=enable_bias,
        stage2_has_bias=enable_bias,
    )


def _check_deterministic_bf16_supported(
    *,
    dtype,
    input_dtype,
    input_device,
    q_dtype_w,
    q_dtype_a,
    q_dtype_a2,
    activation,
    swiglu_limit,
    gate_mode,
    w1,
    w2,
    is_g1u1,
    doweight_stage1,
    expert_mask,
    stage2_scatter,
    a1_scale,
    a2_scale,
    block_size_M,
    topk_ids,
    topk_weight,
    num_local_tokens,
    tokens,
    topk,
    model_dim,
    inter_dim,
    hidden_pad,
    intermediate_pad,
    has_bias,
):
    """Raise NotImplementedError naming what fused_moe(deterministic=True) cannot
    run with unquantized (QuantType.No) weights, or ValueError for a negative or
    NaN swiglu_limit."""
    # Byte limits of the buffers the kernels address with 32-bit offsets.
    # Stage 1 offsets input rows in Int32 bytes (see moe_2stage_a16wmix/gemm1.py);
    # the per-route output is indexed in Int32 bf16 elements through a 4 GiB buffer.
    # Each expert's weights have their own 4 GiB buffer; w2 is half of w1.
    buffer_limits = (
        ("input", tokens * model_dim * 2, (1 << 31) - 1),
        ("per-route output", tokens * topk * model_dim * 2, (1 << 32) - 1),
        ("w1 per expert", 2 * inter_dim * model_dim * 2, (1 << 32) - 1),
    )
    over = [
        f"{name} {nbytes} bytes (at most {limit})"
        for name, nbytes, limit in buffer_limits
        if nbytes > limit
    ]
    # ``bad and why`` formats a reason only when it applies: every call runs this.
    reasons = (
        q_dtype_w != dtypes.bf16 and f"weights {q_dtype_w} (bf16 only)",
        input_dtype != dtypes.bf16 and f"input dtype {input_dtype} (bf16 only)",
        dtype != dtypes.bf16 and f"output dtype {dtype} (bf16 only)",
        q_dtype_a not in (None, dtypes.bf16)
        and f"activation dtype {q_dtype_a} (bf16 only)",
        q_dtype_a2 not in (None, dtypes.bf16)
        and f"stage-2 activation dtype {q_dtype_a2} (bf16 only)",
        activation not in (ActivationType.Swiglu, ActivationType.Silu)
        and f"activation {activation!s} (SwiGLU or SiLU only)",
        gate_mode != GateMode.SEPARATED
        and f"gate_mode={gate_mode.value!r} (separated only)",
        not (getattr(w1, "is_shuffled", False) and getattr(w2, "is_shuffled", False))
        and "w1 and w2 not both preshuffled",
        # The a16w16 kernels read shuffle_weight's default (16, 16) layout; an
        # untagged shuffled tensor is taken to have it.
        not all(
            getattr(w, "aiter_shuffle_layout", (16, 16)) == (16, 16)
            and not getattr(w, "gate_up_interleave", False)
            and not getattr(w, "aiter_shuffle_is_guinterleave", False)
            and getattr(w, "aiter_original_k", None)
            == getattr(w, "aiter_padded_k", None)
            for w in (w1, w2)
        )
        and "w1 or w2 not shuffled with shuffle_weight(w, layout=(16, 16)) unpadded",
        not (is_g1u1 and not doweight_stage1)
        and "non-g1u1 weights or doweight_stage1=True",
        expert_mask is not None and "expert-parallel masking",
        stage2_scatter is not None and "stage2_scatter",
        (a1_scale is not None or a2_scale is not None) and "prequantized activations",
        # The tile grows with the token count, so a value that matches it for one
        # batch would not for another.
        block_size_M is not None
        and f"block_size_M={block_size_M} (leave it unset: the tile is chosen "
        "per call)",
        # The kernels take raw addresses and are loaded on the current GPU, so
        # nothing later would catch these.
        input_device.type != "cuda" and f"input on {input_device} (GPU only)",
        input_device.type == "cuda"
        and input_device.index is not None
        and input_device.index != torch.cuda.current_device()
        and f"input on {input_device}, which is not the current GPU",
        any(t.device != input_device for t in (w1, w2, topk_ids, topk_weight))
        and f"w1, w2, topk_ids or topk_weight not on the input's {input_device}",
        num_local_tokens is not None
        and num_local_tokens.device != input_device
        and f"num_local_tokens not on the input's {input_device}",
        # The sort reads the first 4 bytes of it as the token count.
        num_local_tokens is not None
        and (num_local_tokens.dtype != dtypes.i32 or num_local_tokens.numel() != 1)
        and f"num_local_tokens with {num_local_tokens.numel()} "
        f"{num_local_tokens.dtype} elements (one int32 only)",
        # The sort reads both as dense [tokens, topk] rows.
        not topk_ids.is_contiguous() and "non-contiguous topk_ids",
        not topk_weight.is_contiguous() and "non-contiguous topk_weight",
        # The a16w16 tiles are 128 wide in both stages.
        (model_dim % 128 != 0 or inter_dim % 128 != 0)
        and f"hidden size {model_dim} / intermediate size {inter_dim} "
        "(multiples of 128 only)",
        (hidden_pad > 0 or intermediate_pad > 0) and "hidden or intermediate padding",
        has_bias and "per-expert bias",
        # The sorted ids keep the slot in 8 bits, and the sort's padding entries
        # carry slot topk, which aliases slot 0 at 256.
        topk > 255 and f"top-k {topk} (at most 255)",
        over and f"{tokens} tokens: {', '.join(over)} (32-bit addressing)",
        get_gfx_runtime() != GFX942
        and f"gfx={get_gfx_runtime()!r} (gfx942 only for bf16 weights)",
    )
    unsupported = [why for why in reasons if why]
    if unsupported:
        raise NotImplementedError(
            "fused_moe(deterministic=True) does not support: " + "; ".join(unsupported)
        )
    activation_clamp(activation, swiglu_limit)


def _check_deterministic_bf16_shapes(
    hidden_states, w1, w2, topk_ids, topk_weight, model_dim, inter_dim
):
    """Raise ValueError for tensors whose shapes disagree: the kernels take raw
    addresses and would read past the smaller one."""
    experts = w1.shape[0]
    wrong = [
        f"{name} {tuple(t.shape)} (expected {want})"
        for name, t, want in (
            ("hidden_states", hidden_states, (topk_ids.shape[0], model_dim)),
            ("w1", w1, (experts, 2 * inter_dim, model_dim)),
            ("w2", w2, (experts, model_dim, inter_dim)),
            ("topk_weight", topk_weight, tuple(topk_ids.shape)),
        )
        if t.shape != want
    ]
    if wrong:
        raise ValueError("fused_moe(deterministic=True) shapes: " + "; ".join(wrong))


def _deterministic_bf16_block_m(tokens: int, topk: int, experts: int) -> int:
    # A taller tile reads each expert's weights fewer times. Measured on MI300X, it
    # pays before the experts' average rows fill the shorter one.
    rows_per_expert = tokens * topk / experts
    return 16 if rows_per_expert < 12 else 32 if rows_per_expert < 30 else 64


@functools.cache
def _deterministic_bf16_metadata(block_m, activation):
    """FlyDSL a16w16 (bf16 x bf16) kernels with one K structure for every token count.

    The default runs CK or, with a finite positive ``swiglu_limit``, the a16w16
    kernels; both add the top-k partials with atomics, and a tuned row can split
    stage 1's K over waves. Deterministic mode runs stage 1 with a single K wave
    and tile_k 128, and stage 2 without split-K and with the non-atomic reduce
    epilogue, whose reduction skips dropped routes. Only the tile height and, at
    64 rows, the weight-load cache policy (``_bnt0``) change with the token count.
    Neither changes how a row's K sum is split.
    """
    from aiter.ops.flydsl.moe_bf16_deterministic import deterministic_bf16_moe
    from aiter.ops.flydsl.moe_kernels import (
        flydsl_kernel_name,
        get_flydsl_kernel_params,
    )

    kn1 = flydsl_kernel_name(1, "bf16", "bf16", "bf16", block_m, 128, 128)
    if block_m == 64:
        kn1 += "_bnt0"
    kn1 += "_xcd1"
    kn2 = flydsl_kernel_name(2, "bf16", "bf16", "bf16", block_m, 128, 128, "reduce")
    for kn in (kn1, kn2):
        params = get_flydsl_kernel_params(kn)
        if params is None or params.get("k_wave", 1) != 1:
            raise NotImplementedError(f"{kn} is not registered with one K wave")
    return MOEMetadata(
        functools.partial(
            _flydsl_stage1_wrapper,
            kernelName=kn1,
            activation=activation,
        ),
        functools.partial(
            _flydsl_stage2_wrapper,
            kernelName=kn2,
            # The sort leaves out dropped routes (topk_ids -1), so their rows of
            # the per-slot output are never written; the reduction skips them.
            skip_dropped_routes=True,
        ),
        block_m,
        -1,  # no split-K
        False,
        full_impl=functools.partial(
            deterministic_bf16_moe,
            kernel1=kn1,
            kernel2=kn2,
            act="silu" if activation == ActivationType.Silu else "swiglu",
        ),
    )


# Heights of the row blocks (tiles) of the gfx942 FlyDSL prefill pipeline that
# the deterministic FP8 mode runs. A workgroup computes one tile of an expert's
# routes; each row's K order, rounding and quantization are the same on every
# tile, so a token has the same bits whichever tile computes it
# (op_tests/test_moe_mxfp4_deterministic.py asserts it), and the tile is free
# to follow the token count.
#
# The quantization is the same because two pairs of quantizers give the same
# bytes, and the token count chooses within each pair:
# - Block scales (per_1x128), the Gate/Up output: the 16-row tile's Gate/Up
#   quantizes it for the Down inside the kernel, while the 32- and 64-row
#   tiles store bf16 and launch the HIP quant kernel on it
#   (dynamic_per_token_scaled_quant over the 128-wide groups of a row).
#   test_fp8_deterministic_tiles_same_bits compares the tiles.
# - PTPC (per_Token), the hidden states and the Gate/Up output:
#   dynamic_per_token_scaled_quant launches its multi-row kernel or its
#   one-row-per-block kernel by the rows and columns of the tensor (the
#   multi-row one for rows of at most 2048 elements, from 256 rows where a
#   row has more than 512) and by AITER_PER_TOKEN_QUANT_DISABLE_MULTIROW.
#   op_tests/test_quant.py compares the two byte for byte, and the prefixes
#   of the batch-invariance checks are on both sides of the row counts where
#   the kernel changes at the shape they run.
_DETERMINISTIC_FP8_BLOCK_M = (16, 32, 64)
# The shortest tile is the fastest while the experts' routes fill few of its
# rows. Measured on MI300X as GPU time of a CUDA-graph replay, at hidden 2048 x
# intermediate 768 with 32 to 256 experts and top-k 4 and 8: the 16-row tile
# wins while an expert has at most 10 routes on average (160 tokens at 128
# experts and top-k 8; with the routing of a real checkpoint it loses from 12),
# then the 32-row tile up to about 4096 routes in the batch (512 tokens at
# top-k 8), then the 64-row tile.
_DETERMINISTIC_FP8_M16_MAX_ROUTES_PER_EXPERT = 10
_DETERMINISTIC_FP8_M32_MAX_ROUTES = 4096


@functools.lru_cache(maxsize=64)
def _deterministic_fp8_tiles(model_dim, inter_dim, experts, topk, quant_type):
    """Tile height -> config of the gfx942 FlyDSL whole-graph family (the
    prefill pipeline with the default Down), for the tiles that run FP8 weights
    of this shape."""
    from aiter.ops.flydsl.fused_moe_gfx942 import Config, config_runs

    tiles = {}
    for block_m in _DETERMINISTIC_FP8_BLOCK_M:
        # The 16-row tile's Gate/Up and Down take 256 of K per stage.
        block_nk = 256 if block_m == 16 else 128
        config = Config(block_m, block_nk, block_nk, True).to_string()
        # Whether a prefill config runs a shape does not depend on the batch.
        if config_runs(config, 1, model_dim, inter_dim, experts, topk, quant_type):
            tiles[block_m] = config
    return tiles


def _deterministic_fp8_tile_order(tokens, experts, topk):
    """Tile heights in the order fused_moe(deterministic=True) tries them for a
    batch of ``tokens``; the first that runs the shape is used."""
    routes = tokens * topk
    if routes <= _DETERMINISTIC_FP8_M16_MAX_ROUTES_PER_EXPERT * experts:
        return (16, 32, 64)
    if routes <= _DETERMINISTIC_FP8_M32_MAX_ROUTES:
        return (32, 64, 16)
    return (64, 32, 16)


def _deterministic_fp8_config(tokens, model_dim, inter_dim, experts, topk, quant_type):
    """The gfx942 FlyDSL whole-graph config fused_moe(deterministic=True) runs
    for ``tokens`` tokens and FP8 weights of this shape, or None when no tile
    runs the shape.

    The token count chooses among tiles that give a token the same bits, so
    the result does not depend on it.
    """
    tiles = _deterministic_fp8_tiles(model_dim, inter_dim, experts, topk, quant_type)
    for block_m in _deterministic_fp8_tile_order(tokens, experts, topk):
        if block_m in tiles:
            return tiles[block_m]
    return None


# The prefill Gate/Up kernels address their input and their output with 32-bit
# byte offsets, and a launch takes at most this many tile blocks.
_DETERMINISTIC_FP8_GATEUP_BYTES = 1 << 32
_DETERMINISTIC_FP8_MAX_BLOCKS = 65536


def _deterministic_fp8_max_tokens(
    block_m, model_dim, inter_dim, experts, topk, quant_type
):
    """Largest token count fused_moe(deterministic=True) runs on a tile of
    ``block_m`` rows with FP8 weights. Measured on MI300X on both sides of
    each limit, with both scale schemes.

    Gate/Up reads the hidden states in FP8, [tokens, model_dim] with one byte
    an element, through one buffer. It must be smaller than 2^32 bytes: from
    2^32 bytes on, every row of the batch is wrong.

    Gate/Up writes [tokens, topk, inter_dim] in bf16, or in FP8 where it
    quantizes its own output for the Down (block scales on the 16-row tile),
    and the sort's padding routes address one row past it (token ``tokens``,
    slot ``topk``). That row must end within 2^32 bytes: past them the stores
    wrap into the first tokens' rows instead of being dropped.

    The launch grid is the sort's block capacity, and the launch fails above
    65536 blocks.
    """
    by_input = (_DETERMINISTIC_FP8_GATEUP_BYTES - 1) // model_dim
    fused = quant_type == QuantType.per_1x128 and block_m == 16
    rows = _DETERMINISTIC_FP8_GATEUP_BYTES // (inter_dim * (1 if fused else 2))
    by_output = (rows - 1) // topk - 1
    by_blocks = ((_DETERMINISTIC_FP8_MAX_BLOCKS - experts) * block_m + topk) // topk
    return min(by_input, by_output, by_blocks)


def _deterministic_fp8_unreadable_shuffle(weight):
    """How a preshuffled weight was shuffled when the gfx942 FlyDSL prefill
    kernels cannot read it, else None. They read shuffle_weight's blocks of 16
    rows, as in its (16, 16) layout, with the gate rows before the up rows.
    The layout's second number does not change the bytes of an FP8 weight,
    except in shuffle_weight's is_guinterleave packing, where only (16, 16)
    gives those bytes. A weight marked is_shuffled that carries no layout tag
    is taken to be laid out so."""
    if getattr(weight, "gate_up_interleave", False):
        return "gate and up rows interleaved"
    layout = getattr(weight, "aiter_shuffle_layout", None)
    if layout is None:
        return None
    packed = getattr(weight, "aiter_shuffle_is_guinterleave", False)
    if layout[0] != 16 or (packed and layout[1] != 16):
        return f"layout {tuple(layout)}" + (", is_guinterleave" if packed else "")
    return None


def _check_deterministic_fp8_supported(
    *,
    dtype,
    input_dtype,
    quant_type,
    q_dtype_a,
    q_dtype_a2,
    activation,
    gate_mode,
    is_shuffled,
    unreadable_shuffle,
    is_g1u1,
    doweight_stage1,
    expert_mask,
    stage2_scatter,
    a1_scale,
    a2_scale,
    block_size_M,
    tokens,
    topk,
    experts,
    model_dim,
    inter_dim,
    hidden_pad,
    intermediate_pad,
    has_bias,
    staged,
):
    """Raise NotImplementedError naming what fused_moe(deterministic=True) cannot
    run with FP8 weights (QuantType.per_1x128 or per_Token)."""
    gfx = get_gfx_runtime()
    # Asked only on gfx942, where the backend that answers it runs.
    config = (
        _deterministic_fp8_config(
            tokens, model_dim, inter_dim, experts, topk, quant_type
        )
        if gfx == GFX942
        else None
    )
    block_m = None if config is None else int(config.split("_", 1)[0])
    max_tokens = (
        None
        if block_m is None
        else _deterministic_fp8_max_tokens(
            block_m, model_dim, inter_dim, experts, topk, quant_type
        )
    )
    unsupported = [
        why
        for bad, why in (
            (
                input_dtype != dtypes.bf16 or dtype != dtypes.bf16,
                f"input dtype {input_dtype} / output dtype {dtype} (bf16 only)",
            ),
            (
                # Both stages quantize their activations to FP8, with the scale
                # granularity of the weights, at every token count.
                q_dtype_a not in (None, dtypes.fp8),
                f"activation dtype {q_dtype_a} (FP8 only)",
            ),
            (
                q_dtype_a2 not in (None, dtypes.fp8),
                f"stage-2 activation dtype {q_dtype_a2} (FP8 only)",
            ),
            (
                activation not in (ActivationType.Silu, ActivationType.Swiglu),
                f"activation {activation!s} (SiLU or SwiGLU only)",
            ),
            (
                gate_mode != GateMode.SEPARATED,
                f"gate_mode={gate_mode.value!r} (separated only)",
            ),
            (not is_shuffled, "w1 and w2 not both preshuffled"),
            (
                unreadable_shuffle is not None,
                (
                    f"weights preshuffled with {unreadable_shuffle} (only "
                    "shuffle_weight's 16-row blocks with the gate rows before "
                    "the up rows, as in layout (16, 16))"
                ),
            ),
            (
                # The pipeline runs the routing weight in stage 1, but that
                # has not been validated in this mode.
                not (is_g1u1 and not doweight_stage1),
                "non-g1u1 weights or doweight_stage1=True",
            ),
            (expert_mask is not None, "expert-parallel masking"),
            (stage2_scatter is not None, "stage2_scatter"),
            # The pipeline is one implementation of the whole MoE: a call of
            # fused_moe_prepare_stage2 has no stage 2 of it to take over.
            (staged, "a staged call (separate stage 2)"),
            (
                a1_scale is not None or a2_scale is not None,
                "prequantized activations",
            ),
            (has_bias, "per-expert bias"),
            (
                hidden_pad > 0 or intermediate_pad > 0,
                "hidden / intermediate padding",
            ),
            (
                # The token count picks the tile. A value that names a tile
                # would be accepted at the token counts that run it and
                # refused at the others.
                block_size_M is not None,
                (
                    f"block_size_M={block_size_M} (the token count picks the "
                    "tile; leave it unset)"
                ),
            ),
            (
                max_tokens is not None and tokens > max_tokens,
                (
                    f"{tokens} tokens (at most {max_tokens} at hidden size "
                    f"{model_dim} and intermediate size {inter_dim} with {experts} "
                    f"experts and top-k {topk}: the 32-bit offsets of the Gate/Up "
                    "input and output reach 2^32 bytes and a launch takes "
                    f"{_DETERMINISTIC_FP8_MAX_BLOCKS} tile blocks; split the batch)"
                ),
            ),
            (
                gfx == GFX942 and config is None,
                (
                    f"hidden size {model_dim} / intermediate size {inter_dim} with "
                    f"{experts} experts and top-k {topk} (no tile of the gfx942 "
                    f"FlyDSL prefill pipeline runs this shape with {quant_type!s})"
                ),
            ),
            (gfx != GFX942, f"FP8 weights on gfx={gfx!r} (gfx942 only)"),
        )
        if bad
    ]
    if unsupported:
        raise NotImplementedError(
            "fused_moe(deterministic=True) does not support: " + "; ".join(unsupported)
        )


def _check_deterministic_fp8_channel_scales(
    w1_scale, w2_scale, experts, model_dim, inter_dim
):
    """Raise unless the PTPC (QuantType.per_Token) weight scales can serve the
    reads of the prefill kernels: one fp32 scale per output channel of an
    expert, read by position whatever the buffer's shape, Gate/Up at
    ``expert * (2 * inter_dim) + channel`` and Down at
    ``expert * model_dim + channel``. A shorter buffer, or one of another
    dtype, would be read past its end. The backend checks the block scales of
    per_1x128 itself."""
    for name, scale, channels in (
        ("w1_scale", w1_scale, 2 * inter_dim),
        ("w2_scale", w2_scale, model_dim),
    ):
        need = experts * channels
        reads = (
            f"fused_moe(deterministic=True) with QuantType.per_Token reads {name} "
            f"as {need} float32 scales ({experts} experts x {channels} output "
            "channels, by position)"
        )
        if scale is None:
            raise ValueError(f"{reads}, got None")
        if scale.dtype != dtypes.fp32:
            raise TypeError(f"{reads}, got dtype {scale.dtype}")
        if scale.numel() < need:
            raise ValueError(
                f"{reads}, got {scale.numel()} elements in shape {tuple(scale.shape)}"
            )


def _deterministic_fp8_metadata(
    tokens, model_dim, inter_dim, experts, topk, quant_type
):
    """The gfx942 FlyDSL prefill pipeline with the default Down, at every token count.

    The default changes the pipeline with the token count and the swiglu_limit
    (CK two-stage with or without split-K, the one-stage asm kernels, FlyDSL
    whole-graph rows with an atomic Down), and the ones it selects add a
    token's top-k routes into the output with BF16 atomics, in the order the
    workgroups happen to finish; CK split-K also adds its K parts in stage 1
    with fp32 atomics. This pipeline sorts the routes by expert,
    quantizes each activation row on its own, runs both GEMMs per route row
    with one K order, rounds each route's result to bf16 into a row of its own,
    and adds a token's rows in slot order in fp32 with one more rounding to
    bf16. A token's result is then a function of its own row, its routing and
    the weights only, whatever the batch.

    No tuned row and no CK or asm kernel is consulted, so the default's tile
    choices do not apply. The token count chooses only the height of the row
    blocks (_deterministic_fp8_config), which does not change a row's result.
    """
    return _deterministic_fp8_config_metadata(
        _deterministic_fp8_config(
            tokens, model_dim, inter_dim, experts, topk, quant_type
        )
    )


def _deterministic_fp8_config_metadata(config):
    """`_deterministic_fp8_metadata` of the whole-graph config it runs."""
    full_impl = resolve_fused_moe_impl(
        make_fused_moe_impl_kernel_name("flydsl_gfx942", config)
    )
    return MOEMetadata(
        None,
        None,
        int(config.split("_", 1)[0]),
        0,  # no split-K
        full_impl=full_impl,
    )


def deterministic_pipeline(
    *,
    deterministic,
    quant_type,
    q_dtype_w,
    dtype,
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_ids,
    topk_weight,
    quant_dtype_a,
    quant_dtype_a2,
    activation,
    swiglu_limit,
    gate_mode,
    is_g1u1,
    doweight_stage1,
    expert_mask,
    stage2_scatter,
    a1_scale,
    a2_scale,
    block_size_M,
    num_local_tokens,
    tokens,
    topk,
    experts,
    model_dim,
    inter_dim,
    hidden_pad,
    intermediate_pad,
    bias1,
    bias2,
    staged,
):
    """The pipeline `_fused_moe_impl` runs a call on in deterministic mode: `BF16`,
    `FP8` or `MXFP4`; None with `deterministic` False. Raises NotImplementedError,
    ValueError or TypeError for a call the mode does not run. The arguments are
    `_fused_moe_impl`'s values after its prologue (the remapped quant type, the output
    dtype, None for an unset `block_size_M`); `staged`: a call that replaces stage 2."""
    if not deterministic:
        return None
    if quant_type == QuantType.No:
        # Unquantized weights keep bf16 activations at every token count.
        _check_deterministic_bf16_supported(
            dtype=dtype,
            input_dtype=hidden_states.dtype,
            input_device=hidden_states.device,
            q_dtype_w=q_dtype_w,
            q_dtype_a=quant_dtype_a,
            q_dtype_a2=quant_dtype_a2,
            activation=activation,
            swiglu_limit=swiglu_limit,
            gate_mode=gate_mode,
            w1=w1,
            w2=w2,
            is_g1u1=is_g1u1,
            doweight_stage1=doweight_stage1,
            expert_mask=expert_mask,
            stage2_scatter=stage2_scatter,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_size_M=block_size_M,
            topk_ids=topk_ids,
            topk_weight=topk_weight,
            num_local_tokens=num_local_tokens,
            tokens=tokens,
            topk=topk,
            model_dim=model_dim,
            inter_dim=inter_dim,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            has_bias=bias1 is not None or bias2 is not None,
        )
        _check_deterministic_bf16_shapes(
            hidden_states, w1, w2, topk_ids, topk_weight, model_dim, inter_dim
        )
        return BF16
    if q_dtype_w == dtypes.fp8 and quant_type in (
        QuantType.per_1x128,
        QuantType.per_Token,
    ):
        # FP8 weights with one scale per 128x128 block or per output channel:
        # the activations are FP8 at every token count, so the caller has no
        # activation dtype to choose (quant_dtype_a may be left unset).
        _check_deterministic_fp8_supported(
            dtype=dtype,
            input_dtype=hidden_states.dtype,
            quant_type=quant_type,
            q_dtype_a=quant_dtype_a,
            q_dtype_a2=quant_dtype_a2,
            activation=activation,
            gate_mode=gate_mode,
            is_shuffled=getattr(w1, "is_shuffled", False)
            and getattr(w2, "is_shuffled", False),
            unreadable_shuffle=_deterministic_fp8_unreadable_shuffle(w1)
            or _deterministic_fp8_unreadable_shuffle(w2),
            is_g1u1=is_g1u1,
            doweight_stage1=doweight_stage1,
            expert_mask=expert_mask,
            stage2_scatter=stage2_scatter,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_size_M=block_size_M,
            tokens=tokens,
            topk=topk,
            experts=experts,
            model_dim=model_dim,
            inter_dim=inter_dim,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            has_bias=bias1 is not None or bias2 is not None,
            staged=staged,
        )
        if quant_type == QuantType.per_Token:
            _check_deterministic_fp8_channel_scales(
                w1_scale, w2_scale, experts, model_dim, inter_dim
            )
        return FP8
    if not (quant_type == QuantType.per_1x32 and q_dtype_w == dtypes.fp4x2):
        # Neither of the weight schemes the mode has kernels for. Raised
        # before the MXFP4 requirements below, which do not apply to it.
        raise NotImplementedError(
            "fused_moe(deterministic=True) does not support: weights "
            f"{quant_type!s} / {q_dtype_w} (supported: FP8 weights with "
            "QuantType.per_1x128 (per_128x128) or QuantType.per_Token on "
            "gfx942; MXFP4 weights, QuantType.per_1x32 with dtypes.fp4x2, "
            "on gfx950)"
        )
    # The default picks the activation dtype by token count (bf16, then fp4
    # or fp8 above a bound), which would make results depend on the batch.
    # The caller fixes one dtype for every token count; it is quantized per
    # 1x32 block within a token's row, so a row's result does not depend on
    # the other rows.
    if quant_dtype_a is None:
        raise ValueError(
            "fused_moe(deterministic=True) needs quant_dtype_a: the activation "
            "dtype for every token count (dtypes.fp8, MXFP8, is supported)"
        )
    _check_deterministic_supported(
        dtype=dtype,
        q_dtype_a=quant_dtype_a,
        q_dtype_a2=quant_dtype_a2,
        activation=activation,
        gate_mode=gate_mode,
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
        # isShuffled is true when either weight is preshuffled; the
        # deterministic kernels need both.
        is_shuffled=getattr(w1, "is_shuffled", False)
        and getattr(w2, "is_shuffled", False),
        is_g1u1=is_g1u1,
        doweight_stage1=doweight_stage1,
        expert_mask=expert_mask,
        stage2_scatter=stage2_scatter,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_size_M=block_size_M,
        model_dim=model_dim,
        inter_dim=inter_dim,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
        has_bias1=bias1 is not None,
        has_bias2=bias2 is not None,
        weight_bytes=max(
            w1.numel() * w1.element_size(), w2.numel() * w2.element_size()
        ),
    )
    return MXFP4


def act_dtype(pipeline, quant_dtype_a):
    """The activation dtype `pipeline` runs with, whatever the token count: bf16 for
    `BF16`, FP8 for `FP8`, the caller's `quant_dtype_a` for `MXFP4`."""
    return {BF16: dtypes.bf16, FP8: dtypes.fp8}.get(pipeline, quant_dtype_a)


def _arg(call, name, default=None):
    """`call[name]`, or `default` for an argument the entry does not have."""
    try:
        return call[name]
    except KeyError:
        return default


def call_pipeline(call) -> tuple:
    """`CallFacts.deterministic` of a `fused_moe_` call (its arguments, or the
    prologue's `executor.Call`): `(pipeline, tile)`, the `deterministic_pipeline`
    legacy runs it on and what its token count picks (the tile height; for `FP8`, the
    whole-graph config), or `()` for a call without deterministic mode or one legacy
    raises for (a `fused_moe_prepare_stage2` call on the `FP8` pipeline too)."""
    if not _arg(call, "deterministic", False):
        return ()
    hidden_states, w1, w2 = call["hidden_states"], call["w1"], call["w2"]
    topk_ids = call["topk_ids"]
    try:
        tokens, topk = topk_ids.shape
        experts, model_dim, inter_dim = get_inter_dim(w1.shape, w2.shape)
        quant_type = QuantType(call["quant_type"])
        quant_type = quant_remap.get(quant_type, quant_type)
        block_size_M = call["block_size_M"]
        pipeline = deterministic_pipeline(
            deterministic=True,
            quant_type=quant_type,
            q_dtype_w=w1.dtype,
            dtype=hidden_states.dtype if call["dtype"] is None else call["dtype"],
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=call["w1_scale"],
            w2_scale=call["w2_scale"],
            topk_ids=topk_ids,
            topk_weight=call["topk_weight"],
            quant_dtype_a=call["quant_dtype_a"],
            quant_dtype_a2=call["quant_dtype_a2"],
            activation=ActivationType(call["activation"]),
            swiglu_limit=call["swiglu_limit"],
            gate_mode=GateMode(call["gate_mode"]),
            is_g1u1=inter_dim != w1.shape[1],
            doweight_stage1=call["doweight_stage1"],
            expert_mask=call["expert_mask"],
            stage2_scatter=_arg(call, "ep_source_token_map"),
            a1_scale=call["a1_scale"],
            a2_scale=call["a2_scale"],
            block_size_M=(
                None if not block_size_M or block_size_M == -1 else block_size_M
            ),
            num_local_tokens=call["num_local_tokens"],
            tokens=tokens,
            topk=topk,
            experts=experts,
            model_dim=model_dim,
            inter_dim=inter_dim,
            hidden_pad=call["hidden_pad"],
            intermediate_pad=call["intermediate_pad"],
            bias1=call["bias1"],
            bias2=call["bias2"],
            staged=is_staged(call),
        )
    except (RuntimeError, ValueError, TypeError):
        return ()
    if pipeline == BF16:
        return BF16, _deterministic_bf16_block_m(tokens, topk, experts)
    if pipeline == FP8:
        return FP8, _deterministic_fp8_config(
            tokens, model_dim, inter_dim, experts, topk, quant_type
        )
    return MXFP4, _deterministic_block_m(tokens)


def whole_graph(call) -> bool:
    """The call runs a whole graph legacy runs without reading a tuned table: the
    `BF16` or `FP8` pipeline."""
    return call_pipeline(call)[:1] in ((BF16,), (FP8,))


def _fact_reason(p, pipelines) -> str | None:
    """Why `p` is not a call legacy runs on one of `pipelines` (its call fact), or
    None."""
    fact = p.call.deterministic
    if not fact or fact[0] not in pipelines:
        wanted = " or ".join(pipelines)
        return f"call fact deterministic {fact} is not a {wanted} pipeline"
    return None


def _on_gfx942(caps) -> tuple:
    return tuple(replace(cap, arch=frozenset({GFX942})) for cap in caps)


class DeterministicWholeGraph(FullImpl):
    """The `BF16` pipeline: `_deterministic_bf16_metadata`'s `deterministic_bf16_moe`,
    at the tile of the call fact. Its capabilities are the format; the call fact holds
    the rest of legacy's checks."""

    name = "impl.deterministic"
    reach = "deterministic"
    prefixes = ()

    @property
    def capabilities(self):
        return with_clamps(_on_gfx942(a16w16_caps()), RUNTIME_CLAMPS)

    def reject_reason(self, p):
        reason = super().reject_reason(p)
        return reason if reason is not None else _fact_reason(p, (BF16,))

    def owns(self, kernel) -> bool:
        return False

    def param_space(self, p):
        return ()

    def default_params(self, p):
        if _fact_reason(p, (BF16,)) is not None:
            return None
        _, tile = p.call.deterministic
        metadata = _deterministic_bf16_metadata(tile, p.activation.activation)
        return Params(
            kernel=metadata.full_impl.keywords["kernel1"],
            kernel2=metadata.full_impl.keywords["kernel2"],
            impl=metadata.full_impl,
            block_m=metadata.block_m,
            ksplit=metadata.ksplit,
        )


class DeterministicFlydslGemm1(FlydslGemm1):
    """The `MXFP4` pipeline's stage 1 (`_deterministic_metadata`): one K wave, tile_k
    256, at the tile height of the call fact."""

    name = "flydsl.gemm1_deterministic"
    reach = "deterministic"
    prefixes = ()

    @property
    def capabilities(self):
        return with_clamps(a8w4_caps(pads=True), RUNTIME_CLAMPS)

    def reject_reason(self, p):
        reason = super().reject_reason(p)
        return reason if reason is not None else _fact_reason(p, (MXFP4,))

    def owns(self, kernel) -> bool:
        return False

    def param_space(self, p):
        return ()

    def default_params(self, p):
        if _fact_reason(p, (MXFP4,)) is not None:
            return None
        _, block_m = p.call.deterministic
        kernel1, _ = _deterministic_kernels(block_m)
        return Params(kernel=kernel1, block_m=block_m, ksplit=-1, nt=default_nt(p))

    def default_warning(self, p):
        return None

    def metadata_fields(self, p, params):
        return {"has_bias": _needs_swiglu_bias_support(p.out_dtype, p.quant_type)}


class DeterministicFlydslGemm2(FlydslGemm2):
    """The `MXFP4` pipeline's stage 2 (`_deterministic_metadata`): the non-atomic
    reduce epilogue, which skips the dropped routes, without split-K."""

    name = "flydsl.gemm2_deterministic"
    reach = "deterministic"
    prefixes = ()

    @property
    def capabilities(self):
        return a8w4_caps(pads=True)

    def reject_reason(self, p):
        reason = super().reject_reason(p)
        return reason if reason is not None else _fact_reason(p, (MXFP4,))

    def owns(self, kernel) -> bool:
        return False

    def param_space(self, p):
        return ()

    def default_params(self, p):
        if _fact_reason(p, (MXFP4,)) is not None:
            return None
        _, block_m = p.call.deterministic
        return Params(kernel=_deterministic_kernels(block_m)[1])

    def build(self, p, params):
        # The sort leaves out dropped routes (topk_ids -1), so their rows of
        # the per-slot output are never written; the reduction skips them.
        return functools.partial(super().build(p, params), skip_dropped_routes=True)

    def metadata_fields(self, p, params):
        return {
            "stage2_has_bias": _needs_swiglu_bias_support(p.out_dtype, p.quant_type)
        }


class DeterministicFlydslGemm1Bf16(FlydslGemm1):
    """The `BF16` pipeline's stage 1 in a `fused_moe_prepare_stage2` call, which
    replaces the stage 2: legacy drops the whole graph of `_deterministic_bf16_metadata`
    there and runs its two FlyDSL stages, this one at the tile of the call fact
    (`STAGED_STRUCTURES`)."""

    name = "flydsl.gemm1_deterministic_bf16"
    reach = "deterministic"
    prefixes = ()

    @property
    def capabilities(self):
        return with_clamps(_on_gfx942(a16w16_caps()), RUNTIME_CLAMPS)

    def reject_reason(self, p):
        reason = super().reject_reason(p)
        return reason if reason is not None else _fact_reason(p, (BF16,))

    def owns(self, kernel) -> bool:
        return False

    def param_space(self, p):
        return ()

    def default_params(self, p):
        if _fact_reason(p, (BF16,)) is not None:
            return None
        metadata = _staged_bf16_metadata(p)
        return Params(
            kernel=metadata.stage1.keywords["kernelName"],
            block_m=metadata.block_m,
            ksplit=metadata.ksplit,
            nt=metadata.use_non_temporal_load,
        )

    def default_warning(self, p):
        return None

    def build(self, p, params):
        return _staged_bf16_metadata(p).stage1

    def metadata_fields(self, p, params):
        return {}


class DeterministicFlydslGemm2Bf16(FlydslGemm2):
    """The `BF16` pipeline's stage 2 in a `fused_moe_prepare_stage2` call (see
    `DeterministicFlydslGemm1Bf16`): the non-atomic reduce epilogue, which skips the
    dropped routes."""

    name = "flydsl.gemm2_deterministic_bf16"
    reach = "deterministic"
    prefixes = ()

    @property
    def capabilities(self):
        return _on_gfx942(a16w16_caps())

    def reject_reason(self, p):
        reason = super().reject_reason(p)
        return reason if reason is not None else _fact_reason(p, (BF16,))

    def owns(self, kernel) -> bool:
        return False

    def param_space(self, p):
        return ()

    def default_params(self, p):
        if _fact_reason(p, (BF16,)) is not None:
            return None
        return Params(kernel=_staged_bf16_metadata(p).stage2.keywords["kernelName"])

    def build(self, p, params):
        return _staged_bf16_metadata(p).stage2

    def metadata_fields(self, p, params):
        return {}


def _staged_bf16_metadata(p):
    """`_deterministic_bf16_metadata` of the `BF16` call fact of `p`."""
    _, tile = p.call.deterministic
    return _deterministic_bf16_metadata(tile, p.activation.activation)


# The structure `LocalDispatch` resolves for each pipeline.
STRUCTURES = {
    BF16: ("impl.deterministic",),
    FP8: ("flydsl942.sort", "flydsl942.gemm1", "flydsl942.gemm2", "flydsl942.reduce"),
    MXFP4: (
        "sort",
        "quant.a1",
        "flydsl.gemm1_deterministic",
        "quant.inter",
        "flydsl.gemm2_deterministic",
    ),
}
# Where a `fused_moe_prepare_stage2` call resolves another: a whole graph has no stage
# 2 to hand back. (Legacy refuses such a call on the `FP8` pipeline.)
STAGED_STRUCTURES = {
    **STRUCTURES,
    BF16: (
        "sort",
        "quant.a1",
        "flydsl.gemm1_deterministic_bf16",
        "quant.inter",
        "flydsl.gemm2_deterministic_bf16",
    ),
}
