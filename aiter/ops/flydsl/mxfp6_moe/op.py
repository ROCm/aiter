# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MXFP6 grouped MoE (FlyDSL, gfx950): the routed-expert span of one SwiGLU MoE layer.

    y[t] = sum_j w[t, j] * W2[e_tj] @ (silu(W1g[e_tj] @ x[t]) * (W1u[e_tj] @ x[t]))

Weights MXFP6 (E2M3 or E3M2); activations MXFP6 (A6W6: E2M3 or E3M2) or MXFP8 E4M3
(A8W6); E8M0 scale per 32 along K. E2M3 quantization is bitwise identical to the usual
reference (scale 2^ceil(log2(amax / 7.5)), round-half-even onto the grid, clamp).

Usage:
    weights = prepare_mxfp6_moe_weights(w1, w2, a_fmt="e2m3")  # once per layer
    y = flydsl_mxfp6_moe(x, weights, topk_weight, topk_ids)   # per step
or, for a layer whose weights are already MXFP6 (a quantized checkpoint):
    weights = prepare_mxfp6_moe_packed_weights(w1, w1_scale, w2, w2_scale)

`prepare_mxfp6_moe_weights` quantizes and preshuffles a layer's weights and
`prepare_mxfp6_moe_packed_weights` preshuffles weights that are quantized already
(both torch only, once per layer, into new tensors); `flydsl_mxfp6_moe` runs a call (all FlyDSL, on the current stream,
no host syncs, bitwise deterministic):
  1. route: counting sort by expert (one block, or histogram / scan / scatter above
     32k entries) -> gather index, tile -> expert map, used-tile count, pos[t, j] (the
     slot order within an expert does not affect bits)
  2. quant rows: x -> MX rows + scales
  3. stage 1 (grouped GEMM, "swiglu_q"): gathered x @ W1^T, SwiGLU, MX quantization of
     h in the epilogue
  4. stage 2 (grouped GEMM, "store"): h @ W2^T -> bf16 rows
  5. combine (aiter's moe_gather_reduce): y[t] = sum_j w[t, j] * o[pos[t, j]] in fixed
     j order (fp32), no atomics
Constraints: hidden and inter multiples of 128; 1 to 1024 experts (MAX_EXPERTS: one
routing thread each); top-k 1 to 32 (MAX_GATHER_TOPK, the combine's); any token
count; weights > 4 GiB ok.
"""

from dataclasses import dataclass

import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.jit.utils.torch_guard import torch_compile_guard

from . import quant as q
from .kernels import (
    MAX_EXPERTS,
    MAX_GATHER_TOPK,
    flydsl_mxfp6_moe_combine,
    flydsl_mxfp6_moe_quant_rows,
    flydsl_mxfp6_moe_route,
    flydsl_mxfp6_moe_stage1,
    flydsl_mxfp6_moe_stage2,
)
from .policy import (
    Mxfp6MoeConfig,
    check_config,
    row_config,
    row_results,
    select_config,
    stage_bn,
)

__all__ = [
    "SUPPORTED_GFX",
    "Mxfp6MoeWeights",
    "flydsl_mxfp6_moe",
    "prepare_mxfp6_moe_packed_weights",
    "prepare_mxfp6_moe_weights",
]

SUPPORTED_GFX = ("gfx950",)  # scaled F8F6F4 MFMA + 160 KiB LDS
_W_FMTS = ("e2m3", "e3m2")
_ID_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True, eq=False)
class Mxfp6MoeWeights:
    """One layer's weights as prepare_mxfp6_moe_weights and
    prepare_mxfp6_moe_packed_weights lay them out for the kernels.

    w1_frags [E][2I/BN1][H/128][BN1/16][1536] uint8 (gate / up fragments interleaved)
    and w1_scales [E][2I/16][KQ(H)][64] int32; w2_frags [E][H/BN2][I/128][BN2/16][1536]
    and w2_scales [E][H/16][KQ(I)][64]. slab_n1 / slab_n2 (BN1 / BN2): the slab widths
    the fragments are grouped in; w1_bytes / w2_bytes: bytes of each stage's fragments
    and scales."""

    experts: int
    model_dim: int
    inter_dim: int
    a_fmt: str
    w_fmt: str
    w1_frags: torch.Tensor
    w1_scales: torch.Tensor
    w2_frags: torch.Tensor
    w2_scales: torch.Tensor
    slab_n1: int
    slab_n2: int
    w1_bytes: int
    w2_bytes: int

    def __post_init__(self):
        # the kernels read raw pointers: a layer is checked once, when it is made
        _check_layer(self)


def _check_layer(w: Mxfp6MoeWeights) -> None:
    """Raises ValueError unless w's four tensors are one prepared layer of its shape
    and formats, on one device."""
    _check_formats(w.a_fmt, w.w_fmt)
    E, H, I = w.experts, w.model_dim, w.inter_dim
    tensors = (w.w1_frags, w.w1_scales, w.w2_frags, w.w2_scales)
    ok = E > 0 and H > 0 and I > 0 and H % 128 == 0 and I % 128 == 0
    if ok:
        shapes, bn1, bn2 = _layer_shapes(E, H, I, w.a_fmt)
        ok = (
            tuple(t.shape for t in tensors) == shapes
            and (w.slab_n1, w.slab_n2) == (bn1, bn2)
            and tuple(t.dtype for t in tensors) == (torch.uint8, torch.int32) * 2
            and all(t.is_contiguous() for t in tensors)
        )
    if not ok:
        raise ValueError(
            "w1_frags, w1_scales, w2_frags and w2_scales must be one prepared layer of "
            f"{E} experts, hidden {H} and inter {I} for {w.a_fmt} activations (slabs "
            f"{w.slab_n1} / {w.slab_n2}), got "
            + ", ".join(f"{t.dtype} {tuple(t.shape)}" for t in tensors)
        )
    # get_device(): the index, -1 on the CPU
    if len({t.get_device() for t in tensors}) != 1:
        raise ValueError(
            "w1_frags, w1_scales, w2_frags and w2_scales must be on one device"
        )


def _layer_shapes(E: int, H: int, I: int, a_fmt: str):
    """(shapes of w1_frags, w1_scales, w2_frags, w2_scales; slab_n1, slab_n2) of a
    prepared layer."""
    bn1, bn2 = stage_bn(2 * I, a_fmt), stage_bn(H, a_fmt)
    shapes = (
        (E, 2 * I // bn1, H // 128, bn1 // 16, 64 * 24),
        (E, 2 * I // 16, q.kq(H), 64),
        (E, H // bn2, I // 128, bn2 // 16, 64 * 24),
        (E, H // 16, q.kq(I), 64),
    )
    return shapes, bn1, bn2


def _check_experts(E: int) -> None:
    if E > MAX_EXPERTS:
        raise ValueError(f"{E} experts: the MXFP6 MoE routes at most {MAX_EXPERTS}")


def _check_formats(a_fmt: str, w_fmt: str) -> None:
    if a_fmt not in q.FORMATS or w_fmt not in _W_FMTS:
        raise ValueError(
            f"a_fmt {a_fmt!r} must be one of {tuple(q.FORMATS)}, w_fmt {w_fmt!r} "
            "'e2m3' or 'e3m2'"
        )


def _prepared_layer(E, H, I, a_fmt, w_fmt, dev, packed) -> Mxfp6MoeWeights:
    """The layer of packed(stage, e) -> (bytes [1, N, K*3/4], scales [1, N, K/32]):
    the packed MX weights of expert e of stage 0 (W1, gate rows first) or 1 (W2)."""
    shapes, bn1, bn2 = _layer_shapes(E, H, I, a_fmt)
    b1 = torch.empty(shapes[0], dtype=torch.uint8, device=dev)
    s1 = torch.empty(shapes[1], dtype=torch.int32, device=dev)
    b2 = torch.empty(shapes[2], dtype=torch.uint8, device=dev)
    s2 = torch.empty(shapes[3], dtype=torch.int32, device=dev)
    # per expert: the working copies of all experts do not fit
    for e in range(E):
        b1[e : e + 1], s1[e : e + 1] = q.preshuffle_b_packed(
            *packed(0, e), interleave_gate_up=True, bn=bn1
        )
        b2[e : e + 1], s2[e : e + 1] = q.preshuffle_b_packed(*packed(1, e), bn=bn2)
    return Mxfp6MoeWeights(
        experts=E,
        model_dim=H,
        inter_dim=I,
        a_fmt=a_fmt,
        w_fmt=w_fmt,
        w1_frags=b1,
        w1_scales=s1,
        w2_frags=b2,
        w2_scales=s2,
        slab_n1=bn1,
        slab_n2=bn2,
        w1_bytes=b1.nbytes + s1.nbytes,
        w2_bytes=b2.nbytes + s2.nbytes,
    )


def prepare_mxfp6_moe_weights(
    w1: torch.Tensor, w2: torch.Tensor, *, a_fmt: str = "e2m3", w_fmt: str = "e2m3"
) -> Mxfp6MoeWeights:
    """Quantize a layer's weights to MX w_fmt and preshuffle them into MFMA fragments,
    for calls with a_fmt activations. Torch only: runs on the weights' device, on any
    architecture. One-time and out-of-place: run it once per layer at load time; it
    returns new tensors and leaves w1 / w2 as they are, so they can be freed.

    Args:
        w1: float [E, 2I, H], gate rows first.
        w2: float [E, H, I], on the w1 device.
        a_fmt: "e2m3" or "e3m2" (A6W6), or "e4m3" (A8W6). The weights are grouped for
            the kernels of this activation format, so it is fixed per prepared layer.
        w_fmt: "e2m3" or "e3m2".

    Raises:
        ValueError: w1 / w2 not float tensors of these shapes on one device, with H
            and I multiples of 128; more than 1024 experts; an unknown format.
    """
    shapes_ok = w1.dim() == 3 and w2.dim() == 3
    if shapes_ok:
        E, N1, H = w1.shape
        I = w2.shape[2]
        shapes_ok = N1 == 2 * I and w2.shape[:2] == (E, H) and min(E, H, I) > 0
        shapes_ok = shapes_ok and not (H % 128 or I % 128)
    if not shapes_ok:
        raise ValueError(
            "w1 must be [E, 2I, H] and w2 [E, H, I] with H and I multiples of 128, "
            f"got {tuple(w1.shape)} and {tuple(w2.shape)}"
        )
    _check_experts(E)
    if not (w1.is_floating_point() and w2.is_floating_point()):
        raise ValueError(f"w1 and w2 must be float, got {w1.dtype} and {w2.dtype}")
    if w1.device != w2.device:
        raise ValueError(
            f"w1 and w2 must be on one device, got {w1.device} and {w2.device}"
        )
    _check_formats(a_fmt, w_fmt)

    def packed(stage, e):
        codes, scales = q.quant_mx((w1, w2)[stage][e : e + 1], w_fmt)
        return q.pack6(codes), scales

    return _prepared_layer(E, H, I, a_fmt, w_fmt, w1.device, packed)


def prepare_mxfp6_moe_packed_weights(
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    a_fmt: str = "e2m3",
    w_fmt: str = "e2m3",
) -> Mxfp6MoeWeights:
    """Preshuffle a layer's weights that are MX w_fmt already (a quantized checkpoint)
    into MFMA fragments, for calls with a_fmt activations: the layer
    prepare_mxfp6_moe_weights makes of float weights, without the quantization. The
    codes and the scales are used as they are stored. Torch only; one-time and
    out-of-place, as prepare_mxfp6_moe_weights: the inputs can be freed after.

    Args:
        w1: uint8 [E, 2I, H * 3 / 4], gate rows first: the 6-bit codes of a row, four
            to three bytes, element j of the four at bits [6j, 6j + 6) of the 24
            (little-endian; mxfp6_moe.quant.pack6, and how amd-quark packs fp6_e2m3 /
            fp6_e3m2).
        w1_scale: uint8 [E, 2I, H / 32]: the E8M0 scale (biased 127) of each 32
            elements of a row.
        w2: uint8 [E, H, I * 3 / 4], packed as w1.
        w2_scale: uint8 [E, H, I / 32].
        a_fmt: as prepare_mxfp6_moe_weights.
        w_fmt: "e2m3" or "e3m2", the format the codes are in. The bytes do not say
            it: codes of the other format are read as wrong weights, not refused.

    Raises:
        ValueError: tensors that are not uint8 of these shapes on one device, with H
            and I multiples of 128; more than 1024 experts; an unknown format.
    """
    tensors = (w1, w1_scale, w2, w2_scale)
    shapes_ok = all(t.dim() == 3 for t in tensors)
    if shapes_ok:
        E, N1, H = w1.shape[0], w1.shape[1], w2.shape[1]
        I = N1 // 2
        shapes_ok = (
            min(E, H, I) > 0
            and not (N1 % 2 or H % 128 or I % 128)
            and w1.shape[2] == H * 3 // 4
            and w2.shape == (E, H, I * 3 // 4)
            and w1_scale.shape == (E, N1, H // q.BLOCK)
            and w2_scale.shape == (E, H, I // q.BLOCK)
        )
    if not shapes_ok:
        raise ValueError(
            "w1 must be [E, 2I, H * 3 / 4], w1_scale [E, 2I, H / 32], w2 "
            "[E, H, I * 3 / 4] and w2_scale [E, H, I / 32] with H and I multiples of "
            "128, got " + ", ".join(str(tuple(t.shape)) for t in tensors)
        )
    _check_experts(E)
    if any(t.dtype != torch.uint8 for t in tensors):
        raise ValueError(
            "w1, w1_scale, w2 and w2_scale must be uint8 (packed 6-bit codes and "
            "E8M0 scales), got " + ", ".join(str(t.dtype) for t in tensors)
        )
    if any(t.device != w1.device for t in tensors):
        raise ValueError(
            "w1, w1_scale, w2 and w2_scale must be on one device, got "
            + ", ".join(str(t.device) for t in tensors)
        )
    _check_formats(a_fmt, w_fmt)

    def packed(stage, e):
        weights, scales = ((w1, w1_scale), (w2, w2_scale))[stage]
        return weights[e : e + 1], scales[e : e + 1]

    return _prepared_layer(E, H, I, a_fmt, w_fmt, w1.device, packed)


def _check_types(weights, config) -> None:
    if not isinstance(weights, Mxfp6MoeWeights):
        raise TypeError(
            "weights must come from prepare_mxfp6_moe_weights() or "
            "prepare_mxfp6_moe_packed_weights(), got "
            f"{type(weights).__name__}"
        )
    if config is not None and not isinstance(config, Mxfp6MoeConfig):
        raise TypeError(f"config must be Mxfp6MoeConfig, got {type(config).__name__}")


def _check_call(x, weights, topk_weight, topk_ids, config) -> None:
    """Raises for a call outside flydsl_mxfp6_moe's contract, before anything is
    launched: the kernels read raw pointers, so a tensor of another dtype, shape or
    device is read as garbage, not refused."""
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        raise RuntimeError(
            f"flydsl_mxfp6_moe needs {' or '.join(SUPPORTED_GFX)}, got {gfx}"
        )
    _check_types(weights, config)
    _check_experts(weights.experts)
    H = weights.model_dim
    shape = x.shape
    if (
        len(shape) != 2
        or shape[1] != H
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError(
            f"hidden_states must be contiguous bf16 [T, {H}], got {x.dtype} "
            f"{tuple(shape)}"
        )
    # the combine (moe_gather_reduce) writes the output with 32-bit buffer offsets
    if shape[0] * H * 2 >= 2**32:
        raise ValueError(
            f"hidden_states [{shape[0]}, {H}]: the bf16 output must stay below 4 GiB, "
            "the combine addresses it with 32-bit buffer offsets"
        )
    # float ids are refused, not cast: they are the routing weights of a call with
    # its two routing arguments swapped
    ids_shape = topk_ids.shape
    if (
        len(ids_shape) != 2
        or ids_shape[0] != shape[0]
        or not 1 <= ids_shape[1] <= MAX_GATHER_TOPK
        or topk_ids.dtype not in _ID_DTYPES
        or not topk_ids.is_contiguous()
    ):
        raise ValueError(
            f"topk_ids must be contiguous int32 or int64 [{shape[0]}, topk] with topk "
            f"1 to {MAX_GATHER_TOPK}, got {topk_ids.dtype} {tuple(ids_shape)} strides "
            f"{topk_ids.stride()}"
        )
    if (
        topk_weight.shape != ids_shape
        or not topk_weight.is_floating_point()
        or not topk_weight.is_contiguous()
    ):
        raise ValueError(
            f"topk_weight must be contiguous float {tuple(ids_shape)}, got "
            f"{topk_weight.dtype} {tuple(topk_weight.shape)} strides "
            f"{topk_weight.stride()}"
        )
    # weights may be prepared on the CPU, but the kernels read GPU pointers
    dev = weights.w1_frags.device
    if dev.type != "cuda" or not (
        x.device == topk_weight.device == topk_ids.device == dev
    ):
        raise ValueError(
            f"hidden_states ({x.device}), topk_weight ({topk_weight.device}) and "
            f"topk_ids ({topk_ids.device}) must be on the weights' device, a GPU; "
            f"got {dev}"
        )


def flydsl_mxfp6_moe(
    hidden_states: torch.Tensor,
    weights: Mxfp6MoeWeights,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    config: Mxfp6MoeConfig | None = None,
) -> torch.Tensor:
    """The routed-expert sum of one MoE layer (no shared expert, no routed scaling).

    Args:
        hidden_states: contiguous bf16 [T, H].
        weights: the layer, from prepare_mxfp6_moe_weights or
            prepare_mxfp6_moe_packed_weights.
        topk_weight: contiguous float [T, topk] routing weights (cast to fp32).
        topk_ids: contiguous int32 or int64 [T, topk] expert ids, topk 1 to 32
            (MAX_GATHER_TOPK); a slot of an id outside [0, E), such as -1, adds
            nothing to its token.
        config: the kernels to run (mxfp6_moe.policy); None = the tuned row of this
            call's shape where the tuned config has one, else the heuristic's
            (select_config).

    Returns:
        bf16 [T, H] on the hidden_states device. Under torch.compile the call is
        one aiter custom op, flydsl_mxfp6_moe_.

    Raises:
        RuntimeError: not on gfx950; tuned config files that repeat a shape.
        TypeError: weights not a Mxfp6MoeWeights, config not a Mxfp6MoeConfig.
        ValueError: a tensor of another dtype, shape or device than above, or not
            contiguous; an output of 4 GiB or more; a layer of more than 1024 experts
            (MAX_EXPERTS); a config whose stages do not run on its routing tiles, or
            that the kernels cannot run with the layer's activations
            (mxfp6_moe.policy.check_config); a tuned config file with a malformed
            row, or a row that does not fit the layer, or that check_config
            refuses; from the stage wrappers (flydsl_mxfp6_moe_stage1), a config
            that does not fit the prepared weights, token / routed rows of
            4 GiB - 4 KiB or more, or more than 65,535 routing tiles.
    """
    if torch.compiler.is_compiling():
        # the host code below reads raw pointers and the tuned config file
        _check_types(weights, config)
        cells = row_results(config) if config is not None else {}
        return flydsl_mxfp6_moe_(
            hidden_states,
            weights.w1_frags,
            weights.w1_scales,
            weights.w2_frags,
            weights.w2_scales,
            topk_weight,
            topk_ids,
            weights.a_fmt,
            weights.w_fmt,
            cells.get("block_m", 0),
            cells.get("h_layout", ""),
            cells.get("kernelName1", ""),
            cells.get("kernelName2", ""),
        )
    x = hidden_states
    _check_call(x, weights, topk_weight, topk_ids, config)
    T, K = topk_ids.shape
    E, H, I = weights.experts, weights.model_dim, weights.inter_dim
    af, wf = weights.a_fmt, weights.w_fmt
    if T == 0:  # nothing to launch: HIP refuses an empty grid
        return torch.empty(0, H, dtype=torch.bfloat16, device=x.device)
    if topk_ids.dtype != torch.int32:
        # an int64 id outside the int32 range would wrap onto a real expert
        topk_ids = topk_ids.clamp(-1, E).to(torch.int32)
    if topk_weight.dtype != torch.float32:
        topk_weight = topk_weight.float()
    if config is None:
        config = select_config(
            tokens=T,
            topk=K,
            experts=E,
            model_dim=H,
            inter_dim=I,
            a_fmt=af,
            w_fmt=wf,
            slab_n1=weights.slab_n1,
            slab_n2=weights.slab_n2,
            w1_bytes=weights.w1_bytes,
            w2_bytes=weights.w2_bytes,
            cu_num=get_cu_num(),
            gfx=get_gfx_runtime(),
        )
    elif (
        config.stage1.route_m != config.route_m
        or config.stage2.route_m != config.route_m
    ):
        raise ValueError(
            f"config: both stages must run on the {config.route_m}-row routing tiles, "
            f"got {config.stage1} and {config.stage2}"
        )
    else:
        check_config(config, af)
    ridx, pos, texp, M = flydsl_mxfp6_moe_route(topk_ids, E, config.route_m)
    xa, xs = flydsl_mxfp6_moe_quant_rows(x, af)
    # stage 1 writes h already MX-quantized (stage-2 A rows + [M, KQ, 4] scales)
    ha = torch.empty(M, I * q.FORMATS[af][3] // 8, dtype=torch.uint8, device=x.device)
    hs = torch.empty(M, q.kq(I), 4, dtype=torch.int32, device=x.device)
    flydsl_mxfp6_moe_stage1(
        x_rows=xa,
        x_scales=xs,
        ridx=ridx,
        texp=texp,
        w1_frags=weights.w1_frags,
        w1_scales=weights.w1_scales,
        h_rows=ha,
        h_scales=hs,
        model_dim=H,
        inter_dim=I,
        a_fmt=af,
        w_fmt=wf,
        config=config.stage1,
        h_layout=config.h_layout,
    )
    o = torch.empty(M, H, dtype=torch.bfloat16, device=x.device)
    flydsl_mxfp6_moe_stage2(
        h_rows=ha,
        h_scales=hs,
        ridx=ridx,
        texp=texp,
        w2_frags=weights.w2_frags,
        w2_scales=weights.w2_scales,
        out=o,
        model_dim=H,
        inter_dim=I,
        a_fmt=af,
        w_fmt=wf,
        config=config.stage2,
        h_layout=config.h_layout,
    )
    return flydsl_mxfp6_moe_combine(o, pos, topk_weight)


def _flydsl_mxfp6_moe_fake(hidden_states: torch.Tensor, *args, **kwargs):
    return torch.empty(
        hidden_states.shape, dtype=torch.bfloat16, device=hidden_states.device
    )


@torch_compile_guard(mutates_args=[], gen_fake=_flydsl_mxfp6_moe_fake)
def flydsl_mxfp6_moe_(
    hidden_states: torch.Tensor,
    w1_frags: torch.Tensor,
    w1_scales: torch.Tensor,
    w2_frags: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    a_fmt: str,
    w_fmt: str,
    route_m: int = 0,
    h_layout: str = "",
    kernel1: str = "",
    kernel2: str = "",
) -> torch.Tensor:
    """flydsl_mxfp6_moe as the aiter custom op torch.compile records: the layer as
    its four tensors and formats, the config as the cells of a tuned row that names
    it (mxfp6_moe.policy.row_results; route_m 0 = None)."""
    config = None
    if route_m:
        config = row_config(
            {
                "block_m": route_m,
                "h_layout": h_layout,
                "kernelName1": kernel1,
                "kernelName2": kernel2,
            }
        )
    weights = _layer(w1_frags, w2_frags, w1_scales, w2_scales, a_fmt, w_fmt)
    return flydsl_mxfp6_moe(
        hidden_states, weights, topk_weight, topk_ids, config=config
    )


def _layer(w1, w2, w1_scale, w2_scale, a_fmt: str, w_fmt: str) -> Mxfp6MoeWeights:
    """The prepared layer of its four tensors, for a_fmt activations and w_fmt
    weights. Raises ValueError unless they are the four tensors of one prepared
    layer: the kernels read raw pointers."""
    _check_formats(a_fmt, w_fmt)
    if w1_scale is None or w2_scale is None:
        raise ValueError(
            "MXFP6 weights take w1_scale and w2_scale, the w1_scales and w2_scales "
            "of the prepared layer"
        )
    if w1.dim() != 5 or w2.dim() != 5:
        raise ValueError(
            "w1, w1_scale, w2 and w2_scale must be the w1_frags, w1_scales, w2_frags "
            "and w2_scales of one prepared layer (Mxfp6MoeWeights), got "
            + ", ".join(
                f"{t.dtype} {tuple(t.shape)}" for t in (w1, w1_scale, w2, w2_scale)
            )
        )
    # the rest of the layer is checked when it is made (Mxfp6MoeWeights)
    E, H, I = w1.shape[0], 128 * w1.shape[2], 128 * w2.shape[2]
    _, bn1, bn2 = _layer_shapes(E, H, I, a_fmt)
    return Mxfp6MoeWeights(
        experts=E,
        model_dim=H,
        inter_dim=I,
        a_fmt=a_fmt,
        w_fmt=w_fmt,
        w1_frags=w1,
        w1_scales=w1_scale,
        w2_frags=w2,
        w2_scales=w2_scale,
        slab_n1=bn1,
        slab_n2=bn2,
        # not nbytes: torch.compile(dynamic=True) traces this with symbolic strides
        w1_bytes=w1.numel() * w1.element_size()
        + w1_scale.numel() * w1_scale.element_size(),
        w2_bytes=w2.numel() * w2.element_size()
        + w2_scale.numel() * w2_scale.element_size(),
    )
