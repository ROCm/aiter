# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of MegaMoeTP's small-M chain: the decode-size (8-128 row) MoE of E128 top-4, H6144 / I768 with MXFP4
routed experts and an MXFP8 shared expert (MiniMax-M3.1 at TP4), gfx950. Reached through
``MegaMoeTP.small_weights`` / ``small_ok`` / ``forward_small`` (``aiter.ops.flydsl.mega_moe_tp``).

``forward_small`` runs, in three or four launches and without a sort launch:

1. the router: split-K gate GEMM (fp32 gate, bf16x3), biased sigmoid top-4 with the routed scale folded into the
   weights, and the MXFP4 (routed) / MXFP8 (shared) input quant (``decode_router_chain.route_quant_small``),
2. routed GEMM1 (+ SwiGLU-OAI, limit 7, + MXFP4 quant) and GEMM2 (+ top-k weighting) with the shared expert folded
   into both launches (``decode_expert_gemms``; GEMM1 builds its expert blocks from the ids),
3. the four weighted slot rows plus the shared expert summed to BF16 (``moe_slots_shared_reduce``).

The launch config of a row count is ``small_cfg(rows)``: the tuned table below, one entry per padded row count
(``get_padded_M``). ``small_weights`` builds, once per layer, every derived tensor of the shared expert and of the
router; the routed weights are read in place, only their gate / up scales are re-laid (once per scale tensor,
cached: run a first eager call before CUDA-graph capture).

The kernel modules are imported inside the functions: importing this module compiles and launches nothing.
"""

import functools
import importlib.util

import torch

from aiter import dtypes
from aiter.moev2.shapes import get_padded_M

from .decode_moe_cfg import E, ExpertCfg, H, I, RouterCfg

SMALL_ROWS = (8, 128)

# padded row count -> (expert tiles, router launch): the tuned configs (gfx950, 256 CUs). Every expert tiling gives
# the same bits; a router split-K fixes the fp32 sum order of the logits.
_TABLE = {
    8: (
        ExpertCfg(16, 4, 3, 64, 3, 256, 2, None),
        RouterCfg("direct", 48, 64),
    ),
    16: (
        ExpertCfg(16, 4, 2, 64, 6, 128, 2, None),
        RouterCfg("direct", 48, 64),
    ),
    32: (
        ExpertCfg(32, 4, 2, 128, 2, 256, 3, (3, 0)),
        RouterCfg("nblocks", 24, 64, waves=2, nbw=1, quant=0),
    ),
    64: (
        ExpertCfg(32, 4, 2, 128, 6, 256, 3, (3, 0)),
        RouterCfg("nblocks", 24, 64, waves=4, nbw=1, quant=1),
    ),
    128: (
        ExpertCfg(64, 4, 1, 128, 3, 256, 3, (3, 0)),
        RouterCfg("nblocks", 16, 128, waves=4, nbw=1, quant=1),
    ),
}

_FP4_DTYPES = (dtypes.fp4x2, torch.uint8)
_FP8_DTYPES = (torch.float8_e4m3fn, torch.uint8)
_E8M0_DTYPES = (dtypes.fp8_e8m0, torch.uint8)
_SHUFFLE_LAYOUT = (16, 16)
_KEYS = ("sw1", "ss13", "sw2", "ss2", "gate", "lines", "bias")
# (routed w13 scale re-layout, its source) by the source's storage: the routed scales come with every call
_S13: dict = {}
_PLANS: dict = {}


def small_cfg(rows: int) -> tuple[ExpertCfg, RouterCfg]:
    """The tuned ``(ExpertCfg, RouterCfg)`` of ``rows`` (8-128)."""
    return _TABLE[get_padded_M(rows)]


@functools.cache
def _available() -> bool:
    """FlyDSL is installed and the live GPU is a gfx950."""
    if importlib.util.find_spec("flydsl") is None or not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950"


def small_ok(rows: int) -> bool:
    """``forward_small`` serves ``rows`` here: 8-128 rows on a gfx950 with FlyDSL."""
    return SMALL_ROWS[0] <= rows <= SMALL_ROWS[1] and _available()


# ---------------------------------------------------------------- derived layouts


def routed_w13_scale_layout(w13_scale: torch.Tensor) -> torch.Tensor:
    """e8m0 routed w13 scales in ``shuffle_scale`` layout ([E, 2I, H / 32] gate rows then up rows) -> the gate / up
    interleaved shuffle GEMM1 reads: undo the shuffle to row-major, shuffle again with ``is_guinterleave``.
    """
    from aiter.ops.shuffle import shuffle_scale

    e, n, k32 = w13_scale.shape
    t = w13_scale.reshape(e * n // 32, k32 // 8, 4, 16, 2, 2)
    raw = t.permute(0, 5, 3, 1, 4, 2).reshape(e, n, k32)
    return shuffle_scale(
        raw.reshape(e * n, k32), e, is_guinterleave=True, gate_up=True
    ).view(torch.uint8)


def _shared_s13_layout(s13: torch.Tensor) -> torch.Tensor:
    b13 = s13.view(torch.uint8).reshape(48, 2, 16, 24, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return b13.contiguous()


def _shared_s2_layout(s2: torch.Tensor) -> torch.Tensor:
    b2 = s2.view(torch.uint8).reshape(192, 2, 16, 3, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return b2.contiguous()


def shared_scale_layouts(s13: torch.Tensor, s2: torch.Tensor):
    """Row-major e8m0 scales of the shared gate_up [2I, H / 32] and down [H, I / 32] -> the tile layouts (pure
    permutations)."""
    return _shared_s13_layout(s13), _shared_s2_layout(s2)


def _settle(t: torch.Tensor) -> None:
    """Wait for the launches that fill a derived tensor: it is complete before another stream can see it."""
    if t.is_cuda:
        torch.cuda.synchronize(t.device)


def _routed_s13(w1_scale: torch.Tensor) -> torch.Tensor:
    """``routed_w13_scale_layout`` of the routed gate / up scales, built once per scale tensor."""
    src = w1_scale.view(torch.uint8).view(E, 2 * I, H // 32)
    try:
        version = src._version
    except RuntimeError:  # inference tensors have no version counter
        version = -1
    key = (src.data_ptr(), tuple(src.stride()), src.device, version)
    hit = _S13.get(key)
    if hit is None:
        built = routed_w13_scale_layout(src)
        _settle(built)
        # published only when complete, and with its source: while the entry exists the source's storage address
        # cannot be recycled by another tensor (same version counter would alias the key)
        hit = _S13[key] = (built, src)
    return hit[0]


def clear_small_cache() -> None:
    """Forget the re-laid routed scales (call after routed scales are replaced in place)."""
    _S13.clear()


# ---------------------------------------------------------------- weights


def small_weights(
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    router_weight,
    router_bias,
) -> dict | None:
    """What the chain keeps per layer, built here once (call it at weight loading, not per step).

    Args:
        shared_w1, shared_w1_scale: the shared expert's gate_up weight, row-major MXFP8 as in the checkpoint: one
            byte E4M3FN [2I, H] (gate rows, then up rows) and its E8M0 scale [2I, H / 32].
        shared_w2, shared_w2_scale: its down weight [H, I] and scale [H, I / 32].
        router_weight, router_bias: the router gate [128, 6144] and the selection bias [128], any float dtype.

    Returns:
        A dict of tensors for ``forward_small`` (the keys are private to aiter): the (16, 16)-shuffled shared
        weights, the shared scales in the tile layouts, the fp32 gate, its line layout and the fp32 bias. Every
        tensor is complete when this returns. None when the chain is not available (no FlyDSL, a device that is
        not one gfx950 GPU) or the shapes are not E128 / H6144 / I768.

    Raises:
        ValueError: a tensor of the right shape in another encoding (the weights must be one-byte E4M3FN or opaque
            uint8, the scales E8M0 or opaque uint8, the router tensors floating point).
    """
    tensors = (
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        router_weight,
        router_bias,
    )
    if not _available() or not all(isinstance(t, torch.Tensor) for t in tensors):
        return None
    if not (
        tuple(shared_w1.shape[-2:]) == (2 * I, H)
        and shared_w1.numel() == 2 * I * H
        and shared_w1_scale.numel() == 2 * I * H // 32
        and tuple(shared_w2.shape[-2:]) == (H, I)
        and shared_w2.numel() == H * I
        and shared_w2_scale.numel() == H * I // 32
        and tuple(router_weight.shape) == (E, H)
        and router_bias.numel() == E
    ):
        return None
    from aiter.ops.shuffle import shuffle_weight

    from .decode_router_common import on_supported_device
    from .decode_router_gemm import router_line_layout

    if not on_supported_device(*tensors):
        return None
    if shared_w1.dtype not in _FP8_DTYPES or shared_w2.dtype not in _FP8_DTYPES:
        raise ValueError(
            "small_weights: the shared expert weights must be float8_e4m3fn (MXFP8) or uint8, got "
            f"{shared_w1.dtype} / {shared_w2.dtype}"
        )
    if (
        shared_w1_scale.dtype not in _E8M0_DTYPES
        or shared_w2_scale.dtype not in _E8M0_DTYPES
    ):
        raise ValueError(
            "small_weights: the shared expert scales must be E8M0 (float8_e8m0fnu or uint8), got "
            f"{shared_w1_scale.dtype} / {shared_w2_scale.dtype}"
        )
    if not (router_weight.is_floating_point() and router_bias.is_floating_point()):
        raise ValueError("small_weights: the router gate / bias must be floating point")
    # the shared operands are shuffled here: one that already went through aiter.ops.shuffle would be shuffled twice
    tags = (
        "is_shuffled",
        "aiter_shuffle_layout",
        "gate_up_interleave",
        "a8w4_gfx942_layout",
    )
    for name, t in zip(
        ("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale"), tensors
    ):
        if any(getattr(t, tag, None) for tag in tags):
            raise ValueError(
                f"small_weights: {name} must be row-major (it carries a shuffle tag)"
            )
    fp8 = torch.float8_e4m3fn
    u8 = lambda t: t.view(torch.uint8).view(-1)
    sw1 = shuffle_weight(shared_w1.contiguous().view(fp8), layout=_SHUFFLE_LAYOUT)
    sw2 = shuffle_weight(shared_w2.contiguous().view(fp8), layout=_SHUFFLE_LAYOUT)
    ss13 = _shared_s13_layout(shared_w1_scale.contiguous().reshape(2 * I, H // 32))
    ss2 = _shared_s2_layout(shared_w2_scale.contiguous().reshape(H, I // 32))
    gate = router_weight.to(torch.float32).contiguous()
    small = {
        "sw1": u8(sw1),
        "ss13": u8(ss13),
        "sw2": u8(sw2),
        "ss2": u8(ss2),
        "gate": gate,
        "lines": router_line_layout(gate),
        "bias": router_bias.to(torch.float32).reshape(E).contiguous(),
    }
    _settle(gate)
    return small


# ---------------------------------------------------------------- forward


def _weight_layout_conflict(w: torch.Tensor) -> str | None:
    """The tag of ``aiter.ops.shuffle`` on a preshuffled weight that names another layout than the one the tiles
    read (``shuffle_weight(w, (16, 16))``: gate rows then up rows), or None. An untagged ``is_shuffled`` weight is
    taken as that layout."""
    layout = getattr(w, "aiter_shuffle_layout", None)
    if layout is not None and tuple(layout) != _SHUFFLE_LAYOUT:
        return f"aiter_shuffle_layout={tuple(layout)}"
    for tag in ("aiter_shuffle_is_guinterleave", "gate_up_interleave"):
        if getattr(w, tag, False):
            return f"{tag}=True"
    if getattr(w, "a8w4_gfx942_layout", False):
        return "a8w4_gfx942_layout=True"
    return None


def _check(x, w1, w1_scale, w2, w2_scale, small) -> str | None:
    """Why the operands are outside the kernels' contract, or None. Metadata only (no sync)."""
    if not isinstance(small, dict) or any(k not in small for k in _KEYS):
        return "small must be the dict small_weights returned"
    n, dev = x.shape[0], x.device
    if x.dtype != torch.bfloat16 or tuple(x.shape) != (n, H) or not x.is_contiguous():
        return f"x must be contiguous bf16 [rows, {H}], got {x.dtype} {tuple(x.shape)}"
    if small["gate"].device != dev:
        return f"x is on {dev}, the small weights on {small['gate'].device}"
    for name, w, nbytes in (("w1", w1, E * I * H), ("w2", w2, E * H * I // 2)):
        if not isinstance(w, torch.Tensor) or w.numel() != nbytes:
            return f"{name} is not the E128 H6144 I768 MXFP4 routed weight"
        if w.dtype not in _FP4_DTYPES:
            return f"{name} must be MXFP4 (float4_e2m1fn_x2 or uint8), got {w.dtype}"
        if not getattr(w, "is_shuffled", False):
            return f"{name} must be preshuffled (is_shuffled=True)"
        why = _weight_layout_conflict(w)
        if why is not None:
            return f"{name} is tagged {why}: needs the {_SHUFFLE_LAYOUT} preshuffle with separated gate / up rows"
        if not w.is_contiguous() or w.device != dev:
            return f"{name} must be contiguous on {dev}"
    for name, s, nbytes in (
        ("w1_scale", w1_scale, E * 2 * I * H // 32),
        ("w2_scale", w2_scale, E * H * I // 32),
    ):
        if not isinstance(s, torch.Tensor) or s.numel() != nbytes:
            return f"{name} is not the routed weight's [N, K / 32] scale"
        if s.dtype not in _E8M0_DTYPES:
            return f"{name} must be E8M0 (float8_e8m0fnu or uint8), got {s.dtype}"
        # shuffle_scale(..., is_guinterleave=True) tags its result: the routed scales are read in the plain
        # ``shuffle_scale`` layout (gate rows, then up rows)
        for tag in ("gate_up_interleave", "a8w4_gfx942_layout"):
            if getattr(s, tag, False):
                return f"{name} is tagged {tag}=True: needs the separated shuffle_scale layout"
        if not s.is_contiguous() or s.device != dev:
            return f"{name} must be contiguous on {dev}"
    return None


def _describe(t) -> str:
    if not isinstance(t, torch.Tensor):
        return type(t).__name__
    return f"{t.dtype} {tuple(t.shape)} on {t.device}"


def _plan(rows: int):
    plan = _PLANS.get(rows)
    if plan is None:
        from .decode_expert_gemms import get_plan

        plan = get_plan(rows, small_cfg(rows)[0].to_tiles(), w13_split=True)
        _PLANS[rows] = plan
    return plan


def forward_small(
    x,
    w1,
    w1_scale,
    w2,
    w2_scale,
    small,
    routed_scaling_factor=2.0,
    num_valid_rows=None,
) -> torch.Tensor:
    """The whole MoE layer for 8-128 rows: ``sum_k weight_k * expert_k(x) + shared(x)`` of this rank's inter slice.

    Args:
        x: bf16 [rows, 6144], contiguous.
        w1, w2: the routed MXFP4 experts, ``shuffle_weight(w, (16, 16))`` layout (``is_shuffled``): gate_up
            [E, 2I, H / 2] with gate rows then up rows, down [E, H, I / 2].
        w1_scale, w2_scale: their E8M0 scales in ``shuffle_scale`` layout, flat or viewed ([E, 2I, H / 32] /
            [E, H, I / 32]).
        small: ``small_weights(...)`` of the layer (shared expert and router).
        routed_scaling_factor: folded into the top-k weights.
        num_valid_rows: a one-element int32 / int64 tensor on x's device (a CUDA-graph bucket's real row count),
            read on the device by the router launches: the rows from it on are padding, are not read (whatever
            they hold) and come back as zeros. None: every row is real.

    Returns:
        bf16 [rows, 6144], TP-partial: the caller's all-reduce sums the ranks.

    Raises:
        ValueError: rows outside 8-128 or an operand outside the contract (dtype, shape, layout tag, device).
    """
    from ..moe_slots_shared_reduce import moe_slots_shared_reduce
    from .decode_expert_gemms import decode_expert_gemms
    from .decode_router_chain import route_quant_small

    rows = x.shape[0] if isinstance(x, torch.Tensor) and x.dim() == 2 else 0
    if not (SMALL_ROWS[0] <= rows <= SMALL_ROWS[1]):
        raise ValueError(
            f"MegaMoeTP.forward_small: {rows} rows (covers {SMALL_ROWS[0]}-{SMALL_ROWS[1]} rows of [rows, {H}])"
        )
    why = _check(x, w1, w1_scale, w2, w2_scale, small)
    if why is not None:
        raise ValueError(f"MegaMoeTP.forward_small: {why}")
    routed = route_quant_small(
        x,
        small["gate"],
        small["lines"],
        small["bias"],
        routed_scaling_factor,
        small_cfg(rows)[1],
        num_valid_rows,
    )
    if routed is None:
        raise ValueError(
            "MegaMoeTP.forward_small: the router does not take these operands (x and the small weights on one "
            "gfx950 device, num_valid_rows a one-element int32 / int64 tensor on it), got x on "
            f"{x.device}, num_valid_rows {_describe(num_valid_rows)}"
        )
    (xq, xs), (q8, s8), topk_weight, topk_ids = routed
    u8 = lambda t: t.view(torch.uint8).view(-1)
    slots, shared = decode_expert_gemms(
        _plan(rows),
        u8(xq),
        u8(xs),
        u8(q8),
        u8(s8),
        (u8(w1), u8(_routed_s13(w1_scale)), u8(w2), u8(w2_scale)),
        (small["sw1"], small["ss13"], small["sw2"], small["ss2"]),
        topk_ids,
        topk_weight,
    )
    # dropped routes (ids outside [0, E)) leave their GEMM2 slot rows unwritten: the reduction masks them
    return moe_slots_shared_reduce(slots, shared, topk_ids=topk_ids, num_experts=E)


__all__ = [
    "SMALL_ROWS",
    "clear_small_cache",
    "forward_small",
    "small_cfg",
    "small_ok",
    "small_weights",
]
