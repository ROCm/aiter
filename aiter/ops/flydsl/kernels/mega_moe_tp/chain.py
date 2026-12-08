# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Technique source: amd-kernels moe/mxfp4_h6144_i768_e128_top4/ (chain.py, router_gemm.py, layout.py, experts_a4w4_small.py)

"""MegaMoeTP's chain of launches for decode-size steps (host side): 8-128 rows of the E128 top-4, H6144 / I768
MoE with MXFP4 routed experts and an MXFP8 shared expert (MiniMax-M3.1 at TP4), gfx950. Reached through
``MegaMoeTP.small_weights`` / ``small_ok`` / ``forward_small`` (``aiter.ops.flydsl.mega_moe_tp``).

``forward_small`` runs four (five above ``FUSED_SUM_ROWS`` rows) ordinary launches, none of them a sort:

1. the router GEMM: split-K gate GEMM (fp32 gate, bf16x3) -> fp32 partials,
2. the top-k: biased sigmoid top-4 with the routed scale folded into the weights. The MXFP4 (routed) / MXFP8
   (shared) input quant rides in this launch or, by the tuned row, in the router GEMM's (1 and 2:
   ``route_quant_small``, kernels in ``chain_router.py``),
3. GEMM1: routed gate / up (+ SwiGLU-OAI, limit 7, + MXFP4 quant) with the shared expert's folded in; it builds
   its expert blocks from the ids,
4. GEMM2: routed down (+ top-k weighting) with the shared expert's folded in (3 and 4: ``expert_gemms``, kernels
   in ``chain_gemm.py``); up to ``FUSED_SUM_ROWS`` rows it also sums the four weighted slot rows plus the shared
   expert to BF16 as they are written,
5. above ``FUSED_SUM_ROWS`` rows, that sum as its own launch (``moe_slots_shared_reduce``).

The launch config of a row count is ``small_cfg(rows)``: the row of the nearest tuned count from it up in
configs/mega_moe_tp_chain_tuned.csv (``AITER_CONFIG_MEGA_MOE_TP_CHAIN``) for the device's gfx / cu_num. A device or
a row count without a tuned row is not served (``small_weights`` None, ``small_ok`` False).

``small_weights`` builds, once per layer, every derived tensor of the shared expert and of the router; the routed
weights are read in place, only their gate / up scales are re-laid (once per scale tensor, cached: run a first
eager call before CUDA-graph capture).
"""

from __future__ import annotations

import functools
import struct
from dataclasses import dataclass

import torch

from aiter import dtypes, logger
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_gfx_runtime, get_gfx_runtime_for_device
from aiter.ops.shuffle import shuffle_scale, shuffle_weight

from ..moe_slots_shared_reduce import moe_slots_shared_reduce
from ..moe_sorting_onewg import max_sorted_rows
from ..tensor_shim import _run_compiled
from ..topk.topk_launch import _launcher_on
from .chain_gemm import (
    TOPK,
    E,
    H,
    I,
    compile_gemm1_shared_first,
    compile_gemm2_shared_first,
    id_pairs_for,
)
from .chain_router import (
    compile_router_direct,
    compile_router_nblocks,
    compile_topk,
)
from .common import device_key, nearest, tuned_rows

SMALL_ROWS = (8, 128)
# up to this many rows GEMM2's launch also sums the slot and shared rows (GEMM1's launch writes their sentinel);
# above it the sentinel fill costs GEMM1 more than the separate reduce launch (gfx950, 128 rows: +2.3 us / layer)
FUSED_SUM_ROWS = 64
# The kernels issue ``mfma_f32_16x16x32_bf16`` and the scaled MFMA (gfx950 only) on 64-lane waves.
SUPPORTED_ARCH = "gfx950"

_FP4_DTYPES = (dtypes.fp4x2, torch.uint8)
_FP8_DTYPES = (torch.float8_e4m3fn, torch.uint8)
_E8M0_DTYPES = (dtypes.fp8_e8m0, torch.uint8)
_SHUFFLE_LAYOUT = (16, 16)
_LINES_SHAPE = (192, 8, 2, 4, 16, 4)  # ``router_line_layout``
_KEYS = ("sw1", "ss13", "sw2", "ss2", "gate", "lines", "bias")


# ---------------------------------------------------------------- launch configs


@dataclass(frozen=True)
class ExpertCfg:
    """Tile knobs of the routed + shared-expert GEMM pair. All outputs are bit-identical for every legal value
    (the K order is kept), so these only trade latency.

    sh_bm: rows per shared gate/up tile; sh_kw: its K-waves; sh_pf: its prefetch depth; sh_tn: columns per shared
    down tile; g1_pf: routed GEMM1 prefetch; g2_tn: routed GEMM2 columns per tile; g2_pf: its prefetch;
    g1_prio: GEMM1 prologue issue priority ``(a, b)`` or None.
    """

    sh_bm: int
    sh_kw: int
    sh_pf: int
    sh_tn: int
    g1_pf: int
    g2_tn: int
    g2_pf: int
    g1_prio: tuple | None = None


@dataclass(frozen=True)
class RouterCfg:
    """The split-K router GEMM (x bf16 [m, 6144] x gate fp32 [128, 6144], bf16x3) and the input-quant placement.

    kind: ``direct`` (1-16 rows, no LDS, line-layout gate copy) or ``nblocks`` (any rows, the generic tile);
    split_k / block_k: the K split and the K per step (the partials' sum order); waves: waves per workgroup (each
    takes whole 16-row m-tiles); nbw: n-blocks per workgroup; quant: 0 the quant stays in the top-k launch,
    1 appended to the router launch. ``direct`` ignores waves / nbw / quant (kept 0).
    """

    kind: str
    split_k: int
    block_k: int
    waves: int = 0
    nbw: int = 0
    quant: int = 0

    def fits(self, m: int) -> bool:
        """``direct`` is the 16-row tile whose quant stays in the top-k launch; ``nblocks`` takes any row count."""
        if self.kind == "direct":
            return m <= 16 and self.quant == 0
        return self.kind == "nblocks"


_EXPERT_COLS = ("sh_bm", "sh_kw", "sh_pf", "sh_tn", "g1_pf", "g2_tn", "g2_pf")
_ROUTER_COLS = ("split_k", "block_k", "waves", "nbw", "quant")


def _row_cfg(row: dict) -> tuple[ExpertCfg, RouterCfg]:
    """The launch configs of one csv row (``g1_prio``: empty or ``a:b``); KeyError / ValueError on a malformed
    one."""
    prio = row.get("g1_prio") or ""
    return (
        ExpertCfg(
            *(int(row[k]) for k in _EXPERT_COLS),
            tuple(int(v) for v in prio.split(":")) if prio else None,
        ),
        RouterCfg(row["router"], *(int(row[k]) for k in _ROUTER_COLS)),
    )


@functools.cache
def _tuned(index: int) -> dict:
    """{tuned rows: (ExpertCfg, RouterCfg)} of GPU ``index``: the rows of the tuned csv for its gfx / cu_num,
    read once per process. A row that does not parse, or whose router does not take its row count, is left out;
    {} when the table cannot be read (the chain is then not served: fail closed, never raise).
    """
    try:
        key = {
            **device_key(torch.device("cuda", index)),
            # the live GPU's arch, not the build target ``device_key`` reports (``get_gfx()``): a multi-arch build
            # on a gfx950 node still finds its rows
            "gfx": _arch_of(index),
            "model_dim": H,
            "inter_dim": I,
            "experts": E,
            "topk": TOPK,
        }
        path = AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_CHAIN_FILE
        rows = tuned_rows(path, key, "tokens")
    except Exception as e:  # noqa: BLE001 -- any table problem means "not served here"
        logger.warning(
            f"MegaMoeTP small-M chain: tuned table not read ({e!r}); not served"
        )
        return {}
    table = {}
    for tokens, row in rows.items():
        try:
            cfg = _row_cfg(row)
        except (KeyError, TypeError, ValueError) as e:
            logger.warning(
                f"MegaMoeTP small-M chain: tuned row of {tokens} rows dropped ({e!r})"
            )
            continue
        if cfg[1].fits(tokens):
            table[tokens] = cfg
    return table


def small_cfg(rows: int, device=None) -> tuple[ExpertCfg, RouterCfg] | None:
    """The tuned ``(ExpertCfg, RouterCfg)`` of ``rows`` on ``device`` (None: the current GPU), None without a
    tuned row."""
    index = getattr(device, "index", None)
    if index is None:
        index = torch.cuda.current_device()
    return nearest(_tuned(index), rows)


@functools.cache
def _available() -> bool:
    """The live GPU is a gfx950."""
    if not torch.cuda.is_available():
        return False
    return get_gfx_runtime() == SUPPORTED_ARCH


def small_ok(rows: int) -> bool:
    """``forward_small`` serves ``rows`` here: 8-128 rows on a gfx950 with a tuned row."""
    return (
        SMALL_ROWS[0] <= rows <= SMALL_ROWS[1]
        and _available()
        and small_cfg(rows) is not None
    )


# ---------------------------------------------------------------- devices and launches


@functools.cache
def _arch_of(index: int) -> str:
    return get_gfx_runtime_for_device(index)


def on_supported_device(*tensors) -> bool:
    """True when every tensor is CUDA storage on one device whose arch the kernels target. A launch on anything else
    would hand a host or foreign-device address to the GPU, or issue an instruction the arch lacks.
    """
    dev = tensors[0].device
    return (
        dev.type == "cuda"
        and all(t.device == dev for t in tensors)
        and _arch_of(dev.index) == SUPPORTED_ARCH
    )


def _launch(exe, device: torch.device, *args) -> None:
    """``_run_compiled`` on ``device`` with that device's stream: one launcher (and compiled handle) per GPU, since
    a handle built on one GPU does not launch on another (see aiter/ops/flydsl/AGENTS.md, compiled-handle caches).
    """
    with torch.cuda.device(device):
        _run_compiled(
            _launcher_on(exe, device.index), *args, torch.cuda.current_stream(device)
        )


def _settle(t: torch.Tensor) -> None:
    """Wait for the launches that fill a derived tensor: it is complete before another stream can see it."""
    if t.is_cuda:
        torch.cuda.synchronize(t.device)


# ---------------------------------------------------------------- derived layouts


def router_line_layout(weight: torch.Tensor) -> torch.Tensor:
    """FP32 [128, 6144] -> [192, 8, 2, 4, 16, 4]: a wave's 64 lanes read eight complete 128-byte lines. A pure
    permutation, run once at weight loading."""
    assert weight.shape == (E, H) and weight.dtype == torch.float32
    return weight.reshape(8, 16, 192, 4, 2, 4).permute(2, 0, 4, 3, 1, 5).contiguous()


def routed_w13_scale_layout(w13_scale: torch.Tensor) -> torch.Tensor:
    """e8m0 routed w13 scales in ``shuffle_scale`` layout ([E, 2I, H / 32] gate rows then up rows) -> the gate / up
    interleaved shuffle GEMM1 reads: undo the shuffle to row-major, shuffle again with ``is_guinterleave``.
    """
    e, n, k32 = w13_scale.shape
    t = w13_scale.reshape(e * n // 32, k32 // 8, 4, 16, 2, 2)
    raw = t.permute(0, 5, 3, 1, 4, 2).reshape(e, n, k32)
    return shuffle_scale(
        raw.reshape(e * n, k32), e, is_guinterleave=True, gate_up=True
    ).view(torch.uint8)


def _shared_s13_layout(s13: torch.Tensor) -> torch.Tensor:
    """Row-major e8m0 scales of the shared gate_up [2I, H / 32] -> the tile layout (a pure permutation)."""
    b13 = s13.view(torch.uint8).reshape(48, 2, 16, 24, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return b13.contiguous()


def _shared_s2_layout(s2: torch.Tensor) -> torch.Tensor:
    """Row-major e8m0 scales of the shared down [H, I / 32] -> the tile layout (a pure permutation)."""
    b2 = s2.view(torch.uint8).reshape(192, 2, 16, 3, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return b2.contiguous()


def _routed_s13(w1_scale: torch.Tensor, small: dict) -> torch.Tensor:
    """``routed_w13_scale_layout`` of the routed gate / up scales, built on the layer's first call and kept in its
    ``small`` dict (one entry: it lives and dies with the layer's weights; another scale tensor replaces it).
    """
    src = w1_scale.view(torch.uint8).view(E, 2 * I, H // 32)
    try:
        version = src._version
    except RuntimeError:  # inference tensors have no version counter
        version = -1
    key = (src.data_ptr(), tuple(src.stride()), src.device, version)
    hit = small.get("_s13")
    if hit is None or hit[0] != key:
        built = routed_w13_scale_layout(src)
        _settle(built)
        # published only when complete, and with its source: while the entry exists the source's storage address
        # cannot be recycled by another tensor (same version counter would alias the key)
        hit = small["_s13"] = (key, built, src)
    return hit[1]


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
        tensor is complete when this returns. None when the chain is not available (a device that is not one
        gfx950 GPU with tuned rows) or the shapes are not E128 / H6144 / I768.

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
    if not on_supported_device(*tensors) or not _tuned(shared_w1.device.index):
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


# ---------------------------------------------------------------- operand checks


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


def _describe(t) -> str:
    if not isinstance(t, torch.Tensor):
        return type(t).__name__
    return f"{t.dtype} {tuple(t.shape)} on {t.device}"


def _router_reject(x, num_valid_rows) -> str:
    return (
        "the router does not take these operands (x and the small weights on one gfx950 device, num_valid_rows a "
        f"one-element int32 / int64 tensor on it), got x on {x.device}, num_valid_rows {_describe(num_valid_rows)}"
    )


def _check(x, w1, w1_scale, w2, w2_scale, small, num_valid_rows) -> str | None:
    """Why the operands are outside the kernels' contract, or None: the one validation pass of ``forward_small``
    (the launches below it bind their buffers from the row count and do not look at the tensors again; only
    ``num_valid_rows`` is taken, and refused, where the router reads it). Metadata only (no sync).
    """
    if not isinstance(small, dict) or not all(
        isinstance(small.get(k), torch.Tensor) for k in _KEYS
    ):
        return "small must be the dict small_weights returned"
    n, dev = x.shape[0], x.device
    if x.dtype != torch.bfloat16 or tuple(x.shape) != (n, H) or not x.is_contiguous():
        return f"x must be contiguous bf16 [rows, {H}], got {x.dtype} {tuple(x.shape)}"
    if small["gate"].device != dev:
        return f"x is on {dev}, the small weights on {small['gate'].device}"
    # [experts, N, K / 2] packed MXFP4: an equal byte count of another expert shape is not this layer's
    for name, w, shape in (
        ("w1", w1, (E, 2 * I, H // 2)),
        ("w2", w2, (E, H, I // 2)),
    ):
        if not isinstance(w, torch.Tensor) or tuple(w.shape) != shape:
            return f"{name} is not the E128 H6144 I768 MXFP4 routed weight {shape}"
        if w.dtype not in _FP4_DTYPES:
            return f"{name} must be MXFP4 (float4_e2m1fn_x2 or uint8), got {w.dtype}"
        if not getattr(w, "is_shuffled", False):
            return f"{name} must be preshuffled (is_shuffled=True)"
        why = _weight_layout_conflict(w)
        if why is not None:
            return f"{name} is tagged {why}: needs the {_SHUFFLE_LAYOUT} preshuffle with separated gate / up rows"
        if not w.is_contiguous() or w.device != dev:
            return f"{name} must be contiguous on {dev}"
    for name, s, shape in (
        ("w1_scale", w1_scale, (E, 2 * I, H // 32)),
        ("w2_scale", w2_scale, (E, H, I // 32)),
    ):
        # flat or [experts * N, K / 32] as the shuffle helpers leave it, or per expert
        if (
            not isinstance(s, torch.Tensor)
            or s.numel() != shape[0] * shape[1] * shape[2]
            or (s.ndim == 3 and tuple(s.shape) != shape)
            or (s.ndim == 2 and s.shape[1] != shape[2])
        ):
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
    # the router's operands: fp32 gate [128, 6144], its line layout and the bias [128], with x on one gfx950 GPU
    gate, lines, bias = small["gate"], small["lines"], small["bias"]
    if not (
        tuple(gate.shape) == (E, H)
        and tuple(lines.shape) == _LINES_SHAPE
        and tuple(bias.shape) == (E,)
        and all(
            t.dtype == torch.float32 and t.is_contiguous() for t in (gate, lines, bias)
        )
        and on_supported_device(x, gate, lines, bias)
    ):
        return _router_reject(x, num_valid_rows)
    # the tiles bind the shared expert's buffers from the shape, not from the tensors
    for name, t, nbytes in (
        ("shared w13", small["sw1"], 2 * I * H),
        ("shared s13", small["ss13"], I * (H // 16)),
        ("shared w2", small["sw2"], H * I),
        ("shared s2", small["ss2"], H * (I // 32)),
    ):
        if t.device != dev:
            return f"{name} is on {t.device}, expected {dev}"
        if not t.is_contiguous():
            return f"{name} must be contiguous"
        if t.element_size() != 1:
            return f"{name} must be a one-byte dtype, got {t.dtype}"
        if t.numel() != nbytes:
            return f"{name} has {t.numel()} bytes, expected {nbytes}"
    return None


def valid_rows_arg(x, num_valid_rows):
    """``num_valid_rows`` as the int32 [1] view a ``masked`` kernel reads (an int64 by its low word: row counts
    are < 2**31), None when it is not a one-element int32 / int64 tensor on x's device.
    """
    if not (
        isinstance(num_valid_rows, torch.Tensor)
        and num_valid_rows.numel() == 1
        and num_valid_rows.dtype in (torch.int32, torch.int64)
        and num_valid_rows.device == x.device
    ):
        return None
    # a stride-1 alias of the caller's element (a 0-dim or strided singleton stays the storage a graph replay reads)
    return num_valid_rows.as_strided((1,), (1,)).view(torch.int32)[:1]


# ---------------------------------------------------------------- router launches


def route_quant_small(
    x,
    router_weight,
    router_weight_lines,
    correction_bias,
    routed_scaling_factor,
    cfg,
    num_valid_rows=None,
):
    """Router GEMM -> top-4 + MXFP4 / MXFP8 input quant in two launches ->
    ((q4, s4), (q8, s8), topk weights, topk ids). The operands are ``forward_small``'s (not checked again here);
    None for a ``num_valid_rows`` that is not a one-element int32 / int64 tensor on x's device.

    Args:
        x: bf16 [m, 6144], contiguous, on a gfx950 device.
        router_weight: fp32 [128, 6144]; router_weight_lines: ``router_line_layout(router_weight)`` (read by a
            ``direct`` cfg). The two must hold the same gate: the kernels cannot check that.
        correction_bias: fp32 [128]. All three on x's device.
        cfg: a ``RouterCfg`` that fits the rows (the tuned one of a row count is ``small_cfg(rows)[1]``).
        num_valid_rows: a one-element int32 / int64 tensor on x's device (e.g. a CUDA-graph bucket's real row
            count; an int64 is read by its low word). The launches read it on the device: the rows from it on (pad
            rows, whatever they hold) give exactly the outputs of all-zero rows. Their x is not read by the quant
            and their router partials are not read by the top-k. None (the default) runs the unmasked kernels.
    """
    m, dev, split = x.shape[0], x.device, cfg.split_k
    masked, valid_ptr = num_valid_rows is not None, 0
    if masked:
        valid = valid_rows_arg(x, num_valid_rows)
        if valid is None:
            return None
        valid_ptr = valid.data_ptr()
    partials = torch.empty((m, split, E), dtype=torch.float32, device=dev)
    ids = torch.empty((m, TOPK), dtype=torch.int32, device=dev)
    weights = torch.empty((m, TOPK), dtype=torch.float32, device=dev)
    q4 = torch.empty((m, H // 2), dtype=torch.uint8, device=dev)
    s4 = torch.empty((m, H // 32), dtype=torch.uint8, device=dev)
    q8 = torch.empty((m, H), dtype=torch.uint8, device=dev)
    s8 = torch.empty((m, H // 32), dtype=torch.uint8, device=dev)
    quant = (q4.data_ptr(), s4.data_ptr(), q8.data_ptr(), s8.data_ptr())
    # ``cfg.quant``: the router launch also quantizes x and the top-k launch only picks; else the top-k launch
    # quantizes. The launch that quantizes reads the pad-row bound for x, the top-k launch for the partials.
    in_router = cfg.quant != 0
    if cfg.kind == "direct":
        _launch(
            compile_router_direct(split, cfg.block_k),
            dev,
            x.data_ptr(),
            router_weight_lines.data_ptr(),
            partials.data_ptr(),
            m,
            x.stride(0),
        )
    else:
        _launch(
            compile_router_nblocks(
                split, cfg.block_k, cfg.waves, cfg.nbw, cfg.quant, masked and in_router
            ),
            dev,
            x.data_ptr(),
            router_weight.data_ptr(),
            partials.data_ptr(),
            m,
            x.stride(0),
            *(quant if in_router else (0, 0, 0, 0)),
            valid_ptr if in_router else 0,
        )
    topk_args = (
        partials.data_ptr(),
        correction_bias.data_ptr(),
        weights.data_ptr(),
        ids.data_ptr(),
        partials.numel() * 4,
        m,
        TOPK,
        struct.unpack("<i", struct.pack("<f", routed_scaling_factor))[0],
    )
    if in_router:
        _launch(compile_topk(split, masked), dev, *topk_args, 0, 0, 0, 0, 0, valid_ptr)
    else:
        _launch(
            compile_topk(split, masked, True),
            dev,
            *topk_args,
            x.data_ptr(),
            *quant,
            valid_ptr,
        )
    return (q4, s4), (q8, s8), weights, ids


# ---------------------------------------------------------------- expert launches


@dataclass(frozen=True)
class ExpertPlan:
    """Compiled launchers + grid sizes of the GEMM pair for ``n`` rows: ``rows`` the bound of GEMM1's 16-row
    expert-block table, ``nsh1`` / ``nsh2`` the shared expert's workgroups leading each launch, ``fused`` whether
    GEMM2's launch also sums the slot and shared rows (``FUSED_SUM_ROWS``).
    """

    n: int
    rows: int
    nsh1: int
    nsh2: int
    k1: object
    k2: object
    fused: bool


@functools.cache
def get_plan(n: int, cfg: ExpertCfg) -> ExpertPlan:
    """The plan of ``n`` rows with the tiling ``cfg`` (every legal tiling gives the same bits). The routed ``w13``
    operand is read in the preshuffled ``[E, 2, I/16, block]`` layout (gate blocks, then up blocks, as
    ``shuffle_weight`` leaves it); the scales ``s13`` are in the gate / up interleaved layout.
    """
    bm = 16  # rows per routed tile
    # rows per folded shared down tile: at most the routed tile's rows
    g2_bm = min(cfg.sh_bm, bm)
    fused = n <= FUSED_SUM_ROWS
    return ExpertPlan(
        n=n,
        rows=max_sorted_rows(n, E, TOPK, bm),
        nsh1=(n + cfg.sh_bm - 1) // cfg.sh_bm * (24 // (4 // cfg.sh_kw)),
        nsh2=(n + g2_bm - 1) // g2_bm * (H // cfg.sh_tn),
        k1=compile_gemm1_shared_first(
            pf=cfg.g1_pf,
            sh_bm=cfg.sh_bm,
            sh_kw=cfg.sh_kw,
            sh_pf=cfg.sh_pf,
            pairs=id_pairs_for(n),
            prio=cfg.g1_prio,
            fill=fused,
        ),
        k2=compile_gemm2_shared_first(
            tn=cfg.g2_tn, bm=bm, pf=cfg.g2_pf, sh_tn=cfg.sh_tn, sh_bm=g2_bm, fused=fused
        ),
        fused=fused,
    )


def expert_gemms(plan, xq, xs, q8, s8, w, shared, topk_ids, topk_w):
    """Routed + shared expert GEMM1 and GEMM2 for ``plan.n`` rows. The operands are ``forward_small``'s (not checked
    again here: the tiles bind their buffers from ``plan.n``, so each must be contiguous, on one gfx950 device and of
    the stated size).

    Args:
        xq, xs: MXFP4 activation codes (n, H/2) and e8m0 scales (n, H/32).
        q8, s8: MXFP8 codes (n, H) and scales (n, H/32) of the shared expert's input.
        w: the routed experts' ``(w13, s13, w2, s2)`` (preshuffled MXFP4 + e8m0 scales).
        shared: the shared expert's ``(w13, s13, w2, s2)`` (MXFP8 + e8m0).
        topk_ids, topk_w: (n, 4) int32 ids / float32 weights.

    Returns:
        (n, H) BF16: the weighted routed slot rows plus the shared expert (a slot of an id outside [0, E), a
        dropped route, adds zero).
    """
    n, rows, dev = plan.n, plan.rows, xq.device
    u8 = lambda t: t.view(torch.uint8).view(-1)
    xq, xs, q8, s8 = u8(xq), u8(xs), u8(q8), u8(s8)
    w13, s13, w2, s2 = (u8(t) for t in w)
    sw13, ss13, sw2, ss2 = (u8(t) for t in shared)
    # GEMM1 reads topk_ids and publishes the block -> expert map (+ block count) and the rows
    eids = torch.empty(rows // 16 + 1, device=dev, dtype=torch.int32)
    nv = torch.empty(rows, device=dev, dtype=torch.int32)
    q = torch.empty((rows, 384), device=dev, dtype=torch.uint8)
    s = torch.empty((rows, 24), device=dev, dtype=torch.uint8)
    # a slot row is written only for an id in [0, E): the reduce masks dropped routes by their ids. Fused, GEMM1's
    # trailing workgroups fill the slot / shared rows with the sentinel GEMM2's in-launch reduce waits on
    out = torch.empty((n, 4, H), device=dev, dtype=torch.bfloat16)
    hq = torch.empty((n, 768), device=dev, dtype=torch.uint8)
    hs = torch.empty((n, 24), device=dev, dtype=torch.uint8)
    sh_out = torch.empty((n, H), device=dev, dtype=torch.bfloat16)
    fin = torch.empty((n, H), device=dev, dtype=torch.bfloat16)
    ids = topk_ids.view(-1)
    _launch(
        plan.k1,
        dev,
        xq,
        xs,
        w13,
        s13,
        q.view(-1),
        s.view(-1),
        ids,
        eids,
        nv,
        q8,
        s8,
        sw13,
        ss13,
        hq.view(-1),
        hs.view(-1),
        out.view(-1),
        sh_out.view(-1),
        n,
        rows,
        plan.nsh1,
    )
    _launch(
        plan.k2,
        dev,
        q.view(-1),
        s.view(-1),
        w2,
        s2,
        out.view(-1),
        nv,
        topk_w.view(-1),
        eids,
        hq.view(-1),
        hs.view(-1),
        sw2,
        ss2,
        sh_out.view(-1),
        ids,
        fin.view(-1),
        n,
        rows,
        plan.nsh2,
    )
    if plan.fused:
        return fin
    return moe_slots_shared_reduce(out, sh_out, fin, topk_ids=topk_ids, num_experts=E)


# ---------------------------------------------------------------- forward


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
        ValueError: rows outside 8-128 (or without a tuned row on x's device) or an operand outside the contract
            (dtype, shape, layout tag, device).
    """
    rows = x.shape[0] if isinstance(x, torch.Tensor) and x.dim() == 2 else 0
    if not (SMALL_ROWS[0] <= rows <= SMALL_ROWS[1]):
        raise ValueError(
            f"MegaMoeTP.forward_small: {rows} rows (covers {SMALL_ROWS[0]}-{SMALL_ROWS[1]} rows of [rows, {H}])"
        )
    why = _check(x, w1, w1_scale, w2, w2_scale, small, num_valid_rows)
    if why is not None:
        raise ValueError(f"MegaMoeTP.forward_small: {why}")
    cfg = small_cfg(rows, x.device)
    if cfg is None:
        raise ValueError(
            f"MegaMoeTP.forward_small: no tuned launch config for {rows} rows on {x.device}"
        )
    routed = route_quant_small(
        x,
        small["gate"],
        small["lines"],
        small["bias"],
        routed_scaling_factor,
        cfg[1],
        num_valid_rows,
    )
    if routed is None:
        raise ValueError(
            f"MegaMoeTP.forward_small: {_router_reject(x, num_valid_rows)}"
        )
    (xq, xs), (q8, s8), topk_weight, topk_ids = routed
    return expert_gemms(
        get_plan(rows, cfg[0]),
        xq,
        xs,
        q8,
        s8,
        (w1, _routed_s13(w1_scale, small), w2, w2_scale),
        (small["sw1"], small["ss13"], small["sw2"], small["ss2"]),
        topk_ids,
        topk_weight,
    )


__all__ = [
    "SMALL_ROWS",
    "ExpertCfg",
    "RouterCfg",
    "expert_gemms",
    "forward_small",
    "get_plan",
    "route_quant_small",
    "router_line_layout",
    "small_cfg",
    "small_ok",
    "small_weights",
]
