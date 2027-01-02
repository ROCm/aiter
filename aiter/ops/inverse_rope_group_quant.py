# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4 attention-output inverse RoPE fused with FP8 group quant.

Its own JIT module: this sits on the attention *output* path and shares no
kernel with the QK-norm/RoPE input-path ops, so folding it into their 6k-line
translation unit would only make every edit there rebuild it.
"""

import os
from functools import cache as _cache

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime
from ..plugin import route as _route
from ..utility.dtypes import get_dtype_fp8

# Mirrors aiter::ScaleLayout in csrc/include/inverse_rope_group_quant.h.
SCALE_LAYOUTS = {"row": 0, "mfma_tile": 1, "n32k4": 2}
_inverse_override = os.getenv("AITER_FLYDSL_INVERSE_ROPE_MXFP8")
_FLYDSL_INVERSE = (
    None
    if _inverse_override is None or not _inverse_override.strip()
    else _inverse_override.strip().lower() in ("1", "true", "yes", "on")
)


@_cache
def _flydsl_inverse_arch():
    return get_gfx_runtime() in ("gfx1250", "gfx1250-strict")


# The two padded layouts have disjoint consumers -- mfma_tile feeds CDNA's
# V_MFMA_SCALE_F32_16x16x128_F8, n32k4 feeds RDNA's WMMA scaleB -- so the module
# only builds each for the family that can launch it (AITER_INVERSE_ROPE_MFMA_TILE
# / _N32K4 in csrc/kernels/inverse_rope_group_quant.cu). The kernel's host pass
# refuses the wrong-family layout too, but AITER_CHECK aborts the process; catch
# it here first so a bad `scale_layout` argument raises like every other one.
_LAYOUT_REQUIRES_CDNA = {"mfma_tile": True, "n32k4": False}


def _check_layout_arch(scale_layout: str) -> None:
    wants_cdna = _LAYOUT_REQUIRES_CDNA.get(scale_layout)
    if wants_cdna is None:
        return
    from ..jit.utils.chip_info import get_gfx_runtime

    gfx = get_gfx_runtime()
    # Mirrors is_cdna_arch() in the kernel: everything gfx9 is CDNA here.
    if gfx.startswith("gfx9") is wants_cdna:
        return
    other = "n32k4" if wants_cdna else "mfma_tile"
    consumer = (
        "CDNA's V_MFMA_SCALE_F32_16x16x128_F8" if wants_cdna else "RDNA's WMMA scaleB"
    )
    raise ValueError(
        f"scale_layout={scale_layout!r} feeds {consumer} and has no consumer on "
        f"{gfx}, so it is not built there -- use {other!r} instead"
    )


@compile_ops(
    "module_inverse_rope_group_quant",
    fc_name="inverse_rope_group_quant",
    develop=True,
)
def _inverse_rope_group_quant_kernel(
    o: Tensor,
    x_fp8: Tensor,
    x_scale: Tensor,
    positions: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    num_groups: int,
    quant_group_size: int = 128,
    scale_layout: int = 0,
) -> None: ...


def scale_shape(
    s: int,
    num_groups: int,
    scale_groups: int,
    scale_layout: str = "row",
    quant_group_size: int = 128,
) -> tuple[int, ...]:
    """Shape of the ``x_scale`` buffer a given layout wants.

    Exposed so a caller pre-allocating its own scale (a HIP graph capture, or a
    persistent workspace) does not have to restate the padding rules.
    """
    if scale_layout == "mfma_tile":
        k_align = 2 if quant_group_size == 128 else 8
        return (
            num_groups,
            ((s + 31) // 32) * 32,
            ((scale_groups + k_align - 1) // k_align) * k_align,
        )
    if scale_layout == "n32k4":
        return ((s + 31) // 32, num_groups, scale_groups * 32)
    return (s, num_groups, scale_groups)


def _inverse_rope_group_quant_native(
    o: Tensor,
    positions: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    num_groups: int,
    quant_group_size: int = 128,
    scale_layout: str = "row",
    x_fp8: Tensor | None = None,
    x_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Inverse-RoPE V4 attention output and emit FP8 group-quant rows.

    Args:
        o: ``[S, H, head_dim]`` bf16/fp16 attention output before inverse RoPE.
        positions: ``[S]`` absolute positions.
        cos_cache/sin_cache: ``[max_pos, rd//2]``, the dtype of ``o``, or fp32
            with ``scale_layout="row"`` (a model keeping its table in fp32, as
            DeepSeek-V4.1 does; the rotation is fp32 either way).
        num_groups: output-LoRA local groups ``G``.
        quant_group_size: quant block along ``D``; V4 wo_a path uses 128.
        scale_layout: e8m0 scale storage:

            * ``"row"``: ``[S, G, Ks]``.
            * ``"mfma_tile"``: ``[G, S_pad, Ks_pad]``, for gfx950's
              ``V_MFMA_SCALE_F32_16x16x128_F8``.
            * ``"n32k4"``: ``[ceil(S,32)/32, G, Ks*32]``, for gfx1250's WMMA
              scaleB. Requires ``quant_group_size == 32``.

            The two padded layouts are built only for the family that consumes
            them, so ``"mfma_tile"`` is CDNA-only and ``"n32k4"`` is RDNA-only;
            asking for the other raises ``ValueError``. ``"row"`` runs anywhere.

        The two padded layouts round ``S`` up to 32 (``mfma_tile`` also rounds
        ``Ks`` up to its chunk width, 2 at ``quant_group_size == 128`` and 8
        otherwise), and **the bytes that padding adds are left undefined** --
        no consumer can act on them, so nothing pays to initialise them. Compare
        scale buffers over the logical ``[S, G, Ks]`` extent, not byte-for-byte.

    Returns:
        ``(x_fp8, x_scale)``.
    """
    assert (
        scale_layout in SCALE_LAYOUTS
    ), f"scale_layout must be one of {sorted(SCALE_LAYOUTS)}, got {scale_layout!r}"
    _check_layout_arch(scale_layout)
    assert o.dim() == 3, f"o must be [S,H,Dh], got {tuple(o.shape)}"
    S, H, head_dim = o.shape
    assert (
        H * head_dim
    ) % num_groups == 0, (
        f"H*head_dim={H * head_dim} must be divisible by num_groups={num_groups}"
    )
    D = (H * head_dim) // num_groups
    assert (
        D % quant_group_size == 0
    ), f"per-group D={D} must be divisible by quant_group_size={quant_group_size}"

    for name, cache in (("cos_cache", cos_cache), ("sin_cache", sin_cache)):
        assert cache.dim() == 2, (
            f"{name} must be 2D [max_pos, rd//2], got {tuple(cache.shape)}; "
            "reshape a cache carrying singleton batch/head dims at the call site"
        )
    # Raised here rather than left to the kernel's AITER_CHECK, which aborts.
    if sin_cache.dtype != cos_cache.dtype or not (
        cos_cache.dtype == o.dtype
        or (cos_cache.dtype == torch.float32 and scale_layout == "row")
    ):
        raise ValueError(
            f"cos/sin must share the dtype of o ({o.dtype}), or be fp32 with "
            f"scale_layout='row'; got {cos_cache.dtype}/{sin_cache.dtype} "
            f"with {scale_layout!r}"
        )

    from .. import dtypes

    if x_fp8 is None:
        x_fp8 = torch.empty((S, num_groups, D), dtype=get_dtype_fp8(), device=o.device)
    scale_groups = D // quant_group_size
    if scale_layout == "n32k4":
        # A lane's WMMA scaleB operand is 4 e8m0 of one K=128 step, so the
        # groups come in fours and each must span 128/4 = 32 elements. Other
        # group sizes still produce a buffer that matches the layout formula --
        # nothing downstream would flag it -- but the GEMM would read four
        # different K steps' scales as one step's.
        assert quant_group_size == 32, (
            "n32k4 scale is only defined for quant_group_size == 32 (the "
            "consumer's WMMA-K=128 step is 4 groups of 32), got "
            f"{quant_group_size}"
        )
        assert (
            scale_groups % 4 == 0
        ), f"n32k4 scale needs Ks % 4 == 0, got Ks={scale_groups}"
    if x_scale is None:
        shape = scale_shape(S, num_groups, scale_groups, scale_layout, quant_group_size)
        # Never prefilled, for any layout: the slots the padded layouts add are
        # ones no consumer can act on, and a prefill is a whole extra dispatch
        # (~1.8us over torch.empty, near flat in buffer size).
        #
        # The S padding is unreachable because an e8m0 scale is per row: rows
        # past S can only scale output rows past M, which the consumer has to
        # drop anyway. Measured on n32k4 against the ROCm/aiter#4626 GEMM --
        # random bytes there, e8m0 NaN included, leave the output bit-identical
        # over 36 shapes (md 20). mfma_tile's Ks padding is unreachable for a
        # different reason: x_fp8 is [S, G, Ks*quant_group_size] exactly, so a
        # scale past Ks has no payload to multiply and a consumer reaching for
        # it is already off the end of x_fp8.
        #
        # Callers must therefore treat the padding as undefined; anything
        # comparing whole scale buffers byte-for-byte has to mask it off (md
        # 20.4.1 has the one place that did).
        x_scale = torch.empty(shape, dtype=dtypes.fp8_e8m0, device=o.device)

    if (
        _FLYDSL_INVERSE is not False
        and _flydsl_inverse_arch()
        and (_FLYDSL_INVERSE is True or (S, o.size(1)) in ((65, 64), (300, 64)))
        and scale_layout == "row"
        and quant_group_size == 32
        and o.is_cuda
        and o.size(2) == 512
        and o.size(1) in (8, 16, 32, 64)
        and 0 < S <= 512
        and o.dtype == cos_cache.dtype == torch.bfloat16
        and positions.dtype == torch.int64
        and positions.shape == (S,)
        and cos_cache.size(0) > 0
        and cos_cache.size(1) == 32
        and sin_cache.shape == cos_cache.shape
        and x_fp8.dtype == torch.float8_e4m3fn
        and x_scale.dtype in (torch.uint8, dtypes.fp8_e8m0)
        and x_fp8.shape == (S, num_groups, D)
        and x_scale.shape == (S, num_groups, scale_groups)
        and all(
            tensor.device == o.device and tensor.is_contiguous()
            for tensor in (o, positions, cos_cache, sin_cache, x_fp8, x_scale)
        )
    ):
        import flydsl.expr as fx

        from .flydsl.kernels.inverse_rope_mxfp8 import build_inverse_rope
        from .flydsl.kernels.tensor_shim import (
            _run_compiled,
            current_stream_arg,
            ptr_arg,
        )

        def launch():
            _run_compiled(
                build_inverse_rope(
                    o.device.index,
                    o.size(2),
                    cos_cache.size(1),
                    cos_cache.size(0),
                    heads_static=o.size(1),
                    rows_static=S,
                ),
                o,
                positions,
                cos_cache,
                sin_cache,
                ptr_arg(x_fp8, fx.Float8E4M3FN),
                ptr_arg(x_scale, fx.Uint8),
                S,
                o.size(1),
                current_stream_arg(o.device),
            )

        if torch.cuda.current_device() == o.device.index:
            launch()
        else:
            with torch.cuda.device(o.device):
                launch()
        return x_fp8, x_scale

    _inverse_rope_group_quant_kernel(
        o,
        x_fp8,
        # The kernel reads a uint8 scale as the same E8M0 one; an E8M0 tensor
        # here would fail torch.compile, as in fused_qk_rmsnorm_group_quant.
        x_scale.view(dtypes.u8) if x_scale.dtype == dtypes.fp8_e8m0 else x_scale,
        positions,
        cos_cache,
        sin_cache,
        num_groups,
        quant_group_size,
        SCALE_LAYOUTS[scale_layout],
    )
    return x_fp8, x_scale


def _inverse_rope_group_quant_contract_fake(
    o: Tensor,
    positions: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    num_groups: int,
    quant_group_size: int = 128,
    scale_layout: str = "row",
) -> tuple[Tensor, Tensor]:
    """The two tensors the v2 contract returns, shaped but not filled.

    Allocating rather than handing back arguments is the whole reason v2
    carries no output buffers: see :func:`inverse_rope_group_quant`.
    """
    from .. import dtypes

    s, h, head_dim = o.shape
    d = (h * head_dim) // num_groups
    scale_groups = d // quant_group_size
    return (
        torch.empty((s, num_groups, d), dtype=get_dtype_fp8(), device=o.device),
        torch.empty(
            scale_shape(s, num_groups, scale_groups, scale_layout, quant_group_size),
            dtype=dtypes.fp8_e8m0,
            device=o.device,
        ),
    )


# v2 drops the ``x_fp8=`` and ``x_scale=`` buffers v1 carried. The older version
# stays acceptable: the only change is removing OPTIONAL output buffers, so a v1
# provider handed a v2 call sees both as None and allocates -- which is v2's
# semantics exactly. (`rmsnorm` v1 was left out of its own supersedes for the
# opposite reason: a v1 kernel handed a v2 call writes the caller's INPUT.)
@_route(
    op="inverse_rope_group_quant",
    version=2,
    supersedes={1: "a later aiter release"},
    fake=_inverse_rope_group_quant_contract_fake,
    mutates_args=[],
)
def _inverse_rope_group_quant_routed(
    o: Tensor,
    positions: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    num_groups: int,
    quant_group_size: int = 128,
    scale_layout: str = "row",
) -> tuple[Tensor, Tensor]:
    """Inverse-RoPE V4 attention output and FP8 group-quant rows -- the routed
    contract.

    Arguments and meanings are those of :func:`inverse_rope_group_quant`, minus
    its output buffers.

    Returns a newly allocated ``(x_fp8, x_scale)``. It writes through none of
    its arguments: a provider serving this contract must allocate both results
    too, and a caller that wants them in buffers it owns passes ``x_fp8=`` or
    ``x_scale=``, which does not route.
    """
    return _inverse_rope_group_quant_native(
        o,
        positions,
        cos_cache,
        sin_cache,
        num_groups,
        quant_group_size,
        scale_layout,
        None,
        None,
    )


def inverse_rope_group_quant(
    o: Tensor,
    positions: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    num_groups: int,
    quant_group_size: int = 128,
    scale_layout: str = "row",
    x_fp8: Tensor | None = None,
    x_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Inverse-RoPE V4 attention output and emit FP8 group-quant rows.

    Arguments and output are those of the routed contract; see
    :func:`_inverse_rope_group_quant_routed`, and
    :func:`_inverse_rope_group_quant_native` for the shape rules and the
    undefined-padding note.

    ``x_fp8`` and ``x_scale`` are pre-allocated output buffers, and passing
    either one bypasses routing. The reason is a schema one rather than a policy
    one: with a buffer this op RETURNS the tensor it was given, while the schema
    a custom op is registered under declares that its results do not alias its
    inputs. `opcheck` reports the contradiction, and under compile both ways of
    resolving it are wrong -- a fake that allocates leaves the caller's buffer
    UNWRITTEN while still returning the right value, with nothing to say so.

    Leaving the buffers out of the contract removes the contradiction instead of
    picking a side of it. A provider therefore serves the allocating form only;
    the buffered form runs AITER's own kernel, which is what naming a buffer
    asked for.
    """
    if x_fp8 is None and x_scale is None:
        return _inverse_rope_group_quant_routed(
            o,
            positions,
            cos_cache,
            sin_cache,
            num_groups,
            quant_group_size,
            scale_layout,
        )
    return _inverse_rope_group_quant_native(
        o,
        positions,
        cos_cache,
        sin_cache,
        num_groups,
        quant_group_size,
        scale_layout,
        x_fp8,
        x_scale,
    )
