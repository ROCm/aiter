# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Hyper-connection up projection with the gated branch mean, in one gfx950
Gluon launch: the ``[rows, hc * hidden]`` up GEMM result does not go to
memory. Use it for prefill batches of more than 160 rows. For smaller batches,
the existing paths are as fast or faster.
"""

import contextlib
import functools

import torch

from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.logger import AiterTritonLogger

try:  # A Triton without the Gluon CDNA4 API cannot run this op.
    from aiter.ops.triton._gluon_kernels.gfx950.fusions import hc_mix_up as _gluon
except (ImportError, AttributeError):
    _gluon = None

_LOGGER = AiterTritonLogger()

HC_MIX_UP_REQUIREMENT = (
    "gfx950, a Triton with the Gluon CDNA4 buffer API, operands on one GPU, 2 or "
    "4 branches, BF16 or FP16 operands of one dtype, a hidden size that is a multiple of BLOCK_H, "
    "a rank that is a multiple of BLOCK_K with at least STAGES K steps, a "
    "contiguous up_weight, unit inner strides, 16-byte aligned rows, fewer than "
    "2**31 rows and 32-bit offsets inside one row tile"
)

_DTYPES = (torch.bfloat16, torch.float16)
_BRANCHES = (2, 4)
# Elements in 16 bytes of a 2-byte dtype: one buffer load of a lane.
_VECTOR = 8
_INT32_MAX = 2**31 - 1


@functools.cache
def _config() -> dict:
    cfg_dir = resolve_config_dir("fusions", "HC_MIX_UP", backend="gluon")
    return load_config_json(f"{cfg_dir}/DEFAULT.json")["any"]


@functools.cache
def _num_xcds(hidden_tiles: int) -> int:
    """XCDs for the program layout, or 1 when the hidden tiles do not divide
    over the XCDs of the device."""
    xcds = get_num_xcds()
    return xcds if hidden_tiles % xcds == 0 else 1


def _row_aligned(t: torch.Tensor) -> bool:
    return t.stride(1) == 1 and t.stride(0) % _VECTOR == 0 and t.data_ptr() % 16 == 0


def _fits_int32(row_stride: int, row_width: int, block_m: int, element_size: int):
    """The buffer offsets of one row tile are 32-bit byte offsets."""
    return ((block_m - 1) * row_stride + row_width) * element_size <= _INT32_MAX


def hc_mix_up_supported(
    act: torch.Tensor,
    up_weight: torch.Tensor,
    normed: torch.Tensor,
    hc: int,
) -> tuple[bool, str]:
    """Return ``(ok, reason)``: whether ``hc_mix_up`` takes these operands
    (see ``HC_MIX_UP_REQUIREMENT``). On False, use the two-launch path."""
    if not act.is_cuda or not act.device == up_weight.device == normed.device:
        return False, "act, up_weight and normed must be on one GPU"
    if _gluon is None or not _gluon.GLUON_RUNTIME_OK:
        return False, "this Triton has no Gluon CDNA4 buffer API"
    if arch_info.get_arch() != "gfx950":
        return False, f"the Gluon kernel is for gfx950 only, got {arch_info.get_arch()}"
    if hc not in _BRANCHES:
        return False, f"hc must be one of {_BRANCHES}, got {hc}"
    if act.ndim != 2 or up_weight.ndim != 2 or normed.ndim != 2:
        return False, "act, up_weight and normed must be 2-D"
    if not act.dtype == up_weight.dtype == normed.dtype or act.dtype not in _DTYPES:
        return False, "act, up_weight and normed must all be bfloat16 or float16"
    rows, width = normed.shape
    rank = act.shape[1]
    if rows > _INT32_MAX:
        return False, f"rows must be less than 2**31, got {rows}"
    if width % hc != 0:
        return False, f"normed width {width} is not a multiple of hc={hc}"
    hidden = width // hc
    cfg = _config()
    if hidden % cfg["BLOCK_H"] != 0:
        return False, f"hidden {hidden} is not a multiple of {cfg['BLOCK_H']}"
    if rank % cfg["BLOCK_K"] != 0 or rank // cfg["BLOCK_K"] < cfg["STAGES"]:
        return False, (
            f"rank {rank} must be a multiple of {cfg['BLOCK_K']} and at least "
            f"{cfg['BLOCK_K'] * cfg['STAGES']}"
        )
    if act.shape[0] != rows or up_weight.shape != (width, rank):
        return False, (
            f"expected act [{rows}, {rank}] and up_weight [{width}, {rank}], got "
            f"{tuple(act.shape)} and {tuple(up_weight.shape)}"
        )
    if not up_weight.is_contiguous() or up_weight.data_ptr() % 16 != 0:
        return False, "up_weight must be contiguous with a 16-byte aligned start"
    if not (_row_aligned(act) and _row_aligned(normed)):
        return False, "act and normed need unit inner strides and 16-byte aligned rows"
    size = act.element_size()
    if up_weight.numel() * size > _INT32_MAX:
        return False, "up_weight is larger than 2 GiB"
    if not (
        _fits_int32(act.stride(0), rank, cfg["BLOCK_M"], size)
        and _fits_int32(normed.stride(0), width, cfg["BLOCK_M"], size)
    ):
        return False, "one row tile of act or normed is larger than 2 GiB"
    return True, ""


def hc_mix_up(
    act: torch.Tensor,
    up_weight: torch.Tensor,
    normed: torch.Tensor,
    hc: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hyper-connection up projection and gated branch mean, in one launch.

        up = round(act @ up_weight.T)                    # [rows, hc * hidden]
        out[r, h] = mean_b(sigmoid(up[r, b * hidden + h]) * normed[r, b * hidden + h])

    ``round`` rounds the GEMM result to the dtype of the operands before the
    sigmoid, as a stored up GEMM result is rounded. The kernel accumulates in
    FP32 and does not write ``up`` to memory.

    Args:
        act: ``[rows, rank]`` low-rank activation.
        up_weight: ``[hc * hidden, rank]`` up projection, contiguous. Rows
            ``b * hidden`` to ``(b + 1) * hidden - 1`` are branch ``b``.
        normed: ``[rows, hc * hidden]`` normalized streams, branch-major.
        hc: number of branches (streams), 2 or 4.
        out: optional ``[rows, hidden]`` output with the dtype of ``normed``,
            a unit inner stride and 16-byte aligned rows that do not overlap.
            It can be a view of a larger buffer. It must not overlap the
            inputs: the op does not check this, because the check costs more
            host time than a small launch.

    Returns:
        ``[rows, hidden]`` in the dtype of ``normed``: ``out`` if given.

    Limits: see ``HC_MIX_UP_REQUIREMENT``. Check a call with
    ``hc_mix_up_supported`` first. An unsupported call raises RuntimeError,
    and a bad ``out`` raises ValueError.
    """
    ok, reason = hc_mix_up_supported(act, up_weight, normed, hc)
    if not ok:
        raise RuntimeError(f"hc_mix_up: {reason}")
    rows, width = normed.shape
    hidden = width // hc
    rank = act.shape[1]
    cfg = _config()
    if out is None:
        out = torch.empty((rows, hidden), dtype=normed.dtype, device=normed.device)
    elif (
        tuple(out.shape) != (rows, hidden)
        or out.dtype != normed.dtype
        or out.device != normed.device
        or not _row_aligned(out)
        or (rows > 1 and out.stride(0) < hidden)
        or not _fits_int32(out.stride(0), hidden, cfg["BLOCK_M"], out.element_size())
    ):
        raise ValueError(
            f"out must be [{rows}, {hidden}] {normed.dtype} on {normed.device} with "
            "a unit inner stride and 16-byte aligned rows that do not overlap, got "
            f"{tuple(out.shape)} {out.dtype} strides {tuple(out.stride())}"
        )
    _LOGGER.info(
        "HC_MIX_UP: act=%s up_weight=%s normed=%s hc=%d",
        tuple(act.shape),
        tuple(up_weight.shape),
        tuple(normed.shape),
        hc,
    )
    if rows == 0:
        return out
    hidden_tiles = hidden // cfg["BLOCK_H"]
    row_tiles = -(-rows // cfg["BLOCK_M"])
    # Triton launches on the current GPU, so make the GPU of the operands current.
    device = (
        contextlib.nullcontext()
        if act.device.index == torch.cuda.current_device()
        else torch.cuda.device(act.device)
    )
    with device:
        _gluon._hc_mix_up_kernel[(row_tiles * hidden_tiles,)](
            act,
            up_weight,
            normed,
            out,
            rows,
            act.stride(0),
            normed.stride(0),
            out.stride(0),
            R=rank,
            H=hidden,
            HC=hc,
            BLOCK_M=cfg["BLOCK_M"],
            BLOCK_H=cfg["BLOCK_H"],
            BLOCK_K=cfg["BLOCK_K"],
            STAGES=cfg["STAGES"],
            WARPS_M=cfg["WARPS_M"],
            WARPS_N=cfg["WARPS_N"],
            NUM_XCDS=_num_xcds(hidden_tiles),
            num_warps=cfg["WARPS_M"] * cfg["WARPS_N"],
        )
    return out
