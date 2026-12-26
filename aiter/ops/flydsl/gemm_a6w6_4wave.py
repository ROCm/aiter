# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Runtime wrapper for the gfx950 4-wave MXFP6 (A6W6) GEMM.

The operands are the ASM A6W6 kernels' packed blobs from
``aiter.ops.gemm_op_a6w6.quant_mxfp6_gemm``; the output is the padded
``[ceil(M, 256), ceil(N, 256)]`` BF16 tensor that ``gemm_a6w6`` allocates.
"""

from __future__ import annotations

import functools
import re

import torch
from torch import Tensor

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_cdna4_num_xcds, get_gfx_runtime

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 128
MIN_K = BLOCK_K
PADK = 2
TILE_BYTES = BLOCK_M * BLOCK_K * 6 // 8
SCALE_TILE_BYTES = BLOCK_M * BLOCK_K // 32
DEFAULT_XCD_SWIZZLE = 4

_run_compiled = None
_fx = None


def _lazy_import() -> None:
    """The launch helpers. Only the factory imports the kernel module, so a launch
    that the AOT cache serves does not."""
    global _run_compiled, _fx
    if _run_compiled is not None:
        return
    import flydsl.expr as fx_mod

    from .kernels.tensor_shim import _run_compiled as run_compiled

    _run_compiled = run_compiled
    _fx = fx_mod


KERNEL_PREFIX = "flydsl_a6w6_4w_"
_KERNEL_NAME_RE = re.compile(
    rf"^{KERNEL_PREFIX}{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_m8(?P<mblk_n>[24])b(?P<bar>\d+)"
    r"_1x(?P<xcd_swizzle>\d+)(?:_sk(?P<split_k>\d+))?$"
)


@functools.cache
def make_kernel_name(
    *,
    xcd_swizzle: int = DEFAULT_XCD_SWIZZLE,
    mblk_n: int = 2,
    bar: int | None = 8,
    split_k: int = 1,
) -> str:
    """The tuned-table name of one variant. A name leaves K open, as tuned rows key
    on it and the launch passes it, so the untuned default name is a constant
    under torch.compile with dynamic shapes."""
    from .kernels.gemm_a6w6_4wave import Schedule

    tag = Schedule(int(mblk_n), bar).tag
    name = f"{KERNEL_PREFIX}{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_{tag}_1x{int(xcd_swizzle)}"
    return f"{name}_sk{int(split_k)}" if split_k > 1 else name


def parse_kernel_name(name: str) -> dict[str, int] | None:
    """The variant a canonical kernel name selects, or ``None``."""
    match = _KERNEL_NAME_RE.fullmatch(name)
    if match is None:
        return None
    return {key: int(value) for key, value in match.groupdict("1").items()}


def compile_a6w6_gemm(
    *,
    K: int,
    xcd_swizzle: int = DEFAULT_XCD_SWIZZLE,
    mblk_n: int = 2,
    bar: int | None = 8,
    split_k: int = 1,
):
    """Compile and memoize the current device's launcher for the padded contraction
    dimension ``K``."""
    return _compile_a6w6_gemm(*_launcher_key(K, xcd_swizzle, mblk_n, bar, split_k))


def split_k_supported(K: int, split_k: int) -> bool:
    """Whether ``split_k`` workgroups can share the padded ``K`` evenly."""
    return split_k >= 1 and K % (BLOCK_K * split_k) == 0


def _launcher_key(K, xcd_swizzle, mblk_n, bar, split_k):
    """``_compile_a6w6_gemm``'s arguments for the current device."""
    if K < MIN_K or K % BLOCK_K:
        raise ValueError(
            f"[FlyDSL A6W6 4wave] padded K must be a multiple of {BLOCK_K} of at "
            f"least {MIN_K}, got {K}"
        )
    if not split_k_supported(K, split_k):
        raise ValueError(
            f"[FlyDSL A6W6 4wave] split_k={split_k} does not divide the "
            f"{K // BLOCK_K} K tiles of padded K={K}"
        )
    num_xcds = get_cdna4_num_xcds() if xcd_swizzle > 0 else 8
    device = torch.device("cuda", torch.cuda.current_device())
    key = device, int(K), int(xcd_swizzle), int(num_xcds), int(mblk_n), bar
    return (*key, int(split_k)) if split_k > 1 else key


@aot_factory("gemm_a6w6_4wave")
@functools.lru_cache(maxsize=256)
def _compile_a6w6_gemm(
    device: torch.device, K, xcd_swizzle, num_xcds, mblk_n, bar, split_k=1
):
    """The launcher for ``device``, the current one. The device keeps one launcher
    per device on the JIT path; an AOT entry serves every device with ``num_xcds``
    XCDs."""
    from .kernels.gemm_a6w6_4wave import compile_a6w6_gemm_4w

    return compile_a6w6_gemm_4w(
        K=K,
        xcd_swizzle=xcd_swizzle,
        num_xcds=num_xcds,
        mblk_n=mblk_n,
        bar=bar,
        split_k=split_k,
    )


def run_gemm_a6w6_4wave(
    A: Tensor,
    B: Tensor,
    A_scale: Tensor,
    B_scale: Tensor,
    out: Tensor,
    K: int,
    xcd_swizzle: int = DEFAULT_XCD_SWIZZLE,
    mblk_n: int = 2,
    bar: int | None = 8,
    split_k: int = 1,
) -> Tensor:
    """``out = A * B^T`` for packed operands; ``K`` is the padded K. ``split_k``
    workgroups share an output block through an FP32 workspace of ``split_k`` times
    ``out``'s elements, which a second launch sums into ``out``."""
    if get_gfx_runtime() != "gfx950":
        raise NotImplementedError(
            "[FlyDSL A6W6 4wave] kernel is supported only on gfx950"
        )
    if (
        not out.is_cuda
        or out.dtype != torch.bfloat16
        or out.ndim != 2
        or not out.is_contiguous()
    ):
        raise ValueError(
            "[FlyDSL A6W6 4wave] out must be a contiguous 2-D BF16 GPU tensor"
        )
    device = out.get_device()
    pad_m, pad_n = out.shape
    if pad_m % BLOCK_M or pad_n % BLOCK_N:
        raise ValueError(
            f"[FlyDSL A6W6 4wave] out must be padded to {BLOCK_M}x{BLOCK_N}, got "
            f"{tuple(out.shape)}"
        )
    steps = K // BLOCK_K + PADK
    for name, tensor, rows, tile in (
        ("A", A, pad_m, TILE_BYTES),
        ("B", B, pad_n, TILE_BYTES),
        ("A_scale", A_scale, pad_m, SCALE_TILE_BYTES),
        ("B_scale", B_scale, pad_n, SCALE_TILE_BYTES),
    ):
        expected = rows // BLOCK_M * steps * tile
        if tensor.dtype != torch.uint8 or tensor.numel() != expected:
            raise ValueError(
                f"[FlyDSL A6W6 4wave] {name} must be {expected} packed uint8 bytes, got "
                f"{tensor.numel()} {tensor.dtype}"
            )
        if tensor.get_device() != device or not tensor.is_contiguous():
            raise ValueError(
                f"[FlyDSL A6W6 4wave] {name} must be a contiguous tensor on {out.device}"
            )
    # Byte offsets are signed 32-bit: a buffer may hold up to 2**31 bytes.
    if max(A.numel(), B.numel(), out.numel() * 2) > 2**31:
        raise ValueError("[FlyDSL A6W6 4wave] operands exceed 32-bit byte offsets")
    if device != torch.cuda.current_device():
        with torch.cuda.device(device):
            return run_gemm_a6w6_4wave(
                A, B, A_scale, B_scale, out, K, xcd_swizzle, mblk_n, bar, split_k
            )
    _lazy_import()
    launcher = _compile_a6w6_gemm.lazy(
        *_launcher_key(K, xcd_swizzle, mblk_n, bar, split_k)
    )
    stream = _fx.Stream(torch.cuda.current_stream(device))
    gemm_out = out
    if split_k > 1:
        gemm_out = torch.empty(
            split_k * out.numel(), dtype=torch.float32, device=out.device
        )
    _run_compiled(
        launcher,
        A.view(-1),
        B.view(-1),
        gemm_out.view(-1),
        A_scale.view(-1),
        B_scale.view(-1),
        pad_m,
        pad_n,
        stream,
    )
    if split_k > 1:
        from .kernels.tensor_shim import ptr_arg
        from .mxscale_preshuffle_kernels import _bound_reduce_exe

        _run_compiled(
            _bound_reduce_exe.lazy(split_k, BLOCK_M, BLOCK_N, "bf16"),
            ptr_arg(gemm_out),
            ptr_arg(out),
            pad_m,
            pad_n,
            pad_n,
            stream,
            specialization_key=out.device,
        )
    return out


def run_named_gemm_a6w6_4wave(
    A: Tensor,
    B: Tensor,
    A_scale: Tensor,
    B_scale: Tensor,
    out: Tensor,
    K: int,
    kernel_name: str,
) -> Tensor:
    """Run the variant ``kernel_name`` names; ``K`` is the padded K."""
    config = parse_kernel_name(kernel_name)
    if config is None:
        raise ValueError(
            f"[FlyDSL A6W6 4wave] unrecognized kernelName: {kernel_name!r}"
        )
    return run_gemm_a6w6_4wave(A, B, A_scale, B_scale, out, K, **config)


__all__ = [
    "KERNEL_PREFIX",
    "compile_a6w6_gemm",
    "make_kernel_name",
    "parse_kernel_name",
    "run_gemm_a6w6_4wave",
    "run_named_gemm_a6w6_4wave",
    "split_k_supported",
]
