# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Small-M A16W16 GEMM policies of the FlyDSL hgemm dispatch: ``smw`` and ``smbm``.

Both compute ``C[M, N] = A[M, K] @ B[N, K]^T`` in BF16 with FP32 accumulation
for an exact M of 1 to 5, compiled for that M:

* ``smw`` (Wave): one wavefront owns one output element or a small register
  tile of them; each of its 64 lanes takes a K slice, multiplies with
  ``v_dot2_f32_bf16`` (FP32 FMA on gfx942) and the lanes are summed with DPP or
  ``ds_bpermute``. No MFMA and no LDS.
* ``smbm`` (BlockMFMA): a workgroup of 4 to 16 waves runs the 4x4x4 BF16 MFMA,
  with A read directly or staged once in LDS, optionally persistent over N.

The kernels are in ``kernels/gemm_a16w16_small_m_*.py``. A may be a column
slice of a wider activation (any row stride of at least K, unit column
stride) and is read in place; B and C are packed row-major.
"""

from __future__ import annotations

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

from .kernels.gemm_a16w16_small_m_block_mfma import (
    compile_gemm_decode_block_mfma_bf16,
)
from .kernels.gemm_a16w16_small_m_common import (
    DECODE_MAX_M,
    SMALL_M_POLICIES,
    BlockMfmaDecodeConfig,
    DecodeConfig,
    WaveDecodeConfig,
    iter_gemm_decode_configs,
    small_m_config_from_hgemm,
    small_m_config_to_hgemm,
)
from .kernels.gemm_a16w16_small_m_wave import compile_gemm_decode_wave_bf16

SMALL_M_MAX_M = DECODE_MAX_M
SMALL_M_ARCHS = ("gfx942", "gfx950")


def small_m_layout_supported(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> bool:
    """Whether the operands' layouts are ones the small-M kernels accept.

    A row-major with a unit column stride (any row stride of at least K), B and
    ``out`` packed, bias contiguous and of A's dtype. A tuned row is chosen
    from shape and dtype alone, so a caller uses this to fall back instead of
    raising on other layouts.
    """
    if a.dim() != 2 or b.dim() != 2:
        return False
    m, k = a.shape
    if a.stride(1) != 1 or (m > 1 and a.stride(0) < k):
        return False
    if b.stride() != (k, 1):
        return False
    if bias is not None and (not bias.is_contiguous() or bias.dtype != a.dtype):
        return False
    return out is None or out.stride() == (b.shape[0], 1)


def _byte_ranges(tensor: torch.Tensor) -> list[tuple[int, int]]:
    """Byte ranges of an operand: one per row for a strided A, else one."""
    begin = tensor.data_ptr()
    size = tensor.element_size()
    if tensor.dim() == 2 and tensor.shape[0] > 1:
        rows, cols = tensor.shape
        row_stride = tensor.stride(0)
        if tensor.stride(1) == 1 and row_stride > cols:
            return [
                (
                    begin + row * row_stride * size,
                    begin + (row * row_stride + cols) * size,
                )
                for row in range(rows)
            ]
    return [(begin, begin + tensor.numel() * size)]


def _is_fake(tensor: torch.Tensor) -> bool:
    """A FakeTensor (AOT dry run), whose ``data_ptr`` is not an address."""
    return isinstance(tensor, torch._subclasses.FakeTensor)


def _overlaps(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    if (_is_fake(lhs) or _is_fake(rhs)) and (
        lhs.untyped_storage()._cdata != rhs.untyped_storage()._cdata
    ):
        # The AOT dry run's data_ptr is storage identity plus offset: two
        # storages are not comparable and never alias.
        return False
    return any(
        lhs_begin < rhs_end and rhs_begin < lhs_end
        for lhs_begin, lhs_end in _byte_ranges(lhs)
        for rhs_begin, rhs_end in _byte_ranges(rhs)
    )


def _validate(a, b, c, bias, gfx) -> tuple[int, int, int]:
    for name, t in (("A", a), ("B", b), ("C", c)):
        if t.dim() != 2:
            raise ValueError(f"{name} must be rank 2, got rank {t.dim()}")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must have dtype torch.bfloat16")
    m, k = a.shape
    n, b_k = b.shape
    if not 1 <= m <= SMALL_M_MAX_M:
        raise ValueError(f"small-M GEMM supports exact M in [1, {SMALL_M_MAX_M}]")
    if b_k != k or tuple(c.shape) != (m, n):
        raise ValueError(
            f"shapes do not match: A {tuple(a.shape)}, B {tuple(b.shape)}, "
            f"C {tuple(c.shape)}"
        )
    if a.device != b.device or a.device != c.device:
        raise ValueError("A, B, and C must be on the same device")
    if bias is not None and (
        bias.shape != (n,) or bias.dtype != a.dtype or bias.device != a.device
    ):
        raise ValueError(f"`bias` must be a ({n},) tensor of A's dtype and device")
    if not small_m_layout_supported(a, b, bias, c):
        raise ValueError(
            "small-M GEMM needs A row-major with a unit column stride and a row "
            "stride of at least K, B and C packed row-major, and a contiguous "
            f"bias; got strides A {tuple(a.stride())}, B {tuple(b.stride())}, "
            f"C {tuple(c.stride())}"
        )
    if _overlaps(c, a) or _overlaps(c, b) or (bias is not None and _overlaps(c, bias)):
        raise ValueError("C must not overlap A, B, or bias")
    if gfx not in SMALL_M_ARCHS:
        raise ValueError(f"small-M GEMM requires gfx942 or gfx950, got {gfx}")
    return m, n, k


def compile_gemm_a16w16_small_m(
    m: int,
    n: int,
    k: int,
    config: DecodeConfig,
    *,
    arch: str,
    num_cus: int | None = None,
    has_bias: bool = False,
    strided_a: bool = False,
):
    """Compile one exact ``(arch, M, N, K, config)`` small-M kernel."""
    if isinstance(config, WaveDecodeConfig):
        return compile_gemm_decode_wave_bf16(
            m, n, k, config, arch, has_bias=has_bias, strided_a=strided_a
        )
    if isinstance(config, BlockMfmaDecodeConfig):
        return compile_gemm_decode_block_mfma_bf16(
            m,
            n,
            k,
            config,
            arch,
            num_cus=num_cus,
            has_bias=has_bias,
            strided_a=strided_a,
        )
    raise TypeError(f"unsupported small-M config type: {type(config).__name__}")


def gemm_a16w16_small_m(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    config: dict,
    bias: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Launch the small-M policy named by the hgemm ``config`` dict into ``out``."""
    gfx = get_gfx_runtime()
    m, n, k = _validate(a, b, out, bias, gfx)
    small_m_config = small_m_config_from_hgemm(config)
    launch_stream = torch.cuda.current_stream(a.device) if stream is None else stream
    if m == 1 and a.stride() != (k, 1):
        # A one-row A has no meaningful row stride; the packed kernel serves it.
        a = a.as_strided((1, k), (k, 1))
    launcher = compile_gemm_a16w16_small_m(
        m,
        n,
        k,
        small_m_config,
        arch=gfx,
        num_cus=get_cu_num(),
        has_bias=bias is not None,
        strided_a=a.stride(0) != k,
    )
    with torch.cuda.device(a.device):
        launcher(a, b, out, bias=bias, stream=fx.Stream(launch_stream))
    return out


def get_small_m_configs(m: int, n: int, k: int, arch: str) -> list[dict]:
    """The hgemm config dicts of the bounded small-M tuning catalog."""
    if not 1 <= m <= SMALL_M_MAX_M or arch not in SMALL_M_ARCHS:
        return []
    return [
        small_m_config_to_hgemm(config)
        for config in iter_gemm_decode_configs(m, n, k, arch)
    ]


__all__ = [
    "SMALL_M_ARCHS",
    "SMALL_M_MAX_M",
    "SMALL_M_POLICIES",
    "compile_gemm_a16w16_small_m",
    "gemm_a16w16_small_m",
    "get_small_m_configs",
    "small_m_layout_supported",
]
