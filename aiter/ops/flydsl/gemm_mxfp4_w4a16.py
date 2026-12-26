# SPDX-License-Identifier: MIT

"""Dense BF16 × packed MXFP4 linear on gfx1151."""

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime_for_device

from .kernels.gemm.mxfp4_w4a16.kernel.common import (
    MX_BLOCK_K,
    RUNTIME_M,
    _row_extent,
    _smaller_m_tail,
)
from .kernels.gemm.mxfp4_w4a16.kernel.dot2 import (
    Rdna3Mxfp4W4a16Dot2Config,
    _gemv_mxfp4_dot2,
)
from .kernels.gemm.mxfp4_w4a16.kernel.general import (
    Rdna3Mxfp4W4a16GeneralConfig,
    _matmul_general,
)
from .kernels.gemm.mxfp4_w4a16.kernel.pipeline import (
    Rdna3Mxfp4W4a16PipelineConfig,
    _matmul_pipeline,
)
from .kernels.gemm.mxfp4_w4a16.selector import (
    TARGET_ARCH,
    Rdna3Mxfp4W4a16Config,
    select_mxfp4_w4a16_config,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg

__all__ = [
    "PreparedMXFP4Weight",
    "Rdna3Mxfp4W4a16Dot2Config",
    "Rdna3Mxfp4W4a16GeneralConfig",
    "Rdna3Mxfp4W4a16PipelineConfig",
    "flydsl_gemm_mxfp4_w4a16",
    "prepare_gemm_mxfp4_w4a16_weight",
]


@dataclass(frozen=True)
class PreparedMXFP4Weight:
    """Word-major E2M1 bytes and scale-major E8M0 bytes.

    Split-nibble words hold codes 0–3 in their low nibbles and codes 4–7
    in their high nibbles.
    """

    packed: torch.Tensor
    scales: torch.Tensor
    n: int
    k: int

    @classmethod
    def from_packed(
        cls, packed: torch.Tensor, scales: torch.Tensor
    ) -> "PreparedMXFP4Weight":
        """Wrap previously prepared tensors stored as separate layer parameters."""
        blocks, n = scales.shape
        return cls(packed, scales, n, blocks * MX_BLOCK_K)


def prepare_gemm_mxfp4_w4a16_weight(
    weight: torch.Tensor, scale: torch.Tensor
) -> PreparedMXFP4Weight:
    """Repack checkpoint E2M1 bytes [N, K/2] and E8M0 scales [N, K/32]."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError("weight and scale must be 2-D")
    if weight.device != scale.device:
        raise ValueError("weight and scale must be on the same device")
    if weight.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise TypeError("weight and scale must be uint8")

    n, packed_k = weight.shape
    k = 2 * packed_k
    assert k % MX_BLOCK_K == 0, "MXFP4 requires K divisible by 32"
    if min(n, k) < 1 or scale.shape != (n, k // MX_BLOCK_K):
        raise ValueError(
            "weight and scale shapes must agree and N and K must be positive"
        )
    if n * k >= 1 << 31:
        raise ValueError("Packed weight offsets must fit in signed 32 bits")
    words = _split_nibble_words(weight.reshape(n, k // 8, 4))
    return PreparedMXFP4Weight.from_packed(
        words.transpose(0, 1).clone(memory_format=torch.contiguous_format),
        scale.T.clone(memory_format=torch.contiguous_format),
    )


def _split_nibble_words(words):
    codes = torch.stack((words & 15, words >> 4), dim=-1).flatten(-2)
    return codes[..., :4] | (codes[..., 4:] << 4)


def _allocate_workspace(device, shape, config):
    m, n, _ = shape
    block_m = config.group_tile_m
    block_n = config.group_tile_n * config.wave_groups_n
    tiles = (
        ((m + block_m - 1) // block_m)
        * ((n + block_n - 1) // block_n)
        * config.wave_groups_n
    )
    # Compact partials store only live row pairs. A single row uses half a wave.
    tile_rows = config.group_tile_m
    if config.split_k_mode == "compact":
        tile_rows = 1 if m == 1 else 2 * ((m + 1) // 2)
    partial_count = tiles * config.split_k * tile_rows * config.group_tile_n
    if partial_count >= 1 << 31:
        raise ValueError("Split-K workspace exceeds the 32-bit element offset limit")
    partials = torch.empty(partial_count, dtype=torch.float32, device=device)
    counters = torch.zeros(
        tiles * config.compute_threads, dtype=torch.int32, device=device
    )
    return partials, counters


@lru_cache(maxsize=32)
def _eager_workspace(device, stream, shape, config):
    with torch.cuda.stream(stream):
        return _allocate_workspace(device, shape, config)


def _check_output(out, a, prepared, shape):
    if out.dtype != torch.bfloat16 or out.shape != shape or out.device != a.device:
        raise ValueError(f"out must have shape {shape} and be BF16 on {a.device}")
    if not out.is_contiguous() or out.is_neg():
        raise ValueError("out must be a contiguous tensor without a negative view")
    if torch.is_grad_enabled() and out.requires_grad:
        raise RuntimeError("MXFP4 W4A16 does not support autograd")

    start = out.data_ptr()
    end = start + out.numel() * out.element_size()
    for tensor in (a, prepared.packed, prepared.scales):
        source = tensor.data_ptr()
        if start < source + tensor.numel() * tensor.element_size() and source < end:
            raise ValueError("out must not overlap an input tensor")


def _launch_rows(m, n, k, config, mode):
    if mode == "tiles":
        block_m = config.group_tile_m
        padded = ((m + block_m - 1) // block_m) * block_m
        if 2 * padded * max(n, k) < 1 << 31:
            # The launch grid and split-K workspace already cover full tiles.
            # The A and C descriptors still bound accesses by the actual rows.
            return padded
    return RUNTIME_M if mode else m


_WMMA_KERNELS = {
    Rdna3Mxfp4W4a16GeneralConfig: _matmul_general,
    Rdna3Mxfp4W4a16PipelineConfig: _matmul_pipeline,
}


@flyc.jit
def _launch_wmma(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    out: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    config: fx.Constexpr,
    stream: fx.Stream,
):
    kernel = _WMMA_KERNELS[type(config)]
    rows = _row_extent(a, m)
    blocks_m = fx.ceildiv(rows, config.group_tile_m)
    blocks_n = fx.ceildiv(n, config.group_tile_n * config.wave_groups_n)
    grid_splits = 1 if config.split_k_mode == "workgroup" else config.split_k
    local_splits = config.split_k if config.split_k_mode == "workgroup" else 1
    kernel(a, packed, scales, out, partials, counters, m, n, k, config).launch(
        grid=(blocks_m * blocks_n * grid_splits, 1, 1),
        block=(config.threads * local_splits, 1, 1),
        stream=stream,
    )


@flyc.jit
def _launch_dot2(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    out: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    config: fx.Constexpr,
    aligned: fx.Constexpr,
    stream: fx.Stream,
):
    _gemv_mxfp4_dot2(a, packed, scales, out, m, n, k, config, aligned).launch(
        grid=(n // config.group_tile_n, 1, 1),
        block=(32 * config.split_k, 1, 1),
        stream=stream,
    )


def flydsl_gemm_mxfp4_w4a16(
    a: torch.Tensor,
    prepared: PreparedMXFP4Weight,
    *,
    out: torch.Tensor | None = None,
    config: Rdna3Mxfp4W4a16Config | None = None,
    stream: torch.cuda.Stream | None = None,
    runtime_m: bool | Literal["tiles"] | None = None,
) -> torch.Tensor:
    """Run dense BF16 × MXFP4 on gfx1151 with BF16 output and FP32 accumulation.

    The default schedule depends only on geometry and device properties.
    Automatic WMMA schedules specialize on tile count with runtime row bounds.
    Set runtime_m=True for dynamic rows or False for exact specialization.
    Small-M dot2 schedules always specialize on the exact row count.
    """
    if not isinstance(prepared, PreparedMXFP4Weight):
        raise TypeError("prepared must be a PreparedMXFP4Weight")
    if torch.version.hip is None or not a.is_cuda or a.dtype != torch.bfloat16:
        raise TypeError("a must be a BF16 ROCm GPU tensor")
    if a.ndim != 2 or not a.is_contiguous() or a.is_neg():
        raise ValueError("a must be a contiguous row-major matrix")
    if torch.is_grad_enabled() and a.requires_grad:
        raise RuntimeError("MXFP4 W4A16 does not support autograd")

    m, k = a.shape
    n = prepared.n
    if k != prepared.k or min(n, k) < 1:
        raise ValueError(
            "K must match the prepared weight and N and K must be positive"
        )
    assert k % MX_BLOCK_K == 0, "MXFP4 requires K divisible by 32"
    packed_shape = (k // 8, n, 4)
    for tensor, shape in (
        (prepared.packed, packed_shape),
        (prepared.scales, (k // MX_BLOCK_K, n)),
    ):
        if tensor.device != a.device or tensor.dtype != torch.uint8:
            raise ValueError(
                "Prepared weights and scales must be uint8 on the input device"
            )
        if tensor.shape != shape or not tensor.is_contiguous() or tensor.is_neg():
            raise ValueError(
                f"Prepared weight storage must be contiguous with shape {shape}"
            )
    if max(2 * m * k, 2 * m * n, n * k, prepared.packed.numel()) >= 1 << 31:
        raise ValueError("GEMM buffer offsets must fit in signed 32 bits")
    if stream is not None and stream.device != a.device:
        raise ValueError("stream and inputs must be on the same device")

    arch = get_gfx_runtime_for_device(a.device)
    if arch != TARGET_ARCH:
        raise RuntimeError(f"FlyDSL MXFP4 W4A16 requires {TARGET_ARCH}, got {arch}")

    shape = (m, n, k)
    supplied_out = out is not None
    if supplied_out:
        _check_output(out, a, prepared, (m, n))

    with torch.cuda.device(a.device), torch.cuda.stream(stream):
        if out is None:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        if m == 0:
            return out

        if config is None:
            cu_count = get_cu_num_device(a.device.index)
            config = select_mxfp4_w4a16_config(arch, *shape, cu_count)
            if runtime_m is None:
                runtime_m = "tiles"
        elif type(config) is Rdna3Mxfp4W4a16Dot2Config or type(config) in _WMMA_KERNELS:
            config.validate(shape)
        else:
            raise TypeError("Expected a Dot2, General or Pipeline MXFP4 W4A16 config")

        # The validated tensors have fixed dtype, rank and layout for this key.
        launch_stream = current_stream_arg(a.device)
        if isinstance(config, Rdna3Mxfp4W4a16Dot2Config):
            # A scalar dword load would round an odd BF16 offset down.
            # Keep the vector buffer path for unaligned contiguous views.
            aligned = a.data_ptr() % 16 == 0
            _run_compiled(
                _launch_dot2, a, prepared.packed, prepared.scales, out,
                m, n, k, config, aligned, launch_stream,
                specialization_key=(a.device, shape, config, aligned),
            )
        else:
            partials, counters = fx.Empty(), fx.Empty()
            if config.split_k > 1 and config.split_k_mode != "workgroup":
                if torch.cuda.is_current_stream_capturing():
                    # Graph-private scratch keeps replays independent of eager calls.
                    partials, counters = _allocate_workspace(a.device, shape, config)
                else:
                    current = torch.cuda.current_stream(a.device)
                    partials, counters = _eager_workspace(a.device, current, shape, config)

            row_segments = ()
            if config.split_m_tail:
                main_rows, remainder = _smaller_m_tail(config, m)
                row_segments = (
                    (0, main_rows, replace(config, split_m_tail=False), "main"),
                    (main_rows, m - main_rows, remainder, "m-tail"),
                )
            use_runtime_m = runtime_m and config.split_k_mode not in ("compact", "bypass")
            row_mode = runtime_m if use_runtime_m else False
            if row_segments:
                for row_start, row_count, row_config, suffix in row_segments:
                    launch_m = _launch_rows(row_count, n, k, row_config, row_mode)
                    key_shape = (launch_m, n, k) if use_runtime_m else shape
                    _run_compiled(
                        _launch_wmma,
                        a[row_start : row_start + row_count],
                        prepared.packed,
                        prepared.scales,
                        out[row_start : row_start + row_count],
                        partials,
                        counters,
                        launch_m, n, k, row_config,
                        launch_stream,
                        specialization_key=(a.device, key_shape, row_config, suffix),
                    )
            else:
                launch_m = _launch_rows(m, n, k, config, row_mode)
                _run_compiled(
                    _launch_wmma,
                    a,
                    prepared.packed,
                    prepared.scales,
                    out,
                    partials,
                    counters,
                    launch_m, n, k, config,
                    launch_stream,
                    specialization_key=(a.device, (launch_m, n, k), config),
                )
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out
