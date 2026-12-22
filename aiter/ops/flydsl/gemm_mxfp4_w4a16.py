# SPDX-License-Identifier: MIT

"""Dense BF16 × packed MXFP4 linear on RDNA3.5."""

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

import flydsl.expr as fx
import torch
from torch.nn.functional import pad

from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime_for_device

from .gemm_mxfp4_w4a16_config import (
    SUPPORTED_ARCHS,
    MXFP4W4A16Config,
    _heuristic_config,
    _smaller_m_tail,
    select_mxfp4_w4a16_config,
    validate_config,
)
from .kernels.gemm.mxfp4_w4a16.rdna3.common import RUNTIME_M
from .kernels.gemm.mxfp4_w4a16.rdna3.dot2 import launch_dot2
from .kernels.gemm.mxfp4_w4a16.rdna3.mxfp4_w4a16 import (
    MX_BLOCK_K,
    launch_compact,
    launch_mxfp4_w4a16,
    launch_pipeline,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg

__all__ = [
    "MXFP4W4A16Config",
    "PreparedMXFP4Weight",
    "flydsl_gemm_mxfp4_w4a16",
    "prepare_gemm_mxfp4_w4a16_weight",
]


@dataclass(frozen=True)
class PreparedMXFP4Weight:
    """Word-major E2M1 bytes and scale-major E8M0 bytes.

    Split-nibble words hold codes 0–3 in their low nibbles and codes 4–7
    in their high nibbles. Older prepared weights default to checkpoint order.
    """

    packed: torch.Tensor
    scales: torch.Tensor
    n: int
    k: int
    split_nibbles: bool = False
    grouped_words: bool = False


def prepare_gemm_mxfp4_w4a16_weight(
    weight: torch.Tensor, scale: torch.Tensor, *, grouped_words: bool = False
) -> PreparedMXFP4Weight:
    """Repack checkpoint E2M1 bytes [N, K/2] and E8M0 scales [N, ceil(K/32)]."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError("weight and scale must be 2-D")
    if weight.device != scale.device:
        raise ValueError("weight and scale must be on the same device")
    if weight.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise TypeError("weight and scale must be uint8")

    n, packed_k = weight.shape
    k = 2 * packed_k
    if min(n, k) < 1 or scale.shape != (n, (k + MX_BLOCK_K - 1) // MX_BLOCK_K):
        raise ValueError(
            "weight and scale shapes must agree and N and K must be positive"
        )
    word_count = (packed_k + 3) // 4
    if max(n * k, word_count * n * 4) >= 1 << 31:
        raise ValueError("Packed weight offsets must fit in signed 32 bits")

    if packed_k % 4:
        weight = pad(weight, (0, -packed_k % 4))
    words = weight.reshape(n, word_count, 4)
    split_nibbles = k % MX_BLOCK_K == 0
    if grouped_words and not split_nibbles:
        raise ValueError("Grouped words require complete MXFP4 scale blocks")
    if split_nibbles:
        words = _split_nibble_words(words)
    if grouped_words:
        words = words.reshape(n, k // MX_BLOCK_K, MX_BLOCK_K // 2)
    return PreparedMXFP4Weight(
        words.transpose(0, 1).clone(memory_format=torch.contiguous_format),
        scale.T.clone(memory_format=torch.contiguous_format),
        n,
        k,
        split_nibbles=split_nibbles,
        grouped_words=grouped_words,
    )


def _split_nibble_words(words):
    codes = torch.stack((words & 15, words >> 4), dim=-1).flatten(-2)
    return codes[..., :4] | (codes[..., 4:] << 4)


def _allocate_workspace(device, shape, config):
    m, n, _ = shape
    block_m = config.group_tile_m * config.wave_groups_m
    block_n = config.group_tile_n * config.wave_groups_n
    tiles = (
        ((m + block_m - 1) // block_m)
        * ((n + block_n - 1) // block_n)
        * config.wave_groups
    )
    partial_count = tiles * config.split_k * config.group_tile_m * config.group_tile_n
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
        block_m = config.group_tile_m * config.wave_groups_m
        padded = ((m + block_m - 1) // block_m) * block_m
        if 2 * padded * max(n, k) < 1 << 31:
            # The launch grid and split-K workspace already cover full tiles.
            # The A and C descriptors still bound accesses by the actual rows.
            return padded
    return RUNTIME_M if mode else m


def _select_launch(config, legacy_packed, split_nibbles, grouped_words, stream):
    if config.family == "dot2":
        if not split_nibbles or grouped_words:
            raise ValueError("dot2 requires word-major split-nibble weights")
        return launch_dot2, (stream,)
    launch = launch_mxfp4_w4a16
    launch_tail = (
        legacy_packed,
        split_nibbles,
        stream,
        config.serpentine_traversal,
        config.two_accumulator_reduction,
    )
    if not split_nibbles and config.family != "general":
        # The compatibility kernel consumes the original checkpoint order.
        return launch, launch_tail
    if config.family == "pipeline":
        launch = launch_pipeline
        owner = config.b_channel_owner
        launch_tail += (
            config.b_decode_prefetch, config.b_decode_scale_reuse or bool(owner),
            bool(owner), owner == "upper", config.hoist_b_scale_guard,
            config.fragment_major_lds, config.wmma_a_chunk, config.wmma_a_pipeline, config.xor_lds,
        )
    elif config.family == "compact":
        launch = launch_compact
        launch_tail += (
            config.b_decode_prefetch, True, config.compact_m_partials,
            grouped_words, config.hoist_b_scale_guard, config.fence_stage_loads,
        )
    else:
        compact_mode = 2 if config.vector_m_partials else (3 if config.compact_m_partials else 0)
        launch_tail += (
            config.column_shift_per_row, config.shared_b_scale_table, compact_mode,
            config.fence_stage_loads, config.hoist_b_scale_guard,
            config.split_k_in_workgroup, config.right_cache_hot_stages,
            config.right_cache_phase_length, config.b_decode_interleave,
            config.cooperative_direct_b, config.last_split_partial_bypass,
        )
    return launch, launch_tail


def flydsl_gemm_mxfp4_w4a16(
    a: torch.Tensor,
    prepared: PreparedMXFP4Weight,
    *,
    out: torch.Tensor | None = None,
    config: MXFP4W4A16Config | None = None,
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
    legacy_packed = prepared.packed.ndim == 1
    split_nibbles = prepared.split_nibbles
    grouped_words = prepared.grouped_words
    if grouped_words and (not split_nibbles or k % MX_BLOCK_K or prepared.packed.data_ptr() % 16):
        raise ValueError("Grouped words require aligned split-nibble storage in complete scale blocks")
    if split_nibbles and legacy_packed:
        raise ValueError("Split-nibble weights require word-major storage")
    if grouped_words:
        packed_shape = (k // MX_BLOCK_K, n, MX_BLOCK_K // 2)
    else:
        packed_shape = ((n * k + 1) // 2,) if legacy_packed else ((k + 7) // 8, n, 4)
    for tensor, shape in (
        (prepared.packed, packed_shape),
        (prepared.scales, ((k + MX_BLOCK_K - 1) // MX_BLOCK_K, n)),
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
    if arch not in SUPPORTED_ARCHS:
        raise RuntimeError(f"FlyDSL MXFP4 W4A16 requires gfx1151, got {arch}")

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
            if split_nibbles:
                config = select_mxfp4_w4a16_config(
                    arch, *shape, cu_count, grouped_words=grouped_words
                )
                if runtime_m is None:
                    runtime_m = "tiles"
            else:
                config = _heuristic_config(*shape, cu_count)
        elif isinstance(config, MXFP4W4A16Config):
            validate_config(config, shape)
        else:
            raise TypeError("config must be an MXFP4W4A16Config")
        if grouped_words and (
            not config.b_scale_reuse4 or config.b_decode_scale_reuse
            or config.b_channel_owner or config.last_split_partial_bypass
            or config.b_decode_interleave or config.column_shift_per_row
        ):
            raise ValueError("Grouped words require the general four-word B scale reuse schedule")
        if config.hoist_b_scale_guard and not split_nibbles and not config.b_channel_owner:
            raise ValueError("The scale lookup needs split-nibble weights")
        if config.right_cache_hot_stages and not split_nibbles:
            raise ValueError("Cache phase selection requires split-nibble weights")
        if config.vector_m_partials and not split_nibbles:
            raise ValueError("Vector compact partials require split-nibble weights")
        if config.xor_lds and not split_nibbles:
            raise ValueError("XOR LDS requires split-nibble weights")
        if config.fragment_major_lds and not split_nibbles:
            raise ValueError("Fragment-major LDS requires split-nibble weights")
        if config.wmma_a_chunk and not split_nibbles:
            raise ValueError("Chunked WMMA A requires split-nibble weights")
        if config.split_k_in_workgroup and not split_nibbles:
            raise ValueError("Workgroup split-K requires split-nibble weights")
        if split_nibbles and k % MX_BLOCK_K and config.b_decode_prefetch:
            raise ValueError("Prefetched split-nibble B requires complete scale groups")

        partials, counters = fx.Empty(), fx.Empty()
        if config.split_k > 1 and not config.split_k_in_workgroup:
            if torch.cuda.is_current_stream_capturing():
                # Graph-private scratch keeps replays independent of eager calls.
                partials, counters = _allocate_workspace(a.device, shape, config)
            else:
                current = torch.cuda.current_stream(a.device)
                partials, counters = _eager_workspace(a.device, current, shape, config)

        # The validated tensors have fixed dtype, rank and layout for this key.
        launch, launch_tail = _select_launch(
            config, legacy_packed, split_nibbles, grouped_words, current_stream_arg(a.device)
        )
        row_segments = ()
        if config.split_m_tail:
            main_rows, remainder = _smaller_m_tail(config, m)
            row_segments = (
                (0, main_rows, replace(config, split_m_tail=False), "main"),
                (main_rows, m - main_rows, remainder, "m-tail"),
            )
        use_runtime_m = (
            runtime_m
            and not config.compact_m_partials
            and not config.last_split_partial_bypass
            and not config.b_channel_owner
            and (split_nibbles or config.family == "general")
        )
        row_mode = runtime_m if use_runtime_m else False
        if config.family == "dot2":
            # A scalar dword load would round an odd BF16 offset down.
            # Keep the vector buffer path for unaligned contiguous views.
            aligned = a.data_ptr() % 16 == 0
            _run_compiled(
                launch, a, prepared.packed, prepared.scales, out,
                *shape, *config.kernel_args(), aligned, *launch_tail,
                specialization_key=(a.device, shape, config, aligned),
            )
        elif row_segments:
            for row_start, row_count, row_config, suffix in row_segments:
                sub_shape = (_launch_rows(row_count, n, k, row_config, row_mode), n, k)
                key_shape = sub_shape if use_runtime_m else shape
                _run_compiled(
                    launch,
                    a[row_start : row_start + row_count],
                    prepared.packed,
                    prepared.scales,
                    out[row_start : row_start + row_count],
                    partials,
                    counters,
                    *sub_shape,
                    *row_config.kernel_args(),
                    *launch_tail,
                    specialization_key=(a.device, key_shape, row_config, legacy_packed, split_nibbles, grouped_words, suffix),
                )
        else:
            launch_shape = (_launch_rows(m, n, k, config, row_mode), n, k)
            _run_compiled(
                launch,
                a,
                prepared.packed,
                prepared.scales,
                out,
                partials,
                counters,
                *launch_shape,
                *config.kernel_args(),
                *launch_tail,
                specialization_key=(
                    a.device, launch_shape, config, legacy_packed, split_nibbles, grouped_words,
                ),
            )
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out
