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
    _smaller_m_tail,
    select_mxfp4_w4a16_config,
    validate_config,
)
from .kernels.gemm.mxfp4_w4a16.rdna3.mxfp4_w4a16 import (
    MX_BLOCK_K,
    launch_mxfp4_w4a16,
    launch_compact,
    launch_pipeline,
)
from .kernels.gemm.mxfp4_w4a16.rdna3.common import RUNTIME_M
from .kernels.tensor_shim import _run_compiled, current_stream_arg

# Opt-in for the isolated M4096 partial-tail schedule experiment.
EXPERIMENTAL_M4096_TAIL_SPLIT = False

__all__ = [
    "MXFP4W4A16Config",
    "PreparedMXFP4Weight",
    "flydsl_gemm_mxfp4_w4a16",
    "prepare_gemm_mxfp4_w4a16_weight",
]


_GATE_UP_CHANNEL_OWNER_CONFIG = MXFP4W4A16Config(
    group_tile_m=256,
    group_tile_n=128,
    stage_k=32,
    waves_per_group_m=2,
    waves_per_group_n=4,
    traversal_group_m=1,
    split_k=1,
    wave_groups_m=1,
    wave_groups_n=1,
    k_unroll=2,
    right_cache_modifier=2,
    left_cache_modifier=0,
    left_in_registers=False,
    right_in_registers=False,
    b_lds_mode='padding_swizzle',
    lds_buffers=1,
    serpentine_traversal=False,
    two_accumulator_reduction=False,
    b_decode_prefetch=True,
    b_scale_reuse4=False,
    b_decode_scale_reuse=True,
)


_GDN_BA_SMALL_PARTIAL_CONFIG = MXFP4W4A16Config(
    b_decode_interleave=False,
    b_decode_prefetch=False,
    b_decode_scale_reuse=False,
    b_lds_mode='padding',
    b_scale_reuse4=False,
    column_shift_per_row=0,
    group_tile_m=16,
    group_tile_n=16,
    k_unroll=2,
    last_split_partial_bypass=False,
    lds_buffers=1,
    left_cache_modifier=0,
    left_in_registers=False,
    right_cache_modifier=2,
    right_in_registers=True,
    serpentine_traversal=False,
    split_k=20,
    stage_k=128,
    traversal_group_m=1,
    two_accumulator_reduction=True,
    wave_groups_m=1,
    wave_groups_n=1,
    waves_per_group_m=1,
    waves_per_group_n=1,
)


_ATTQKV_CHANNEL_OWNER_CONFIG = replace(_GATE_UP_CHANNEL_OWNER_CONFIG, right_cache_modifier=0)


_ATT_OUT_M64_COOPERATIVE_B_CONFIG = MXFP4W4A16Config(
    group_tile_m=64,
    group_tile_n=32,
    stage_k=32,
    waves_per_group_m=1,
    waves_per_group_n=1,
    traversal_group_m=1,
    split_k=2,
    wave_groups_m=1,
    wave_groups_n=2,
    k_unroll=4,
    right_cache_modifier=6,
    left_cache_modifier=0,
    left_in_registers=False,
    right_in_registers=True,
    b_lds_mode='padding_swizzle',
    lds_buffers=1,
    serpentine_traversal=False,
    two_accumulator_reduction=False,
    b_decode_prefetch=False,
    b_scale_reuse4=False,
    b_decode_scale_reuse=False,
    b_decode_interleave=True,
    column_shift_per_row=0,
    last_split_partial_bypass=False,
)

_ATT_OUT_M32_COOPERATIVE_B_CONFIG = replace(_ATT_OUT_M64_COOPERATIVE_B_CONFIG, group_tile_m=32, right_cache_modifier=4)

_ATT_OUT_M16_SHARED_TABLE_CONFIG = replace(_ATT_OUT_M32_COOPERATIVE_B_CONFIG, group_tile_m=16, split_k=4, wave_groups_n=4, k_unroll=2, left_in_registers=True, right_in_registers=False, b_decode_interleave=False)
_ATT_OUT_SMALL_SHARED_TABLE_CONFIG = replace(
    _ATT_OUT_M16_SHARED_TABLE_CONFIG, left_cache_modifier=2, right_cache_modifier=2, b_lds_mode="padding"
)

_MLP_DOWN_SHARED_TABLE_CONFIGS = {
    (16, 5120, 17408): replace(_ATT_OUT_SMALL_SHARED_TABLE_CONFIG, wave_groups_n=1, right_cache_modifier=4),
    (32, 5120, 17408): replace(_ATT_OUT_SMALL_SHARED_TABLE_CONFIG, group_tile_m=32, wave_groups_n=2, right_cache_modifier=4, left_cache_modifier=0),
}

_ATT_QKV_M64_SHARED_TABLE_CONFIG = MXFP4W4A16Config(
    group_tile_m=64, group_tile_n=128, stage_k=32, waves_per_group_n=4,
    split_k=1, k_unroll=2, right_cache_modifier=0,
)
_GATE_UP_M64_SHARED_TABLE_CONFIG = replace(
    _ATT_QKV_M64_SHARED_TABLE_CONFIG, group_tile_n=64, stage_k=16, waves_per_group_n=1,
)
_GDN_QKVZ_M64_SHARED_TABLE_CONFIG = replace(
    _ATT_QKV_M64_SHARED_TABLE_CONFIG, waves_per_group_m=2,
    waves_per_group_n=2, traversal_group_m=2,
)

_ATT_QKV_M32_SHARED_TABLE_CONFIG = replace(
    _ATT_QKV_M64_SHARED_TABLE_CONFIG, group_tile_m=32, group_tile_n=32,
    waves_per_group_n=1, wave_groups_n=4, right_cache_modifier=4,
    b_lds_mode="padding_swizzle",
)
_GDN_QKVZ_M32_SHARED_TABLE_CONFIG = replace(
    _GDN_QKVZ_M64_SHARED_TABLE_CONFIG, group_tile_m=32, group_tile_n=64,
    waves_per_group_m=1, traversal_group_m=1, k_unroll=4, right_cache_modifier=4,
)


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


def _select_launch(shape, config, legacy_packed, split_nibbles, grouped_words, stream, use_projection_specializations):
    """Resolve the family and compile-time options for eager launches and offline builds."""
    m, n, k = shape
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
    shared_table = config.shared_b_scale_table
    if use_projection_specializations and (
        (shape == (32, 14336, 5120) and config == _ATT_QKV_M32_SHARED_TABLE_CONFIG)
        or (shape == (32, 16384, 5120) and config == _GDN_QKVZ_M32_SHARED_TABLE_CONFIG)
        or (shape == (64, 14336, 5120) and config in (
            _ATT_QKV_M64_SHARED_TABLE_CONFIG,
            replace(_ATT_QKV_M64_SHARED_TABLE_CONFIG, right_cache_modifier=4),
        ))
        or (shape == (64, 16384, 5120) and config in (
            _GDN_QKVZ_M64_SHARED_TABLE_CONFIG,
            replace(_GDN_QKVZ_M64_SHARED_TABLE_CONFIG, k_unroll=4),
        ))
        or (shape == (64, 34816, 5120) and config == _GATE_UP_M64_SHARED_TABLE_CONFIG)
    ):
        shared_table = True
    if use_projection_specializations and config == _MLP_DOWN_SHARED_TABLE_CONFIGS.get(shape):
        shared_table = True
    if use_projection_specializations and shape in ((2, 5120, 6144), (4, 5120, 6144), (8, 5120, 6144)) and config == _ATT_OUT_SMALL_SHARED_TABLE_CONFIG:
        shared_table = True
    if use_projection_specializations and shape == (16, 5120, 6144) and config == _ATT_OUT_M16_SHARED_TABLE_CONFIG:
        shared_table = True
    if config.family == "pipeline":
        launch = launch_pipeline
        owner = config.b_channel_owner
        if use_projection_specializations and config.b_decode_scale_reuse:
            if shape in ((2048, 14336, 5120), (4096, 14336, 5120)) and config == _ATTQKV_CHANNEL_OWNER_CONFIG:
                owner = "upper" if m == 4096 else "lower"
            elif shape in ((1024, 34816, 5120), (2048, 34816, 5120), (4096, 34816, 5120)) and (
                config == _GATE_UP_CHANNEL_OWNER_CONFIG
                or (m == 4096 and config == replace(_GATE_UP_CHANNEL_OWNER_CONFIG, serpentine_traversal=True))
            ):
                owner = "lower" if m == 4096 else "upper"
        launch_tail += (
            config.b_decode_prefetch, config.b_decode_scale_reuse or bool(owner),
            bool(owner), owner == "upper", config.hoist_b_scale_guard or (bool(owner) and not config.b_channel_owner),
            config.fragment_major_lds, config.wmma_a_chunk, config.wmma_a_pipeline,
        )
    elif config.family == "compact":
        launch = launch_compact
        launch_tail += (
            config.b_decode_prefetch, True, config.compact_m_partials,
            grouped_words, config.hoist_b_scale_guard, config.fence_stage_loads,
        )
    else:
        compact_mode = 2 if config.vector_m_partials else (3 if config.compact_m_partials else 0)
        if use_projection_specializations and m in (1, 2, 4, 8) and (n, k) == (96, 5120) and config == _GDN_BA_SMALL_PARTIAL_CONFIG:
            compact_mode = 1 if m <= 2 else 2
        cooperative = config.cooperative_direct_b or (
            use_projection_specializations and config.b_decode_interleave and (
                shape == (32, 16384, 5120)
                or (shape == (32, 5120, 6144) and config == _ATT_OUT_M32_COOPERATIVE_B_CONFIG)
                or (shape == (64, 5120, 6144) and config == _ATT_OUT_M64_COOPERATIVE_B_CONFIG)
            )
        )
        launch_tail += (
            config.column_shift_per_row, shared_table, compact_mode,
            config.fence_stage_loads, config.hoist_b_scale_guard,
            config.split_k_in_workgroup, config.right_cache_hot_stages,
            config.right_cache_phase_length, config.b_decode_interleave,
            cooperative, config.last_split_partial_bypass,
        )
    return launch, launch_tail


def flydsl_gemm_mxfp4_w4a16(
    a: torch.Tensor,
    prepared: PreparedMXFP4Weight,
    *,
    out: torch.Tensor | None = None,
    config: MXFP4W4A16Config | None = None,
    stream: torch.cuda.Stream | None = None,
    general_schedules: bool = False,
    runtime_m: bool | Literal["tiles"] = False,
) -> torch.Tensor:
    """Run dense BF16 × MXFP4 on gfx1151 with BF16 output and FP32 accumulation.

    General schedules use geometry-based validation and dispatch. With no
    explicit config, the first eager call qualifies a plan for the canonical
    prepared layout. Later calls on the same device and shape reuse it.
    The experimental runtime_m path reuses eligible general kernels across M.
    Use "tiles" to specialize on the number of M tiles with runtime bounds.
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
    if runtime_m and not general_schedules:
        raise ValueError("runtime_m requires general_schedules")
    use_projection_specializations = split_nibbles and not general_schedules
    supplied_out = out is not None
    if supplied_out:
        _check_output(out, a, prepared, (m, n))

    with torch.cuda.device(a.device), torch.cuda.stream(stream):
        if out is None:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        if m == 0:
            return out

        use_qkv_mixed_height = False
        use_tuned_tail = False
        if config is None and general_schedules:
            if legacy_packed or grouped_words or split_nibbles != (k % MX_BLOCK_K == 0) or k % 2:
                raise ValueError("Automatic general selection requires the canonical prepared weight layout")
            from .gemm_mxfp4_w4a16_selector import select_general_mxfp4_w4a16_plan

            config, runtime_m = select_general_mxfp4_w4a16_plan(shape, a.device)
        if config is None:
            cu_count = get_cu_num_device(a.device.index)
            config = select_mxfp4_w4a16_config(arch, *shape, cu_count)
            if config.right_cache_hot_stages and not split_nibbles:
                # Legacy packed inputs use the compatibility decoder without cache phasing.
                config = replace(config, shared_b_scale_table=False, right_cache_hot_stages=0)
            use_qkv_mixed_height = (
                shape == (4096, 14336, 5120) and cu_count == 40 and split_nibbles
                and config == _ATTQKV_CHANNEL_OWNER_CONFIG
            )
            use_tuned_tail = (
                shape == (4096, 5120, 17408) and cu_count == 40 and split_nibbles
            )
        elif isinstance(config, MXFP4W4A16Config):
            validate_config(config, shape, general_schedules=general_schedules)
        else:
            raise TypeError("config must be an MXFP4W4A16Config")
        if grouped_words and (
            not general_schedules or not config.b_scale_reuse4 or config.b_decode_scale_reuse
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
            shape, config, legacy_packed, split_nibbles, grouped_words,
            current_stream_arg(a.device), use_projection_specializations,
        )
        tail_split = (
            (use_tuned_tail or (not general_schedules and EXPERIMENTAL_M4096_TAIL_SPLIT))
            and shape == (4096, 5120, 17408)
            and config.group_tile_m == 320
            and config.split_k == 1
            and config.b_decode_scale_reuse
        )
        if use_qkv_mixed_height:
            config = replace(config, group_tile_m=320)
        row_segments = ()
        if tail_split or use_qkv_mixed_height:
            # Keep twelve complete BM320 tiles and replace the padded final
            # BM320 tile with one BM256 tile. The derived config keeps the
            # already validated K/N schedule and is not selector-visible.
            row_segments = (
                (0, 3840, config, 'main-m320'),
                (3840, 256, replace(config, group_tile_m=256), 'tail-m256'),
            )
        elif config.split_m_tail:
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
        if row_segments:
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
                    use_projection_specializations,
                ),
            )
    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out
