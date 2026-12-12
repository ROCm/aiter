# SPDX-License-Identifier: MIT
# Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from math import gcd
from typing import Any

import torch
from flydsl.utils import env

import aiter
from aiter import ActivationType, QuantType
from aiter.fused_moe import AUX_SORT_OPUS, moe_sorting
from aiter.fused_moe_registry import FusedMoeRequest
from aiter.jit.utils.chip_info import get_cu_num
from aiter.moev2.shapes import fp8_checkpoint_block
from aiter.ops.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import (
    absmax_workgroups,
    flydsl_absmax,
    flydsl_quant_per_tensor,
    sorted_sum,
)
from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8.common import (
    UNREAD_SCALE,
    launch_compiled,
)
from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg
from aiter.ops.moe_limits import require_swiglustep_limit


def _decimal(text: str) -> bool:
    """ASCII digits only (str.isdigit also takes superscripts int() rejects)."""
    return text.isascii() and text.isdigit()


@dataclass
class Config:
    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    use_prefill: bool
    down_path: str = "default"
    down_output_padding_bytes: int = 0
    use_batch1_algorithm: bool = False
    # Options, an optional fourth field of the config string ("nt", "s<n>",
    # "sk", "al", joined by "-" in that order); strings without it are
    # unchanged. They are per_1x128 options (unsupported_reason).
    # weight_nt: both GEMMs load the weights non-temporally (each expert's
    # weights are read once per call when its rows fit one row block), and
    # Gate/Up issues its first weight tile before the routing and scales.
    weight_nt: bool = False
    # down_split: workgroups that share one 16-row block of the default (or
    # atomic) Down (0 picks it from the shape); more parts suit fewer row blocks.
    down_split: int = 0
    # batch1_splitk_down ("sk", block-scaled batch-1 / direct configs): the
    # Down runs one workgroup per route and 64 channels, its four waves split
    # K, and adds the routes into the output with BF16 atomics (as CK stage 2),
    # in place of one wave per route; pays where the per-token workgroups
    # leave CUs idle. On these configs nt loads the Gate/Up weights (and the
    # split-K Down's) non-temporally.
    batch1_splitk_down: bool = False
    # atomic_after_loads ("al", atomic Down on the 32-row and 64-row tiles):
    # a tile's atomics go out after the next tile's weight loads, so waiting on
    # those loads does not wait on the atomics, instead of before them. The
    # 16-row atomic Down always orders them so. Measured on 304-CU MI300X
    # (per_1x128, Down us before / after): after wins with many routes
    # (2048x768 at 8192 tokens, M64: 558 / 533), before with fewer
    # (2048x768 at 1024 tokens: M64 102 / 111, M32 133 / 143).
    atomic_after_loads: bool = False

    def __post_init__(self):
        # "atomic" is the default Down adding each route into the output
        # (zeroed by the sort), like CK stage 2, in place of the routing sum.
        if self.down_path not in ("default", "atomic", "1x4_64x256", "8x1_compact"):
            raise ValueError(f"Unsupported Down path: {self.down_path}")
        if self.down_output_padding_bytes not in (0, 32, 64, 128):
            raise ValueError("Down output padding must be 0, 32, 64 or 128 bytes")
        if self.default_down and self.down_output_padding_bytes != 0:
            raise ValueError("The default Down path does not support output padding")
        if self.down_path != "default" and not self.use_prefill:
            raise ValueError("Specialized Down paths require prefill")
        if self.use_batch1_algorithm and (
            self.use_prefill or self.down_path != "default"
        ):
            raise ValueError(
                "Direct decoding cannot use prefill or specialized Down paths"
            )
        # The batch-1 kernels have a fixed tile, so any other tile would be misreported.
        tile = (self.BLOCK_M, self.BLOCK_N, self.BLOCK_K)
        if self.use_batch1_algorithm and tile != (16, 16, 16):
            raise ValueError("Direct decoding uses the 16_16_16 tile")
        if self.down_split and not self.use_prefill:
            raise ValueError("down_split is a prefill option")
        if self.batch1_splitk_down and self.use_prefill:
            raise ValueError("batch1_splitk_down is a batch-1 option")
        # The specialized Down kernels have no non-temporal weight loads.
        if self.weight_nt and not self.default_down:
            raise ValueError("nt requires the default or atomic Down path")
        if self.down_split and (
            self.BLOCK_M != 16
            or not self.default_down
            or self.down_split & (self.down_split - 1)
        ):
            raise ValueError(
                "down_split is a power of two for the 16-row default or atomic Down"
            )
        if self.atomic_after_loads and (
            self.down_path != "atomic" or self.BLOCK_M == 16
        ):
            raise ValueError(
                "al is an option of the atomic Down on the 32-row and 64-row tiles"
            )

    @property
    def default_down(self) -> bool:
        """The default Down kernel, with or without atomic output."""
        return self.down_path in ("default", "atomic")

    def to_string(self):
        # Only direct decoding adds the fifth tile field, so existing strings are unchanged.
        batch1 = "_True" if self.use_batch1_algorithm else ""
        options = ["nt"] if self.weight_nt else []
        if self.down_split:
            options.append(f"s{self.down_split}")
        if self.batch1_splitk_down:
            options.append("sk")
        if self.atomic_after_loads:
            options.append("al")
        suffix = ":" + "-".join(options) if options else ""
        return (
            f"{self.BLOCK_M}_{self.BLOCK_N}_{self.BLOCK_K}_{self.use_prefill}{batch1}:"
            f"{self.down_path}:{self.down_output_padding_bytes}{suffix}"
        )

    @classmethod
    def from_string(cls, data: str):
        layout = (
            "<BLOCK_M>_<BLOCK_N>_<BLOCK_K>_<prefill>[_<direct>]"
            "[:<Down path>:<padding>[:<options>]]"
        )
        parts = data.split(":")
        # Configs tuned before the Down suffix existed use the default Down path.
        if len(parts) == 1:
            parts += ["default", "0"]
        if len(parts) == 3:
            parts.append("")
        fields = parts[0].split("_")
        if len(fields) == 4:
            fields.append("False")
        if len(parts) != 4 or len(fields) != 5:
            raise ValueError(
                f"Invalid gfx942 FlyDSL MoE config {data!r}: expected {layout}"
            )
        tile, down_path, padding, options = parts
        if not all(_decimal(x) for x in fields[:3] + [padding]):
            raise ValueError(
                f"Invalid gfx942 FlyDSL MoE config {data!r}: the tile sizes and "
                f"the padding are decimal integers ({layout})"
            )
        weight_nt, down_split, splitk_down, after_loads = False, 0, False, False
        for option in options.split("-") if options else ():
            if option == "nt" and not weight_nt:
                weight_nt = True
            elif option == "sk" and not splitk_down:
                splitk_down = True
            elif option == "al" and not after_loads:
                after_loads = True
            elif option[:1] == "s" and _decimal(option[1:]) and not down_split:
                if int(option[1:]) == 0:
                    raise ValueError(f"Invalid Down split {option!r} in {data!r}")
                down_split = int(option[1:])
            else:
                raise ValueError(f"Invalid config option {option!r} in {data!r}")
        block_m, block_n, block_k, use_prefill, use_batch1_algorithm = fields
        if use_prefill not in ("True", "False") or use_batch1_algorithm not in (
            "True",
            "False",
        ):
            raise ValueError(
                f"Invalid gfx942 FlyDSL MoE config {data!r}: the algorithm flags "
                f"of {tile!r} are True or False"
            )
        try:
            config = cls(
                int(block_m),
                int(block_n),
                int(block_k),
                use_prefill == "True",
                down_path,
                int(padding),
                use_batch1_algorithm=use_batch1_algorithm == "True",
                weight_nt=weight_nt,
                down_split=down_split,
                batch1_splitk_down=splitk_down,
                atomic_after_loads=after_loads,
            )
        except ValueError as error:
            # __post_init__ checks (Down path, tile and option combinations).
            raise ValueError(
                f"Invalid gfx942 FlyDSL MoE config {data!r}: {error}"
            ) from None
        # One spelling per config (option order, no empty field, no leading
        # zeros), so a kernel name names one config; a bare tile is the
        # legacy spelling of its default Down.
        canonical = config.to_string()
        if canonical != data and canonical != f"{data}:default:0":
            raise ValueError(f"Config {data!r} is not canonical; write {canonical!r}")
        return config

    def unsupported_reason(self, problem: "_Problem") -> str | None:
        if self.use_batch1_algorithm and not 2 <= problem.batch <= 8:
            return "direct decoding requires 2 to 8 tokens"
        # Batch 1 runs the batch-1 kernels for any tile; tune it only as 16_16_16.
        tile = (self.BLOCK_M, self.BLOCK_N, self.BLOCK_K)
        if not self.use_prefill and problem.batch == 1 and tile != (16, 16, 16):
            return "batch 1 uses the 16_16_16 config"
        checkpoint = problem.w1_block is not None
        if checkpoint:
            sorted_routes = self.use_prefill or (
                problem.batch > 1 and not self.use_batch1_algorithm
            )
            if sorted_routes and (problem.topk >= 128 or problem.batch >= 1 << 24):
                return "Step sorted route IDs need a 24-bit token and a nonnegative signed slot byte"
            # Include the sort's padding sentinel when bounding 32-bit buffer offsets.
            m = problem.batch + 1 if sorted_routes else 1
            route_rows = m * problem.topk + int(sorted_routes)
            if (
                max(
                    problem.gateup_dim * problem.hidden_dim,
                    problem.model_dim * problem.inter_dim,
                    m * problem.hidden_dim * (1 if self.use_prefill else 2),
                    route_rows * problem.inter_dim * 2,
                    (
                        (
                            self.BLOCK_M
                            * (2 * problem.model_dim + self.down_output_padding_bytes)
                        )
                        if self.use_prefill
                        else 0
                    ),
                )
                >= 1 << 32
            ):
                return "Step operand exceeds the gfx942 buffer byte-offset range"
            if self.weight_nt or self.down_split or self.batch1_splitk_down:
                return "nt, s<n> and sk are not Step-5 checkpoint options"
            if self.use_prefill:
                if self.down_path != "1x4_64x256":
                    return "Step-5 prefill requires the 1x4_64x256 Down path"
                if self.BLOCK_K not in (128, 256) or self.BLOCK_N not in (128, 256):
                    return "Step-5 prefill requires BLOCK_K and BLOCK_N of 128 or 256"
                if self.BLOCK_K % gcd(problem.hidden_dim, problem.w1_block):
                    return "Step-5 Gate/Up scale group must divide BLOCK_K"
            else:
                if problem.batch > 256:
                    return "Step-5 sorted decode supports at most 256 tokens"
                if problem.hidden_dim % 256 or problem.inter_dim % 64:
                    return "Step-5 decode needs whole 256-wide Gate/Up and 64-wide Down K tiles"
                if self.BLOCK_M != 16 or self.BLOCK_N not in (16, 64, 128):
                    return "Step-5 decode requires M16 and 64- or 128-wide Down tiles"
                if problem.model_dim % max(64, self.BLOCK_N):
                    return "Step-5 decode needs whole Down output tiles"
        elif problem.quant_type == "per_1x128" and self.use_prefill:
            # Block scales are folded once per 128 of K: of the sorted pipelines
            # only the prefill Gate/Up with BLOCK_K=128 (256 on the 16-row tile,
            # whose stage spans two scale blocks) and the default Down do.
            if self.BLOCK_K != (256 if self.BLOCK_M == 16 else 128):
                return (
                    "per_1x128 requires the prefill pipeline with BLOCK_K=128 "
                    "(256 with BLOCK_M=16)"
                )
            if not self.default_down:
                return "per_1x128 requires the default Down path"
            if self.BLOCK_M & (self.BLOCK_M - 1):
                return "per_1x128 requires a power-of-two BLOCK_M"
            if problem.inter_dim % 128 != 0 or problem.hidden_dim % 128 != 0:
                return "per_1x128 requires hidden_dim and inter_dim divisible by 128"
            # Gate/Up keeps its A ping-pong and one table of scale factors per
            # 128 of K (rows padded to the threads that fill it) in LDS.
            fill_split = max(1, 256 // self.BLOCK_M)
            rows = -(-(problem.hidden_dim // 128) // fill_split) * fill_split
            scale_bytes = 4 * (rows + 1) * (self.BLOCK_M + 2)
            if 2 * self.BLOCK_M * self.BLOCK_K + scale_bytes > 64 * 1024:
                return "per_1x128 Gate/Up exceeds the 64 KiB LDS capacity"
        elif (
            self.weight_nt or self.down_split or self.batch1_splitk_down
        ) and problem.quant_type != "per_1x128":
            # Measured and tested with block scales only.
            return "nt, s<n> and sk are per_1x128 options"
        if (
            not checkpoint
            and problem.quant_type == "per_1x128"
            and not self.use_prefill
        ):
            # Without the prefill pipeline only the batch-1 kernels fold them.
            if problem.batch != 1 and not self.use_batch1_algorithm:
                return (
                    "per_1x128 requires the prefill pipeline with BLOCK_K=128 "
                    "or the batch-1 kernels"
                )
            if problem.inter_dim % 128 or problem.model_dim % 128:
                return "per_1x128 block scales require dimensions divisible by 128"
            # Down keeps each route's rounded row and its partial result in LDS.
            chunks = -(-problem.inter_dim // (16 * 64)) * 64
            groups = -(-problem.inter_dim // (128 * 4)) * 4
            row = max(problem.inter_dim + 64, 2 * chunks)
            if problem.topk * (4 * groups + 2 * row + 4 * 64) > 64 * 1024:
                return "block-scaled batch-1 Down exceeds the 64 KiB LDS capacity"
            if self.batch1_splitk_down and problem.inter_dim % 256:
                return "the split-K batch-1 Down requires inter_dim divisible by 256"
            if not self.batch1_splitk_down and problem.topk > 16:
                # One 64-lane wave per route in a workgroup of at most 1024.
                return "the block-scaled batch-1 Down runs at most 16 routes"
        if self.down_path == "atomic" and problem.quant_type != "per_1x128":
            return "the atomic-output Down is tuned for per_1x128 only"
        if not self.default_down:
            if self.BLOCK_M != 64:
                return "specialized Down paths require unchanged M64 Gate/Up metadata"
            # The native tuner's empty quant_type is a shape-only probe. The
            # runtime wrapper checks actual FP8 weight and activation support.
            if not checkpoint and problem.quant_type not in ("", "ptpc", "per_tensor"):
                return "specialized Down paths require FP8 weights"
            if self.down_path == "8x1_compact":
                if problem.inter_dim not in (192, 256, 384, 512, 640):
                    return "compact Down requires inter_dim in {192,256,384,512,640}"
                if problem.model_dim < 512:
                    return "compact Down requires model_dim >= 512"
                if not 0 < problem.experts <= 2048:
                    return "compact Down requires 1 to 2048 experts"
            scale_bytes = (
                0 if checkpoint or problem.quant_type == "per_tensor" else 256 * 4
            )
            if 64 * problem.inter_dim + scale_bytes + 4 * 16 * 64 * 2 > 64 * 1024:
                return "specialized M64 Down exceeds the 64 KiB LDS capacity"
        if self.use_prefill and self.BLOCK_M == 16:
            # The 16-row prefill tile exists for FP8 weights on the default Down.
            if problem.quant_type not in ("", "ptpc", "per_tensor", "per_1x128"):
                return "M16 prefill requires FP8 weights"
            if (self.BLOCK_N, self.BLOCK_K) != (256, 256):
                return "M16 prefill requires BLOCK_N=256 and BLOCK_K=256"
            if problem.inter_dim % 256 != 0:
                return "M16 prefill requires inter_dim divisible by 256"
        elif self.use_prefill and (
            self.BLOCK_M % 32 != 0 or not 32 <= self.BLOCK_M <= 256
        ):
            return "prefill requires BLOCK_M=16 or a multiple of 32 up to 256"
        if self.use_prefill and problem.quant_type == "no":
            if self.BLOCK_K not in (64, 128):
                return "BF16 prefill requires Gate/Up BLOCK_K=64 or 128"
            if 2 * self.BLOCK_M * self.BLOCK_K * 2 > 64 * 1024:
                return "BF16 Gate/Up ping-pong exceeds the 64 KiB LDS capacity"
            if self.BLOCK_M * problem.inter_dim * 2 > 64 * 1024:
                return "BF16 default Down exceeds the 64 KiB LDS capacity"
        if (
            self.use_prefill
            and self.default_down
            and problem.quant_type != "no"
            and self.BLOCK_M * problem.inter_dim % 4096 != 0
        ):
            return "FP8 default Down requires BLOCK_M*inter_dim divisible by 4096"
        if self.use_prefill and problem.gateup_dim % self.BLOCK_N != 0:
            return (
                f"gateup_dim={problem.gateup_dim} is not divisible by "
                f"BLOCK_N={self.BLOCK_N}"
            )
        if self.use_prefill and problem.inter_dim % 64 != 0:
            return (
                f"inter_dim={problem.inter_dim} is not divisible by the "
                "down BLOCK_K=64"
            )
        if self.use_prefill and problem.hidden_dim % (2 * self.BLOCK_K) != 0:
            return (
                f"hidden_dim={problem.hidden_dim} is not divisible by "
                f"2*BLOCK_K={2 * self.BLOCK_K} for the gateup pipeline"
            )
        if self.use_prefill and problem.model_dim % 256 != 0:
            return (
                f"model_dim={problem.model_dim} is not divisible by 256; "
                "the prefill down pipeline processes paired 128-wide tiles"
            )
        if self.down_split and (problem.model_dim // 64) % (2 * self.down_split):
            return (
                f"down_split={self.down_split} needs an even count of 64-wide "
                f"Down tiles per part (model_dim={problem.model_dim})"
            )
        return None


@dataclass(frozen=True)
class _Problem:
    batch: int
    experts: int
    gateup_dim: int
    hidden_dim: int
    model_dim: int
    inter_dim: int
    topk: int
    quant_type: str
    # None selects the aligned per_1x128 pipeline.
    w1_block: int | None = None
    w2_block: int | None = None


_QUANT_TYPE_STR = {
    QuantType.No: "no",
    QuantType.per_Token: "ptpc",
    QuantType.per_Tensor: "per_tensor",
    QuantType.per_1x128: "per_1x128",
}
_BLOCK_QUANT_TYPES = (QuantType.per_1x128, QuantType.per_128x128)


# Config strings come from tuned rows, so a few hundred cover a process.
_parse_config = lru_cache(maxsize=256)(Config.from_string)


# The 16-row sorted block-scale pipeline: what dispatch runs for a call with a
# row count on a row whose block is wider.
BLOCK_SCALE_SORTED_CONFIG = "16_256_256_True:default:0"


def row_config(kernel_name: str) -> Config:
    """The Config of a tuned row's ``impl__flydsl_gfx942__<config>`` kernel
    name, for dispatch code that asks what the row's pipeline can run."""
    return _parse_config(kernel_name.rpartition("__")[2])


def runs_clamped_silu(kernel_name: str, quant_type: QuantType) -> bool:
    """Whether a tuned row's ``impl__flydsl_gfx942__<config>`` pipeline applies
    a runtime SiLU clamp (swiglu_limit): the per-token rows, and every
    block-scale (per_1x128) row: the prefill pipelines and the batch-1 / direct
    kernels (whose Gate/Up clamps the SiLU it applies to the block-scaled
    gate)."""
    if quant_type == QuantType.per_Token:
        return True
    if quant_type in _BLOCK_QUANT_TYPES:
        # Parsing checks the name is a config string.
        row_config(kernel_name)
        return True
    return False


def config_runs(
    config_string, batch, model_dim, inter_dim, experts, topk, quant_type
) -> bool:
    """Whether ``config_string`` runs a call of this shape (no exception)."""
    try:
        _plan(
            config_string,
            batch,
            (experts, 2 * inter_dim, model_dim),
            (experts, model_dim, inter_dim),
            topk,
            quant_type,
        )
    except (RuntimeError, ValueError, KeyError, AssertionError):
        return False
    return True


@lru_cache(maxsize=1024)
def _plan(
    config_string,
    batch,
    w1_shape,
    w2_shape,
    topk,
    quant_type,
    w1_block=None,
    w2_block=None,
):
    """The config and the problem of a call, parsed and checked once per shape."""
    experts, gateup_dim, hidden_dim = w1_shape
    model_dim, inter_dim = w2_shape[1], w2_shape[2]
    assert gateup_dim == 2 * inter_dim
    config = _parse_config(config_string)
    problem = _Problem(
        batch=int(batch),
        experts=experts,
        gateup_dim=gateup_dim,
        hidden_dim=hidden_dim,
        model_dim=model_dim,
        inter_dim=inter_dim,
        topk=topk,
        quant_type=_QUANT_TYPE_STR[quant_type],
        w1_block=w1_block,
        w2_block=w2_block,
    )
    unsupported_reason = config.unsupported_reason(problem)
    if unsupported_reason is not None:
        raise RuntimeError(
            f"Unsupported gfx942 FlyDSL MoE config {config_string!r}: "
            f"{unsupported_reason}"
        )
    return config, problem


def _checkpoint_scale_block(name, shape, scale_shape, scale_dtype, parts):
    _, n, k = shape
    if k % 64 or n % parts or (n // parts) % 64:
        raise ValueError(f"Step-5 {name} requires dimensions divisible by 64 per part")
    block = fp8_checkpoint_block(shape, scale_shape, parts)
    if scale_dtype == torch.float32 and block is not None:
        return block
    raise ValueError(
        f"Step-5 {name}_scale must be FP32 checkpoint block scales for {tuple(shape)}, "
        f"with {parts} separately blocked part(s) and square 128x128 or 64x64 blocks; "
        f"got {tuple(scale_shape)} {scale_dtype}"
    )


@lru_cache(maxsize=1024)
def _step_plan(
    config_string,
    hidden_shape,
    w1_shape,
    w2_shape,
    ids_shape,
    weights_shape,
    s1_shape,
    s1_dtype,
    s2_shape,
    s2_dtype,
):
    """Validate checkpoint metadata once; the launches always use the caller's scales."""
    if (
        len(w1_shape) != 3
        or len(w2_shape) != 3
        or len(hidden_shape) != 2
        or w1_shape[0] != w2_shape[0]
        or w1_shape[1] != 2 * w2_shape[2]
        or hidden_shape[1] != w1_shape[2]
        or len(ids_shape) != 2
        or ids_shape != weights_shape
        or ids_shape[0] != hidden_shape[0]
        or min(*w1_shape, *w2_shape, *ids_shape) <= 0
    ):
        raise ValueError(
            "Incompatible SwigluStep hidden, expert weight or routing shapes"
        )
    return _plan(
        config_string,
        hidden_shape[0],
        w1_shape,
        w2_shape,
        ids_shape[1],
        QuantType.per_1x128,
        _checkpoint_scale_block("w1", w1_shape, s1_shape, s1_dtype, 2),
        _checkpoint_scale_block("w2", w2_shape, s2_shape, s2_dtype, 1),
    )


@lru_cache(maxsize=256)
def _check_block_scales(w1_shape, s1_shape, s1_dtype, w2_shape, s2_shape, s2_dtype):
    """per_1x128 weights carry one fp32 scale per 128x128 block, [E, N/128,
    K/128] row-major. Checked once per set of shapes; a failure is not kept."""
    for name, shape, scale_shape, scale_dtype in (
        ("w1", w1_shape, s1_shape, s1_dtype),
        ("w2", w2_shape, s2_shape, s2_dtype),
    ):
        blocks = shape[0] * (shape[1] // 128) * (shape[2] // 128)
        if (
            scale_dtype != torch.float32
            or scale_shape.numel() != blocks
            or shape[1] % 128
            or shape[2] % 128
        ):
            raise RuntimeError(
                f"Unsupported {name}_scale for the gfx942 FlyDSL per_1x128 "
                f"backend: expected {blocks} float32 block scales, got "
                f"{tuple(scale_shape)} {scale_dtype}"
            )


def default_config(token: int) -> str:
    """Config for a token bucket with no tuned row: the batch-1 kernels at 2
    tokens, the 16-row split-K decode tiles to 16, the 128-wide ones to 256 and
    the prefill pipeline above."""
    if token == 2:
        return Config(16, 16, 16, False, use_batch1_algorithm=True).to_string()
    if token <= 16:
        return Config(16, 16, 16, False).to_string()
    if token <= 256:
        return Config(16, 128, 64, False).to_string()
    return Config(64, 128, 128, True).to_string()


def get_tune_space():
    """Whole-MoE tuning candidates, filtered by Config.unsupported_reason.

    The aligned per_1x128 options (atomic Down, nt, s<n>, sk, al) are not
    searched here; Step checkpoint prefill uses the 1x4 Down.
    """
    prefill = [(256, 128), (128, 256), (128, 128)]
    configs = [
        Config(16, 16, 16, False),
        Config(16, 16, 16, False, use_batch1_algorithm=True),
        Config(16, 128, 64, False),
    ]
    configs.extend(Config(64, block_n, block_k, True) for block_n, block_k in prefill)
    # A 32-row prefill tile halves the padded rows of sparse experts, and its
    # BF16 Down tile fits the 64 KiB LDS up to inter_dim 1024 (M64: 512). With
    # FP8 weights its Down tile needs inter_dim divisible by 128.
    configs.append(Config(32, 128, 128, True))
    configs.extend(
        Config(
            64, block_n, block_k, True, down_path=path, down_output_padding_bytes=128
        )
        for path in ("1x4_64x256", "8x1_compact")
        for block_n, block_k in prefill
    )
    return [config.to_string() for config in configs]


def _down_n_split(config: Config, problem: _Problem) -> int:
    """Workgroups that share one 16-row block of the prefill Down, each on its
    own part of the output columns (every part an even count of 64-wide tiles)."""
    if config.BLOCK_M != 16 or not config.default_down:
        return 1
    if config.down_split:
        return config.down_split
    # Short K: a block's time is its output columns, so spread them widely. A
    # long K unrolls into a workgroup that fills its CU, where 2 parts do best;
    # the block-scale Down loops over a long K with one K block in registers,
    # several workgroups fit a CU, and 128-column parts keep every CU loading.
    if problem.inter_dim <= 512:
        split = 8
    elif problem.quant_type == "per_1x128" and problem.inter_dim % 512 == 0:
        split = problem.model_dim // 128
    else:
        split = 2
    while split > 1 and (problem.model_dim // 64) % (2 * split) != 0:
        split //= 2
    return split


# Output elements from which the atomic Down needs 64-bit output offsets.
_WIDE_OUTPUT_ELEMENTS = 1 << 31


def _atomic_after_loads(config: Config) -> bool:
    """Whether the atomic Down issues a tile's atomics after the next tile's
    weight loads (so waiting on those loads does not wait on the atomics) or
    before them: always on the 16-row tile (6144x768 at 128 tokens on 304-CU
    MI300X, Down us before / after: 158 / 148), else as the config's ``al``
    option says."""
    return config.BLOCK_M == 16 or config.atomic_after_loads


def _sum_parts(config: Config, problem: _Problem) -> int:
    """Workgroups that share one token of the routing sum, each on its own
    part of the output columns."""
    if problem.quant_type != "per_1x128" or problem.model_dim % 512 != 0:
        return 1
    # One wave sums 512 columns per round of loads and waits for each round,
    # so a token's rounds run side by side: one workgroup per round.
    parts = problem.model_dim // 512
    if config.BLOCK_M == 16:
        return parts
    # The wider tiles serve more tokens. Up to 256 the launch itself is the
    # sum's time with or without the split, and past 1024 the sum is bound by
    # the memory it reads, where more workgroups only add dispatch.
    return parts if 512 <= problem.batch <= 1024 else 1


@aot_factory("moe_gfx942_gemm")
@cache
def _get_compiled_kernel(
    N,
    K,
    weight_dtype_str,
    quant_type_str,
    TOPK,
    BLOCK_TILE_SIZE_M,
    BLOCK_TILE_SIZE_N,
    stage,
    alg,
    E,
    act_quant_type_str=None,
    BLOCK_TILE_SIZE_K=None,
    activation_str="silu",
    swiglu_limit=None,
    down_path="default",
    down_output_padding_bytes=0,
    fused_down_clear=False,
    has_num_local_tokens=False,
    mul_routed_weight=False,
    fuse_quant=False,
    down_n_split=1,
    atomic_output=False,
    atomic_after_loads=False,
    weight_nt=False,
    batch1_splitk_down=False,
    wide_output_offsets=False,
    checkpoint_block=None,
):
    from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import compile_gemm

    return compile_gemm(
        N=N,
        K=K,
        weight_dtype=weight_dtype_str,
        weight_quant_type=quant_type_str,
        TOPK=TOPK,
        BLOCK_TILE_SIZE_M=BLOCK_TILE_SIZE_M,
        BLOCK_TILE_SIZE_N=BLOCK_TILE_SIZE_N,
        tile_k=BLOCK_TILE_SIZE_K,
        stage=stage,
        alg=alg,
        E=E,
        USE_ATOMIC_WRITE=True,
        act_quant_type=act_quant_type_str,
        activation=activation_str,
        swiglu_limit=swiglu_limit,
        down_path=down_path,
        down_output_padding_bytes=down_output_padding_bytes,
        fused_down_clear=fused_down_clear,
        has_num_local_tokens=has_num_local_tokens,
        mul_routed_weight=mul_routed_weight,
        fuse_quant=fuse_quant,
        down_n_split=down_n_split,
        atomic_output=atomic_output,
        atomic_after_loads=atomic_after_loads,
        weight_nt=weight_nt,
        batch1_splitk_down=batch1_splitk_down,
        wide_output_offsets=wide_output_offsets,
        checkpoint_block=checkpoint_block,
    )


# Kernel activation names; any other activation is unsupported.
_ACTIVATION_STR = {
    ActivationType.Silu: "silu",
    ActivationType.Swiglu: "swiglu",
    ActivationType.Gelu: "gelu",
    ActivationType.SwigluStep: "swiglustep",
}


@cache
def _ones(size, device):
    ones = torch.ones(size, dtype=torch.float32, device=device)
    # Kept for every stream: wait for the fill once, so another stream (two
    # micro-batches on two streams) never reads it before it lands.
    torch.cuda.current_stream(device).synchronize()
    return ones


def _unit_weights(weights: torch.Tensor):
    """Ones in place of ``weights`` for the Down kernels: with doweight_stage1
    Gate/Up has applied the routing weights. The buffers have power-of-two
    sizes and are never freed, so a captured graph's address stays valid."""
    size = max(4096, 1 << (weights.numel() - 1).bit_length())
    if env.compile.compile_only or torch.cuda.is_current_stream_capturing():
        # A fill issued while capturing runs only when the graph replays, so a
        # buffer first built here would reach eager calls unfilled. The graph
        # gets its own, filled on every replay. Under COMPILE_ONLY the buffer
        # may be an AOT dry run's fake tensor, which has no memory: it is
        # neither kept nor taken from the kept ones.
        return torch.ones(size, dtype=torch.float32, device=weights.device)
    return _ones(size, weights.device)


def _quant_per_tensor(
    x, scale=None, quant_dtype=torch.float8_e4m3fn, num_rows=None, stream=None
):
    assert scale is None

    # [0]: the scale, which the quant kernel writes; [1:]: the absmax partials.
    amax = torch.empty(1 + absmax_workgroups(x), dtype=torch.float32, device=x.device)
    xq = torch.empty_like(x, dtype=quant_dtype)
    if num_rows is None:
        flydsl_absmax()(x, amax, stream)
    else:
        # Rows at and past num_rows (CUDA-graph padding) hold stale values.
        valid = torch.arange(x.shape[0], device=x.device)[:, None] < num_rows
        amax[1:] = torch.where(valid, x.abs(), 0).amax()
    flydsl_quant_per_tensor(quant_dtype)(x, amax, xq, stream)
    return xq, amax[:1]


def _device_sort_workspace_bytes(batch, experts, topk, device_index):
    return aiter.moe_sorting_opus_get_workspace_size(
        batch, experts, topk, 0, device_index
    )


_kept_sort_workspace_bytes = lru_cache(maxsize=4096)(_device_sort_workspace_bytes)


def _sort_workspace_bytes(batch, experts, topk, device_index):
    """The Opus sort's workspace size for the device, asked once per shape.
    An AOT dry run answers this query itself (it launches no sort), so under
    COMPILE_ONLY the size is neither kept nor read from what a real call kept:
    a kept dry-run answer would leave a real sort without its workspace."""
    if env.compile.compile_only:
        return _device_sort_workspace_bytes(batch, experts, topk, device_index)
    return _kept_sort_workspace_bytes(batch, experts, topk, device_index)


def _sort_block_scale(
    topk_ids, topk_weight, problem, block_m, num_local_tokens, moe_buf=None
):
    """``moe_sorting(..., accumulate=False, output_aux=AUX_SORT_OPUS)`` for a
    row block other than 16, where that call always takes the Opus sort with
    its own kernel choice: the same buffers and the same sort launch, with the
    workspace size asked once per shape. A ``moe_buf`` is zeroed by the sort
    (``accumulate=True``) for a Down that adds into it."""
    device = topk_ids.device
    rows = problem.batch * problem.topk
    blocks = (rows + problem.experts * block_m - problem.topk + block_m - 1) // block_m
    sorted_ids = torch.empty(blocks * block_m, dtype=torch.int32, device=device)
    sorted_weights = torch.empty(blocks * block_m, dtype=torch.float32, device=device)
    sorted_expert_ids = torch.empty(blocks, dtype=torch.int32, device=device)
    num_valid_ids = torch.empty(2, dtype=torch.int32, device=device)
    route_rows = torch.empty(blocks * block_m, dtype=torch.int32, device=device)
    loc_ids = torch.empty(rows, dtype=torch.int32, device=device)
    workspace_bytes = _sort_workspace_bytes(
        problem.batch, problem.experts, problem.topk, topk_ids.get_device()
    )
    aiter.moe_sorting_opus_fwd(
        topk_ids,
        topk_weight,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        # Without one there is no output buffer to clear: sorted_sum writes
        # every output row.
        (
            moe_buf
            if moe_buf is not None
            else torch.empty((0, 0), dtype=torch.bfloat16, device=device)
        ),
        problem.experts,
        block_m,
        None,
        num_local_tokens,
        (
            torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
            if workspace_bytes > 0
            else None
        ),
        0,
        None,
        route_rows,
        loc_ids,
    )
    return sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, loc_ids


def _quant_block_scale(
    x, scale=None, quant_dtype=None, num_rows=None, num_rows_factor=1, group_size=128
):
    """``get_hip_quant(QuantType.per_1x128)(x, quant_dtype=...)``: the same
    quant kernel, one fp32 scale per K group (normally 128), launched without
    the routed ``per_group_quant`` entry around it. With ``num_rows`` (a
    device Int32 count) only the first ``num_rows * num_rows_factor`` rows of
    ``x`` are read and written; the others keep what the allocation held."""
    assert scale is None
    xq = torch.empty(x.shape, dtype=quant_dtype, device=x.device)
    scale = torch.empty(
        (*x.shape[:-1], x.shape[-1] // group_size), dtype=torch.float32, device=x.device
    )
    if num_rows is None:
        aiter.dynamic_per_token_scaled_quant(xq, x.view(-1, group_size), scale)
    else:
        # The kernel counts rows of ``xq``, not of the group-wide view.
        aiter.dynamic_per_token_scaled_quant(
            xq,
            x.view(-1, group_size),
            scale,
            num_rows=num_rows,
            num_rows_factor=num_rows_factor,
        )
    return xq, scale


def _gateup_output(hidden_states: torch.Tensor, problem: _Problem):
    return torch.empty(
        [problem.batch, problem.topk, problem.inter_dim],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )


def _fused_gateup_output(hidden_states: torch.Tensor, problem: _Problem):
    """Output of a Gate/Up that quantizes for the Down: the FP8 values
    [batch * topk, inter_dim], then one Float32 scale per 128 of them."""
    route_rows = problem.batch * problem.topk
    return torch.empty(
        route_rows * problem.inter_dim // 4 + route_rows * (problem.inter_dim // 128),
        dtype=torch.float32,
        device=hidden_states.device,
    )


def _run_prefill(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_type: QuantType,
    w1_scale: Any,
    w2_scale: Any,
    expert_mask: Any,
    num_local_tokens: Any,
    moe_sorting_dispatch_policy: int,
    config: Config,
    problem: _Problem,
    activation_str: str,
    swiglu_limit: float | None,
    doweight_stage1: bool = False,
):
    # The atomic Down adds every route into the output, which the sort
    # zeroes, as CK's stage 2 does; otherwise sorted_sum writes every row.
    atomic_output = config.down_path == "atomic"
    # The sort zeroes only the rows below num_local_tokens; the other configs
    # write zeros past it, so with a count the atomic Down's output starts
    # zeroed (one memset, only on the count path).
    zero_padding = atomic_output and num_local_tokens is not None
    cur_out = (torch.zeros if zero_padding else torch.empty)(
        [problem.batch, problem.model_dim],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    # Opus also returns each route's sorted row; merged repeated expert IDs get -1.
    if quant_type == QuantType.per_1x128 and config.BLOCK_M != 16:
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            loc_ids,
        ) = _sort_block_scale(
            topk_ids,
            topk_weight,
            problem,
            config.BLOCK_M,
            num_local_tokens,
            cur_out if atomic_output else None,
        )
    else:
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            _,
            loc_ids,
        ) = moe_sorting(
            topk_ids,
            topk_weight,
            problem.experts,
            problem.model_dim,
            hidden_states.dtype,
            config.BLOCK_M,
            expert_mask,
            num_local_tokens,
            moe_sorting_dispatch_policy,
            # sorted_sum writes every output row, so only the atomic Down
            # needs the sort to clear the output.
            accumulate=atomic_output,
            output_aux=AUX_SORT_OPUS,
            output=cur_out if atomic_output else None,
        )
        if atomic_output:
            # The sort zeroed the buffer it returns, which may not be ours.
            if zero_padding and moe_buf is not cur_out:
                padding_rows = (
                    torch.arange(problem.batch, device=moe_buf.device)[:, None]
                    >= num_local_tokens
                )
                moe_buf.masked_fill_(padding_rows, 0)
            cur_out = moe_buf
    weight_dtype_str = "bf16" if w1.dtype == torch.bfloat16 else "fp8"
    act_quant_type_str = problem.quant_type
    stream = current_stream_arg()
    # The block-scale pipeline's work follows the count: the two quant kernels
    # and the routing sum read it on the device and skip the rows past it.
    block_count = None
    if quant_type == QuantType.per_1x128:
        quant_func = _quant_block_scale
        if num_local_tokens is not None:
            block_count = (
                num_local_tokens
                if num_local_tokens.dtype == torch.int32
                else num_local_tokens.to(torch.int32)
            )
    elif quant_type == QuantType.per_Token:
        quant_func = aiter.get_hip_quant(quant_type)
    else:
        quant_func = partial(_quant_per_tensor, stream=stream)

    down_quant = quant_func
    if problem.w1_block is not None:
        quant_func = partial(
            _quant_block_scale, group_size=gcd(problem.hidden_dim, problem.w1_block)
        )
        down_quant = partial(
            _quant_block_scale, group_size=gcd(problem.inter_dim, problem.w2_block)
        )

    if weight_dtype_str == "fp8":
        gateup_in, a_scale = quant_func(
            hidden_states,
            scale=None,
            quant_dtype=w1.dtype,
            # Per-token scales are row-local; a per-tensor one must skip padding.
            num_rows=(
                num_local_tokens if quant_type == QuantType.per_Tensor else block_count
            ),
        )
        a_scale = a_scale.to(torch.float32).contiguous()
    else:
        # The BF16 kernels read no activation scale either.
        gateup_in = hidden_states
        a_scale = w1_scale

    # The 16-row block-scale Gate/Up quantizes its own output for the Down.
    fuse_quant = quant_type == QuantType.per_1x128 and config.BLOCK_M == 16
    if fuse_quant:
        route_rows = problem.batch * problem.topk
        quant_bytes = route_rows * problem.inter_dim
        gemm1_out = _fused_gateup_output(hidden_states, problem)
    else:
        gemm1_out = _gateup_output(hidden_states, problem)
    if quant_type == QuantType.per_Tensor:
        # Gate/Up skips routes sorting drops, but the Down absmax reads every row.
        gemm1_out.zero_()
    gateup_kernel = _get_compiled_kernel.lazy(
        N=problem.gateup_dim,
        K=problem.hidden_dim,
        weight_dtype_str=weight_dtype_str,
        quant_type_str=problem.quant_type,
        TOPK=problem.topk,
        BLOCK_TILE_SIZE_M=config.BLOCK_M,
        BLOCK_TILE_SIZE_N=config.BLOCK_N,
        BLOCK_TILE_SIZE_K=config.BLOCK_K,
        stage="gateup",
        alg="prefill_1x4",
        E=problem.experts,
        act_quant_type_str=act_quant_type_str,
        activation_str=activation_str,
        swiglu_limit=swiglu_limit,
        mul_routed_weight=doweight_stage1,
        fuse_quant=fuse_quant,
        weight_nt=config.weight_nt,
        checkpoint_block=problem.w1_block,
    )
    task_num = int(sorted_expert_ids.shape[0])
    launch_compiled(
        gateup_kernel,
        stream,
        gateup_in,
        w1,
        gemm1_out,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        w1_scale,
        a_scale,
        problem.batch,
        task_num,
    )

    if fuse_quant:
        down_in = gemm1_out[: quant_bytes // 4].view(w2.dtype)
        down_in = down_in.view(route_rows, problem.inter_dim)
        down_in_scale = gemm1_out[quant_bytes // 4 :]
    elif block_count is not None:
        # Gate/Up wrote the routes of the rows below the count only.
        down_in, down_in_scale = down_quant(
            gemm1_out.view(problem.batch * problem.topk, -1),
            quant_dtype=w2.dtype,
            num_rows=block_count,
            num_rows_factor=problem.topk,
        )
    elif weight_dtype_str == "fp8":
        down_in, down_in_scale = down_quant(
            gemm1_out.view(problem.batch * problem.topk, -1),
            scale=None,
            quant_dtype=w2.dtype,
            # Sorting pads each expert with a route that writes past the count.
            num_rows=(
                num_local_tokens * problem.topk
                if quant_type == QuantType.per_Tensor and num_local_tokens is not None
                else None
            ),
        )
    else:
        down_in = gemm1_out
        down_in_scale = w2_scale

    output_row_size = (
        problem.model_dim
        + config.down_output_padding_bytes // hidden_states.element_size()
    )
    gemm2_out = (
        cur_out
        if atomic_output
        else torch.empty(
            [sorted_expert_ids.shape[0] * config.BLOCK_M, output_row_size],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
    )
    down_kernel = _get_compiled_kernel.lazy(
        N=problem.model_dim,
        K=problem.inter_dim,
        weight_dtype_str=weight_dtype_str,
        quant_type_str=problem.quant_type,
        TOPK=problem.topk,
        BLOCK_TILE_SIZE_M=config.BLOCK_M,
        BLOCK_TILE_SIZE_N=128,
        stage="down",
        alg="prefill_1x4",
        E=problem.experts,
        act_quant_type_str=act_quant_type_str,
        down_path="default" if atomic_output else config.down_path,
        down_output_padding_bytes=config.down_output_padding_bytes,
        down_n_split=_down_n_split(config, problem),
        atomic_output=atomic_output,
        atomic_after_loads=atomic_output and _atomic_after_loads(config),
        weight_nt=config.weight_nt,
        # 64-bit output offsets only where 32-bit ones would wrap: they cost
        # the atomic Down registers (and ~1-3% time on the tuned rows).
        wide_output_offsets=atomic_output
        and problem.batch * problem.model_dim >= _WIDE_OUTPUT_ELEMENTS,
        checkpoint_block=problem.w2_block,
    )
    down_args = (
        down_in,
        w2,
        gemm2_out,
        sorted_ids,
        _unit_weights(sorted_weights) if doweight_stage1 else sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        w2_scale,
        down_in_scale,
        problem.batch,
        task_num,
    )
    if config.down_path == "8x1_compact":
        from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8.gemm2_8x1_compact import (
            allocate_task_buffers,
        )

        # The split policy and its buffer capacities must use the same CU count.
        cu_count = get_cu_num()
        full_tasks, tail_tasks, counts = allocate_task_buffers(
            sorted_expert_ids, problem.experts, cu_count
        )
        launch_compiled(
            down_kernel,
            stream,
            *down_args,
            full_tasks,
            tail_tasks,
            counts,
            full_tasks.shape[0],
            tail_tasks.shape[0],
            cu_count,
        )
    else:
        launch_compiled(down_kernel, stream, *down_args)

    if atomic_output:
        return cur_out
    sorted_sum(
        problem.topk,
        problem.model_dim,
        config.down_output_padding_bytes,
        _sum_parts(config, problem),
        block_count is not None,
    )(loc_ids, gemm2_out, cur_out, problem.batch, stream, block_count)
    return cur_out


def _run_batch1(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: Any,
    w2_scale: Any,
    config: Config,
    problem: _Problem,
    activation_str: str,
    swiglu_limit: float | None,
    num_local_tokens: torch.Tensor | None = None,
    doweight_stage1: bool = False,
):
    # No sort reads the count here: both kernels take it and skip the rows at
    # and past it, as they skip caller-marked (-1) pad rows.
    has_num_local_tokens = num_local_tokens is not None
    if has_num_local_tokens and num_local_tokens.dtype != torch.int32:
        num_local_tokens = num_local_tokens.to(torch.int32)
    # Without a count the kernels never read this slot.
    count_arg = num_local_tokens if has_num_local_tokens else topk_ids
    gemm1_out = _gateup_output(hidden_states, problem)
    # Gate/Up zeroes the output itself when the output row matches its input row,
    # unless it takes the routing weights in that argument (doweight_stage1).
    fused_down_clear = problem.model_dim == problem.hidden_dim and not doweight_stage1
    allocate_output = torch.empty if fused_down_clear else torch.zeros
    # sk: the block-scaled Down adds the routes into the output with atomics.
    splitk_down = config.batch1_splitk_down
    checkpoint = problem.w1_block is not None
    if problem.quant_type == "per_1x128" and not checkpoint and not splitk_down:
        # The aligned block-scaled Down stores every output row. The Step-5
        # BF16 decode Down, like the other batch-1 kernels, adds into it.
        fused_down_clear = False
        allocate_output = torch.empty
    cur_out = allocate_output(
        [problem.batch, problem.model_dim],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    route_count = problem.batch * problem.topk
    weight_dtype_str = "bf16" if w1.dtype == torch.bfloat16 else "fp8"
    # The block-scaled kernels compare each id with the expert count and skip
    # a route at or past it, as the sorted paths' moe_sorting drops it.
    experts = problem.experts if problem.quant_type == "per_1x128" else None
    gateup_kernel = _get_compiled_kernel.lazy(
        N=problem.gateup_dim,
        K=problem.hidden_dim,
        weight_dtype_str=weight_dtype_str,
        quant_type_str=problem.quant_type,
        TOPK=problem.topk,
        BLOCK_TILE_SIZE_M=16,
        BLOCK_TILE_SIZE_N=32,
        stage="gateup",
        alg="batch1",
        E=experts,
        activation_str=activation_str,
        swiglu_limit=swiglu_limit,
        fused_down_clear=fused_down_clear,
        has_num_local_tokens=has_num_local_tokens,
        mul_routed_weight=doweight_stage1,
        weight_nt=config.weight_nt,
        checkpoint_block=problem.w1_block,
    )
    stream = current_stream_arg()
    launch_compiled(
        gateup_kernel,
        stream,
        hidden_states,
        w1,
        gemm1_out,
        topk_ids,
        topk_weight if doweight_stage1 else cur_out,
        w1_scale,
        count_arg,
        route_count,
    )

    down_kernel = _get_compiled_kernel.lazy(
        N=problem.model_dim,
        K=problem.inter_dim,
        weight_dtype_str=weight_dtype_str,
        quant_type_str=problem.quant_type,
        TOPK=problem.topk,
        BLOCK_TILE_SIZE_M=16,
        BLOCK_TILE_SIZE_N=64,
        stage="down",
        alg="batch1",
        E=experts,
        has_num_local_tokens=has_num_local_tokens,
        batch1_splitk_down=splitk_down,
        # The one-wave-per-route Down keeps the default policy.
        weight_nt=config.weight_nt and splitk_down,
        checkpoint_block=problem.w2_block,
    )
    launch_compiled(
        down_kernel,
        stream,
        gemm1_out,
        w2,
        cur_out,
        topk_ids,
        _unit_weights(topk_weight) if doweight_stage1 else topk_weight,
        w2_scale,
        count_arg,
        route_count,
    )
    return cur_out


def _run_decode(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: Any,
    w2_scale: Any,
    expert_mask: Any,
    num_local_tokens: Any,
    moe_sorting_dispatch_policy: int,
    config: Config,
    problem: _Problem,
    activation_str: str,
    swiglu_limit: float | None,
    doweight_stage1: bool = False,
):
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, cur_out = moe_sorting(
        topk_ids,
        topk_weight,
        problem.experts,
        problem.model_dim,
        hidden_states.dtype,
        config.BLOCK_M,
        expert_mask,
        num_local_tokens,
        moe_sorting_dispatch_policy,
    )
    grid = int(sorted_expert_ids.shape[0])
    if problem.batch * problem.topk <= problem.experts:
        grid = problem.batch * problem.topk

    block_n = 64 if config.BLOCK_N == 16 else config.BLOCK_N
    gemm1_out = _gateup_output(hidden_states, problem)
    weight_dtype_str = "bf16" if w1.dtype == torch.bfloat16 else "fp8"
    gateup_kernel = _get_compiled_kernel.lazy(
        N=problem.gateup_dim,
        K=problem.hidden_dim,
        weight_dtype_str=weight_dtype_str,
        quant_type_str=problem.quant_type,
        TOPK=problem.topk,
        BLOCK_TILE_SIZE_M=config.BLOCK_M,
        BLOCK_TILE_SIZE_N=block_n,
        stage="gateup",
        alg="splitk",
        E=problem.experts,
        activation_str=activation_str,
        swiglu_limit=swiglu_limit,
        mul_routed_weight=doweight_stage1,
        checkpoint_block=problem.w1_block,
    )
    stream = current_stream_arg()
    launch_compiled(
        gateup_kernel,
        stream,
        hidden_states,
        w1,
        gemm1_out,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        w1_scale,
        problem.batch,
        grid,
    )

    down_kernel = _get_compiled_kernel.lazy(
        N=problem.model_dim,
        K=problem.inter_dim,
        weight_dtype_str=weight_dtype_str,
        quant_type_str=problem.quant_type,
        TOPK=problem.topk,
        BLOCK_TILE_SIZE_M=config.BLOCK_M,
        BLOCK_TILE_SIZE_N=block_n,
        stage="down",
        alg="splitk",
        E=problem.experts,
        checkpoint_block=problem.w2_block,
    )
    launch_compiled(
        down_kernel,
        stream,
        gemm1_out,
        w2,
        cur_out,
        sorted_ids,
        _unit_weights(sorted_weights) if doweight_stage1 else sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        w2_scale,
        problem.batch,
        grid,
    )
    return cur_out


def _kernel_swiglu_limit(activation_str: str, swiglu_limit):
    """The swiglu_limit compile key: one value per kernel the call runs.

    SiLU clamps only at a finite positive bound, so 0 (vLLM's "no limit"), inf
    and None all run the unclamped kernel, the one AOT prebuilds (None).
    SwiGLU clamps at 7 for None and 0, and only inf turns its clamp off, so
    only 0 folds into None there. SwigluStep requires a finite positive limit.
    GELU takes no limit. Values come back as floats so equal limits share a
    key; a negative or NaN SiLU limit raises.
    """
    if activation_str == "swiglustep":
        return require_swiglustep_limit(swiglu_limit)
    if activation_str == "gelu" or swiglu_limit is None:
        return None
    if activation_str == "swiglu":
        return float(swiglu_limit) if swiglu_limit else None
    from aiter.ops.moe_limits import normalize_swiglu_limit

    return normalize_swiglu_limit(swiglu_limit)


def run_flydsl_moe_gfx942(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: ActivationType,
    quant_type: QuantType,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    expert_mask: Any,
    num_local_tokens: Any,
    moe_sorting_dispatch_policy: int,
    config_string: str,
    swiglu_limit: float | None = None,
    doweight_stage1: bool = False,
) -> torch.Tensor:
    """Run the two-stage MoE with preshuffled weights.

    SwigluStep reads FP32 checkpoint scales in place. For a block width b
    (128, or 64 for a refined TP shard), w1 has two separately blocked halves:
    [E, 2 * ceil(inter_dim / b), ceil(hidden_dim / b)]. Down scales are
    [E, ceil(model_dim / b), ceil(inter_dim / b)]. Only prefill quantizes the
    activations; Step-5 batch-1/direct and sorted split-K read BF16.
    Top-k expert IDs for live routes of a token must be distinct.
    """
    # doweight_stage1: Gate/Up scales each route's gate and up by its routing
    # weight before the activation, as the CK stage 1 does, and Down applies none.
    # num_local_tokens: rows at and past it (CUDA-graph padding) run no route
    # and their output rows are unspecified, as in fused_moe. The sorted paths
    # hand it to moe_sorting; the batch-1 kernels read it themselves.
    if num_local_tokens is not None and not (
        isinstance(num_local_tokens, torch.Tensor) and num_local_tokens.is_cuda
    ):
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend takes num_local_tokens as a CUDA tensor"
        )
    if not (
        hidden_states.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
        and topk_weight.is_contiguous()
        and topk_ids.is_contiguous()
        and (w1_scale is None or w1_scale.is_contiguous())
        and (w2_scale is None or w2_scale.is_contiguous())
    ):
        name = next(
            name
            for name, tensor in (
                ("hidden_states", hidden_states),
                ("w1", w1),
                ("w2", w2),
                ("topk_weight", topk_weight),
                ("topk_ids", topk_ids),
                ("w1_scale", w1_scale),
                ("w2_scale", w2_scale),
            )
            if tensor is not None and not tensor.is_contiguous()
        )
        raise NotImplementedError(
            f"gfx942 FlyDSL whole-graph backend requires contiguous {name}"
        )
    if quant_type == QuantType.per_128x128:
        quant_type = QuantType.per_1x128
    is_bf16 = (
        w1.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and quant_type == QuantType.No
    )
    is_fp8 = not is_bf16 and (
        w1.dtype == torch.float8_e4m3fnuz
        and w2.dtype == torch.float8_e4m3fnuz
        and quant_type
        in (QuantType.per_Token, QuantType.per_Tensor, QuantType.per_1x128)
    )
    activation_str = _ACTIVATION_STR.get(activation)
    if (
        hidden_states.dtype != torch.bfloat16
        or expert_mask is not None
        or activation_str is None
        or not (is_bf16 or is_fp8)
    ):
        raise RuntimeError("Unsupported input for the gfx942 FlyDSL MoE backend")
    if is_fp8 and (w1_scale is None or w2_scale is None):
        raise ValueError("FP8 weights require both w1_scale and w2_scale")
    if is_bf16:
        if w1_scale is not None or w2_scale is not None:
            raise NotImplementedError("BF16 weights do not support weight scales")
        # The BF16 kernels never read the weight scales.
        w1_scale = w2_scale = UNREAD_SCALE

    # Every path reads int32 expert ids and FP32 routing weights.
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if topk_weight.dtype != torch.float32:
        topk_weight = topk_weight.float()
    swiglu_limit = _kernel_swiglu_limit(activation_str, swiglu_limit)
    if activation_str == "swiglustep":
        if quant_type != QuantType.per_1x128:
            raise ValueError("SwigluStep requires block-scaled FP8 weights")
        if doweight_stage1:
            raise NotImplementedError("SwigluStep applies routing weights in Down")
        device = hidden_states.device
        if device.type != "cuda" or any(
            t.device != device
            for t in (w1, w2, w1_scale, w2_scale, topk_ids, topk_weight)
        ):
            raise ValueError("SwigluStep inputs and scales must all be on the same GPU")
        if any(
            getattr(w, "aiter_shuffle_layout", None) not in (None, (16, 16))
            or getattr(w, "aiter_shuffle_is_guinterleave", False)
            or getattr(w, "gate_up_interleave", False)
            for w in (w1, w2)
        ):
            raise ValueError(
                "SwigluStep requires separated (16, 16) preshuffled weights"
            )
        if num_local_tokens is not None:
            if (
                num_local_tokens.device != device
                or num_local_tokens.numel() != 1
                or num_local_tokens.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError(
                    "num_local_tokens must be one int32 or int64 value on the input GPU"
                )
            num_local_tokens = num_local_tokens.clamp(0, hidden_states.shape[0]).to(
                torch.int32
            )
        config, problem = _step_plan(
            config_string,
            hidden_states.shape,
            w1.shape,
            w2.shape,
            topk_ids.shape,
            topk_weight.shape,
            w1_scale.shape,
            w1_scale.dtype,
            w2_scale.shape,
            w2_scale.dtype,
        )
    else:
        config, problem = _plan(
            config_string,
            hidden_states.shape[0],
            w1.shape,
            w2.shape,
            topk_ids.shape[1],
            quant_type,
        )
    if quant_type == QuantType.per_1x128 and problem.w1_block is None:
        _check_block_scales(
            w1.shape,
            w1_scale.shape,
            w1_scale.dtype,
            w2.shape,
            w2_scale.shape,
            w2_scale.dtype,
        )
        if not config.use_prefill and activation_str == "swiglu":
            # The block-scaled batch-1 kernels have no SwiGLU; their SiLU clamps.
            raise RuntimeError("Unsupported input for the gfx942 FlyDSL MoE backend")
    if config.use_prefill:
        return _run_prefill(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            quant_type,
            w1_scale,
            w2_scale,
            expert_mask,
            num_local_tokens,
            moe_sorting_dispatch_policy,
            config,
            problem,
            activation_str,
            swiglu_limit,
            doweight_stage1,
        )
    if problem.batch == 1 or config.use_batch1_algorithm:
        return _run_batch1(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            w1_scale,
            w2_scale,
            config,
            problem,
            activation_str,
            swiglu_limit,
            num_local_tokens,
            doweight_stage1,
        )
    if 2 <= problem.batch <= 256:
        return _run_decode(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            w1_scale,
            w2_scale,
            expert_mask,
            num_local_tokens,
            moe_sorting_dispatch_policy,
            config,
            problem,
            activation_str,
            swiglu_limit,
            doweight_stage1,
        )
    raise RuntimeError(f"Unsupported batch-size {problem.batch}")


def run_flydsl_moe_gfx942_impl(
    request: FusedMoeRequest,
    config_string: str,
) -> torch.Tensor:
    config = _parse_config(config_string)
    if not (
        getattr(request.w1, "is_shuffled", False)
        and getattr(request.w2, "is_shuffled", False)
    ):
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend requires preshuffled weights"
        )
    if request.bias1 is not None or request.bias2 is not None:
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend does not support per-expert bias"
        )
    if request.a1_scale is not None or request.a2_scale is not None:
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend does not support prequantized activations"
        )
    if request.hidden_pad or request.intermediate_pad:
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend does not support hidden/intermediate padding"
        )
    if request.gate_mode not in (None, "separated"):
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend only supports separated gate weights"
        )
    if request.dtype not in (None, request.hidden_states.dtype):
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend does not support output dtype conversion"
        )
    # The row block of a block-scale (per_1x128) config is internal: the
    # batch-1 kernels run one token row per workgroup and have none, and the
    # sorted pipeline sizes its own sort, both kernels and the routing sum from
    # the config and reads no caller buffer laid out by it. A caller's
    # block_size_M (the block_m such a row had on CK) therefore changes nothing.
    internal_row_block = request.quant_type in _BLOCK_QUANT_TYPES
    if request.block_size_m not in (None, config.BLOCK_M) and not internal_row_block:
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend does not support overriding block_size_m"
        )
    if request.ksplit != 0:
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend does not support split-K"
        )
    quant_dtype = (
        torch.bfloat16 if request.w1.dtype == torch.bfloat16 else torch.float8_e4m3fnuz
    )
    if request.q_dtype_a not in (None, quant_dtype):
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph activation dtype must match the weight mode"
        )
    if request.q_dtype_w not in (None, quant_dtype):
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph weight dtype must match the weight mode"
        )
    return run_flydsl_moe_gfx942(
        request.hidden_states,
        request.w1,
        request.w2,
        request.topk_weight,
        request.topk_ids,
        request.activation,
        request.quant_type,
        request.w1_scale,
        request.w2_scale,
        request.expert_mask,
        request.num_local_tokens,
        request.moe_sorting_dispatch_policy,
        config_string,
        request.swiglu_limit,
        bool(request.doweight_stage1),
    )
