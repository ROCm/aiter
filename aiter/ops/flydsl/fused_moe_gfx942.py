# SPDX-License-Identifier: MIT
# Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from typing import Any

import torch

import aiter
from aiter import ActivationType, QuantType
from aiter.fused_moe import AUX_SORT_OPUS, moe_sorting
from aiter.fused_moe_registry import FusedMoeRequest
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import (
    absmax_workgroups,
    flydsl_absmax,
    flydsl_quant_per_tensor,
    sorted_sum,
)
from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8.common import (
    UNREAD_SCALE,
    launcher_for,
)
from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg


@dataclass
class Config:
    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    use_prefill: bool
    down_path: str = "default"
    down_output_padding_bytes: int = 0
    use_batch1_algorithm: bool = False
    # gfx950 weight streaming, tuned per row (fourth field of the config
    # string, e.g. "ds56_ntg_ntd"): workgroups per row block of the prefill
    # Down (0 = the tile's own rule), and non-temporal weight loads in the
    # prefill Gate/Up and Down for rows that read each weight tile once.
    down_split: int = 0
    nt_gateup: bool = False
    nt_down: bool = False
    # gfx950, block-scale prefill rows ("as"): the Down adds each route into
    # the output with packed BF16 atomics, as the CK Down does; the sort clears
    # the output and no routing sum is launched.
    atomic_sum: bool = False
    # "gx": the 16-row Gate/Up launches with the row block on the grid's x
    # axis, the axis workgroups are dispatched along first. For rows whose
    # live row blocks slightly outnumber the CUs and read each weight tile once.
    gateup_block_major: bool = False
    # "dx": the same for the workgroups of a split Down (ds): every row block
    # starts its first part before any block starts its second.
    down_block_major: bool = False

    def __post_init__(self):
        if self.down_split < 0:
            raise ValueError("The Down split must be positive")
        if self.has_stream_options and not self.use_prefill:
            raise ValueError("Weight streaming options require prefill")
        if self.down_path not in ("default", "1x4_64x256", "8x1_compact"):
            raise ValueError(f"Unsupported Down path: {self.down_path}")
        if self.down_output_padding_bytes not in (0, 32, 64, 128):
            raise ValueError("Down output padding must be 0, 32, 64 or 128 bytes")
        if self.down_path == "default" and self.down_output_padding_bytes != 0:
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

    @property
    def has_stream_options(self):
        return bool(
            self.down_split
            or self.nt_gateup
            or self.nt_down
            or self.atomic_sum
            or self.gateup_block_major
            or self.down_block_major
        )

    def to_string(self):
        # Only direct decoding adds the fifth tile field, so existing strings are unchanged.
        batch1 = "_True" if self.use_batch1_algorithm else ""
        # Likewise only a row tuned for weight streaming adds the fourth field.
        stream = [f"ds{self.down_split}"] if self.down_split else []
        stream += ["ntg"] if self.nt_gateup else []
        stream += ["ntd"] if self.nt_down else []
        stream += ["as"] if self.atomic_sum else []
        stream += ["gx"] if self.gateup_block_major else []
        stream += ["dx"] if self.down_block_major else []
        return (
            f"{self.BLOCK_M}_{self.BLOCK_N}_{self.BLOCK_K}_{self.use_prefill}{batch1}:"
            f"{self.down_path}:{self.down_output_padding_bytes}"
            + (":" + "_".join(stream) if stream else "")
        )

    @classmethod
    def from_string(cls, data: str):
        parts = data.split(":")
        # Configs tuned before the Down suffix existed use the default Down path.
        if len(parts) == 1:
            parts += ["default", "0"]
        stream = {}
        if len(parts) == 4:
            for option in parts.pop().split("_"):
                if option in ("ntg", "ntd", "as", "gx", "dx") and option not in stream:
                    stream[option] = True
                elif (
                    option.startswith("ds")
                    and option[2:].isdecimal()
                    and int(option[2:]) > 0
                    and "ds" not in stream
                ):
                    stream["ds"] = int(option[2:])
                else:
                    raise ValueError(f"Invalid weight streaming options: {data}")
        tile, down_path, padding = parts
        fields = tile.split("_")
        if len(fields) == 4:
            fields.append("False")
        block_m, block_n, block_k, use_prefill, use_batch1_algorithm = fields
        if use_prefill not in ("True", "False") or use_batch1_algorithm not in (
            "True",
            "False",
        ):
            raise ValueError(f"Invalid algorithm flags: {tile}")
        return cls(
            int(block_m),
            int(block_n),
            int(block_k),
            use_prefill == "True",
            down_path,
            int(padding),
            use_batch1_algorithm=use_batch1_algorithm == "True",
            down_split=stream.get("ds", 0),
            nt_gateup=stream.get("ntg", False),
            nt_down=stream.get("ntd", False),
            atomic_sum=stream.get("as", False),
            gateup_block_major=stream.get("gx", False),
            down_block_major=stream.get("dx", False),
        )

    def _m16_odd_blocks(self, problem: "_Problem") -> bool:
        """gfx950 only: the 16-row block-scale prefill tile on an inter_dim of
        an odd count of 128-wide scale blocks (128, 384, 640). Its Down loads
        the 2 KiB that 4 KiB rounds leave of the 16 activation rows in a tail
        round; Gate/Up and its fused quant work per 128 columns already."""
        return (
            self.use_prefill
            and self.BLOCK_M == 16
            and problem.quant_type == "per_1x128"
            and problem.inter_dim % 256 == 128
            and get_gfx_runtime() == "gfx950"
        )

    def stream_unsupported_reason(self, model_dim: int, quant_type: str) -> str | None:
        """Why the row's weight streaming options cannot run, from the shape
        alone (no token count), so dispatch can check a row before it runs."""
        if not self.has_stream_options:
            return None
        if get_gfx_runtime() != "gfx950":
            return "weight streaming options are tuned for gfx950 only"
        if self.down_path != "default":
            return "weight streaming options require the default Down path"
        if self.gateup_block_major and self.BLOCK_M != 16:
            return "block-major Gate/Up launch is for the 16-row tile"
        if self.down_block_major and self.down_split < 2:
            return "block-major Down launch needs a Down split (ds)"
        if self.down_split and (model_dim // 64) % (2 * self.down_split):
            return (
                f"Down split {self.down_split} needs an even count of "
                "64-wide tiles per part"
            )
        if self.atomic_sum and quant_type != "per_1x128":
            return "the atomic Down output is the block-scale pipeline's"
        return None

    def unsupported_reason(self, problem: "_Problem") -> str | None:
        reason = self.stream_unsupported_reason(problem.model_dim, problem.quant_type)
        if reason is not None:
            return reason
        # The block-scaled direct kernels also serve the 16-token tuned row.
        max_direct = 16 if problem.quant_type == "per_1x128" else 8
        if self.use_batch1_algorithm and not 2 <= problem.batch <= max_direct:
            return f"direct decoding requires 2 to {max_direct} tokens"
        # Batch 1 runs the batch-1 kernels for any tile; tune it only as 16_16_16.
        tile = (self.BLOCK_M, self.BLOCK_N, self.BLOCK_K)
        if not self.use_prefill and problem.batch == 1 and tile != (16, 16, 16):
            return "batch 1 uses the 16_16_16 config"
        if problem.quant_type == "per_1x128" and self.use_prefill:
            # Block scales are folded once per 128 of K: of the sorted pipelines
            # only the prefill Gate/Up with BLOCK_K=128 (256 on the 16-row tile,
            # whose stage spans two scale blocks) and the default Down do.
            if self.BLOCK_K != (256 if self.BLOCK_M == 16 else 128):
                return (
                    "per_1x128 requires the prefill pipeline with BLOCK_K=128 "
                    "(256 with BLOCK_M=16)"
                )
            if self.down_path != "default":
                return "per_1x128 requires the default Down path"
            if problem.inter_dim % 128 != 0 or problem.hidden_dim % 128 != 0:
                return "per_1x128 requires hidden_dim and inter_dim divisible by 128"
        elif problem.quant_type == "per_1x128":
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
        if self.down_path != "default":
            if self.BLOCK_M != 64:
                return "specialized Down paths require unchanged M64 Gate/Up metadata"
            # The native tuner's empty quant_type is a shape-only probe. The
            # runtime wrapper checks actual FP8 weight and activation support.
            if problem.quant_type not in ("", "ptpc", "per_tensor"):
                return "specialized Down paths require FP8 weights"
            if self.down_path == "8x1_compact":
                if problem.inter_dim not in (192, 256, 384, 512, 640):
                    return "compact Down requires inter_dim in {192,256,384,512,640}"
                if problem.model_dim < 512:
                    return "compact Down requires model_dim >= 512"
                if not 0 < problem.experts <= 2048:
                    return "compact Down requires 1 to 2048 experts"
            scale_bytes = 0 if problem.quant_type == "per_tensor" else 256 * 4
            if 64 * problem.inter_dim + scale_bytes + 4 * 16 * 64 * 2 > 64 * 1024:
                return "specialized M64 Down exceeds the 64 KiB LDS capacity"
        if self.use_prefill and self.BLOCK_M == 16:
            # The 16-row prefill tile exists for FP8 weights on the default Down.
            if problem.quant_type not in ("", "ptpc", "per_tensor", "per_1x128"):
                return "M16 prefill requires FP8 weights"
            if (self.BLOCK_N, self.BLOCK_K) != (256, 256):
                return "M16 prefill requires BLOCK_N=256 and BLOCK_K=256"
            if problem.inter_dim % 256 != 0 and not self._m16_odd_blocks(problem):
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
            and self.down_path == "default"
            and problem.quant_type != "no"
            and self.BLOCK_M * problem.inter_dim % 4096 != 0
            and not self._m16_odd_blocks(problem)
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


_QUANT_TYPE_STR = {
    QuantType.No: "no",
    QuantType.per_Token: "ptpc",
    QuantType.per_Tensor: "per_tensor",
    QuantType.per_1x128: "per_1x128",
}


# Config strings come from tuned rows, so a few hundred cover a process.
_parse_config = lru_cache(maxsize=256)(Config.from_string)


def row_config(kernel_name: str) -> Config:
    """The Config of a tuned row's ``impl__flydsl_gfx942__<config>`` kernel
    name, for dispatch code that asks what the row's pipeline can run."""
    return _parse_config(kernel_name.rpartition("__")[2])


def row_config_unsupported_reason(kernel_name: str, model_dim: int) -> str | None:
    """Why a tuned per_1x128 row's config cannot run at any token count (a
    malformed config string, or weight streaming options the arch or shape does
    not take), so dispatch takes the row's CK pair instead of failing at run
    time. None for a row that can run."""
    try:
        config = row_config(kernel_name)
    except ValueError as e:
        return f"malformed config ({e})"
    return config.stream_unsupported_reason(model_dim, "per_1x128")


@lru_cache(maxsize=1024)
def _plan(config_string, batch, w1_shape, w2_shape, topk, quant_type):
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
    )
    unsupported_reason = config.unsupported_reason(problem)
    if unsupported_reason is not None:
        raise RuntimeError(
            f"Unsupported gfx942 FlyDSL MoE config {config_string!r}: "
            f"{unsupported_reason}"
        )
    return config, problem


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
    if config.down_split:
        return config.down_split
    if config.BLOCK_M != 16 or config.down_path != "default":
        return 1
    # Short K: a block's time is its output columns, so spread them widely. A
    # long K unrolls into a workgroup that fills its CU, where 2 parts do best;
    # the block-scale Down loops over a long K with one K block in registers,
    # several workgroups fit a CU, and 128-column parts keep every CU loading.
    # gfx950, odd count of scale blocks: at inter_dim 128 and 384 a workgroup
    # per 128 columns (one scale block of the weights) keeps every CU loading.
    if config._m16_odd_blocks(problem) and problem.inter_dim <= 384:
        return problem.model_dim // 128
    if problem.inter_dim <= 512:
        split = 8
    elif problem.quant_type == "per_1x128" and problem.inter_dim % 512 == 0:
        split = problem.model_dim // 128
    else:
        split = 2
    while split > 1 and (problem.model_dim // 64) % (2 * split) != 0:
        split //= 2
    return split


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
    nt_weight=False,
    atomic_out=False,
    atomic_clear_tail=False,
    block_major=False,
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
        nt_weight=nt_weight,
        **({"atomic_out": True} if atomic_out else {}),
        **({"atomic_clear_tail": True} if atomic_clear_tail else {}),
        block_major=block_major,
    )


# Kernel activation names; any other activation is unsupported.
_ACTIVATION_STR = {
    ActivationType.Silu: "silu",
    ActivationType.Swiglu: "swiglu",
    ActivationType.Gelu: "gelu",
}


@cache
def _ones(size, device):
    return torch.ones(size, dtype=torch.float32, device=device)


def _unit_weights(weights: torch.Tensor):
    """Ones in place of ``weights`` for the Down kernels: with doweight_stage1
    Gate/Up has applied the routing weights. The buffers have power-of-two
    sizes and are never freed, so a captured graph's address stays valid."""
    size = max(4096, 1 << (weights.numel() - 1).bit_length())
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


@cache
def _sort_workspace_bytes(batch, experts, topk, device_index):
    return aiter.moe_sorting_opus_get_workspace_size(
        batch, experts, topk, 0, device_index
    )


def _sort_blocks(problem, block_m):
    """Row blocks the sort lays out: every expert's routes padded to a block."""
    rows = problem.batch * problem.topk
    return (rows + problem.experts * block_m - problem.topk + block_m - 1) // block_m


def _down_blocks(problem, block_m):
    """Blocks on the prefill Down's grid (its launcher's own bound)."""
    rows = problem.batch * problem.topk
    return rows if rows <= problem.experts else _sort_blocks(problem, block_m)


def _sort_block_scale(
    topk_ids, topk_weight, problem, block_m, num_local_tokens, clear_output=None
):
    """``moe_sorting(..., accumulate=False, output_aux=AUX_SORT_OPUS)`` for a
    row block other than 16, where that call always takes the Opus sort with
    its own kernel choice: the same buffers and the same sort launch, with the
    workspace size asked once per shape.

    On gfx950 the 16-row block takes it too: below 4/3 routes per expert
    ``moe_sorting`` would leave the Opus sort for a one-workgroup sort whose
    time grows with the routed rows (640 routes on 512 experts: 90 us against
    36 us for the Opus sort with one workgroup per expert).

    ``clear_output``: the [batch, model_dim] output of a Down that adds its
    routes with atomics; the sort launch zeroes it, as it does for CK."""
    device = topk_ids.device
    rows = problem.batch * problem.topk
    blocks = _sort_blocks(problem, block_m)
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
        # No output buffer to clear when sorted_sum writes every output row.
        (
            torch.empty((0, 0), dtype=torch.bfloat16, device=device)
            if clear_output is None
            else clear_output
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
    x, scale=None, quant_dtype=None, num_rows=None, num_rows_factor=1
):
    """``get_hip_quant(QuantType.per_1x128)(x, quant_dtype=...)``: the same
    quant kernel, one fp32 scale per 128 elements of a row, launched without
    the routed ``per_group_quant`` entry around it. With ``num_rows`` (a
    device Int32 count) only the first ``num_rows * num_rows_factor`` rows of
    ``x`` are read and written; the others keep what the allocation held."""
    assert scale is None
    xq = torch.empty(x.shape, dtype=quant_dtype, device=x.device)
    scale = torch.empty(
        (*x.shape[:-1], x.shape[-1] // 128), dtype=torch.float32, device=x.device
    )
    if num_rows is None:
        aiter.dynamic_per_token_scaled_quant(xq, x.view(-1, 128), scale)
    else:
        # The kernel counts rows of 128 elements.
        aiter.dynamic_per_token_scaled_quant(
            xq,
            x.view(-1, 128),
            scale,
            num_rows=num_rows,
            num_rows_factor=num_rows_factor * (x.shape[-1] // 128),
        )
    return xq, scale


def _gateup_output(hidden_states: torch.Tensor, problem: _Problem):
    return torch.empty(
        [problem.batch, problem.topk, problem.inter_dim],
        dtype=hidden_states.dtype,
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
    # moe_sorting reads the row count as int32 without checking its dtype.
    if num_local_tokens is not None and num_local_tokens.dtype != torch.int32:
        num_local_tokens = num_local_tokens.to(torch.int32)
    # gfx950 rows tuned with "as": the Down adds its routes into the output
    # the sort cleared. With a row count (num_local_tokens) the sort clears the
    # rows below it and sorts their routes only; the Down zeroes the others, a
    # row for each block of its grid, so the output is the routing sum's.
    # Where the grid has fewer blocks than rows such a call keeps the sum.
    atomic_sum = (
        config.atomic_sum
        and quant_type == QuantType.per_1x128
        and expert_mask is None
        and (
            num_local_tokens is None
            or _down_blocks(problem, config.BLOCK_M) >= problem.batch
        )
    )
    atomic_clear_tail = atomic_sum and num_local_tokens is not None
    cur_out = None
    if atomic_sum:
        cur_out = torch.empty(
            [problem.batch, problem.model_dim],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
    # Opus also returns each route's sorted row; merged repeated expert IDs get -1.
    if (
        quant_type == QuantType.per_1x128
        and (config.BLOCK_M != 16 or get_gfx_runtime() == "gfx950")
        and expert_mask is None
    ):
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            loc_ids,
        ) = _sort_block_scale(
            topk_ids, topk_weight, problem, config.BLOCK_M, num_local_tokens, cur_out
        )
    else:
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            _,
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
            # sorted_sum writes every output row, so the sort need not clear one.
            accumulate=False,
            output_aux=AUX_SORT_OPUS,
        )
    if not atomic_sum:
        cur_out = torch.empty(
            [problem.batch, problem.model_dim],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
    weight_dtype_str = "bf16" if w1.dtype == torch.bfloat16 else "fp8"
    act_quant_type_str = problem.quant_type
    stream = current_stream_arg()
    launch = launcher_for(problem.quant_type)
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
        # FP8 values, then one Float32 scale per 128 of them.
        gemm1_out = torch.empty(
            quant_bytes // 4 + route_rows * (problem.inter_dim // 128),
            dtype=torch.float32,
            device=hidden_states.device,
        )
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
        **({"nt_weight": True} if config.nt_gateup else {}),
        **({"block_major": True} if config.gateup_block_major else {}),
    )
    task_num = int(sorted_expert_ids.shape[0])
    launch(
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
        down_in, down_in_scale = quant_func(
            gemm1_out.view(problem.batch * problem.topk, -1),
            quant_dtype=w2.dtype,
            num_rows=block_count,
            num_rows_factor=problem.topk,
        )
    elif weight_dtype_str == "fp8":
        down_in, down_in_scale = quant_func(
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
        if atomic_sum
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
        down_path=config.down_path,
        down_output_padding_bytes=config.down_output_padding_bytes,
        down_n_split=_down_n_split(config, problem),
        **({"nt_weight": True} if config.nt_down else {}),
        **({"atomic_out": True} if atomic_sum else {}),
        **({"atomic_clear_tail": True} if atomic_clear_tail else {}),
        **({"block_major": True} if config.down_block_major else {}),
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
        launch(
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
        launch(down_kernel, stream, *down_args)

    if atomic_sum:
        return cur_out
    sorted_sum(
        problem.topk,
        problem.model_dim,
        config.down_output_padding_bytes,
        _sum_parts(config, problem),
        block_count is not None,
    )(loc_ids, gemm2_out, cur_out, problem.batch, stream, launch, block_count)
    return cur_out


def _run_batch1(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: Any,
    w2_scale: Any,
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
    topk_weight = (
        topk_weight if topk_weight.dtype == torch.float32 else topk_weight.float()
    )
    gemm1_out = _gateup_output(hidden_states, problem)
    # Gate/Up zeroes the output itself when the output row matches its input row,
    # unless it takes the routing weights in that argument (doweight_stage1).
    fused_down_clear = problem.model_dim == problem.hidden_dim and not doweight_stage1
    allocate_output = torch.empty if fused_down_clear else torch.zeros
    if problem.quant_type == "per_1x128":
        # The block-scaled Down stores every output row; it adds to nothing.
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
    )
    stream = current_stream_arg()
    launch = launcher_for(problem.quant_type)
    launch(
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
    )
    launch(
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
    )
    stream = current_stream_arg()
    launch = launcher_for(problem.quant_type)
    launch(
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
    )
    launch(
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


def _is_gfx950_blockscale(weight_dtype, quant_type):
    """A per_1x128 call with OCP float8_e4m3fn weights on gfx950, the one FP8
    mode of this backend off gfx942 (whose FP8 is float8_e4m3fnuz)."""
    return (
        quant_type == QuantType.per_1x128
        and weight_dtype == torch.float8_e4m3fn
        and get_gfx_runtime() == "gfx950"
    )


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
    if _is_gfx950_blockscale(w1.dtype, quant_type):
        # gfx950: OCP e4m3fn weights, block-scale configs only.
        is_fp8 = not is_bf16 and w2.dtype == torch.float8_e4m3fn
    elif is_fp8 and get_gfx_runtime() == "gfx950":
        # gfx950's FP8 MFMAs and quant bound (448) are OCP: e4m3fnuz weights
        # would be read as OCP bits and give a wrong result.
        is_fp8 = False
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

    if activation_str == "gelu":
        # The clamp is a SiLU/SwiGLU option.
        swiglu_limit = None
    config, problem = _plan(
        config_string,
        hidden_states.shape[0],
        w1.shape,
        w2.shape,
        topk_ids.shape[1],
        quant_type,
    )
    if quant_type == QuantType.per_1x128:
        _check_block_scales(
            w1.shape,
            w1_scale.shape,
            w1_scale.dtype,
            w2.shape,
            w2_scale.shape,
            w2_scale.dtype,
        )
        if not config.use_prefill and (activation_str == "swiglu" or swiglu_limit):
            # The block-scaled batch-1 kernels have no clamped SiLU.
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
        if topk_ids.dtype != torch.int32 and _is_gfx950_blockscale(
            w1.dtype, quant_type
        ):
            # gfx950: the batch-1 kernels read 32-bit ids and no moe_sorting
            # runs ahead of them to reject another index type, as it does on
            # the sorted paths and did for the CK pair these rows replaced.
            raise RuntimeError(
                "gfx942 FlyDSL whole-graph backend requires int32 topk_ids, "
                f"got {topk_ids.dtype}"
            )
        return _run_batch1(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            w1_scale,
            w2_scale,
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
    internal_row_block = request.quant_type == QuantType.per_1x128
    if request.block_size_m not in (None, config.BLOCK_M) and not internal_row_block:
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend does not support overriding block_size_m"
        )
    # A gfx950 block-scale row keeps the split-K count its CK stage 1 was tuned
    # with; these kernels have no split-K and run the row without it.
    gfx950_blockscale = _is_gfx950_blockscale(request.w1.dtype, request.quant_type)
    if request.ksplit != 0 and not gfx950_blockscale:
        raise NotImplementedError(
            "gfx942 FlyDSL whole-graph backend does not support split-K"
        )
    quant_dtype = (
        torch.bfloat16 if request.w1.dtype == torch.bfloat16 else torch.float8_e4m3fnuz
    )
    if gfx950_blockscale:
        quant_dtype = torch.float8_e4m3fn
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
