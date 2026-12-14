import argparse
import gc
import io
import json
import logging
import math
import os
import re
import shlex
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from typing import TypeAlias

import matplotlib.pyplot as plt
import pandas as pd
import torch
from triton.runtime.errors import OutOfResources

from aiter.ops.triton.fusions.fused_clamp_act_mul import (
    N_HALF_MULTIPLE as CLAMP_ACT_MUL_N_MULTIPLE,
)

# Import from the submodule path. The package re-exports a function with the
# module name, so a package import returns the function.
from aiter.ops.triton.gated_delta_net.fused_gdn_prefill_qkvz import (
    _HEAD_DIM as GDN_PREFILL_HEAD_DIM,
)
from aiter.ops.triton.gated_delta_net.fused_gdn_prefill_qkvz import (
    _K_HEADS as GDN_PREFILL_K_HEADS,
)
from aiter.ops.triton.gated_delta_net.fused_gdn_prefill_qkvz import (
    _MAX_BATCH as GDN_PREFILL_MAX_BATCH,
)
from aiter.ops.triton.gated_delta_net.fused_gdn_prefill_qkvz import (
    _MAX_TOKENS as GDN_PREFILL_MAX_TOKENS,
)
from aiter.ops.triton.gated_delta_net.fused_gdn_prefill_qkvz import (
    _MIN_TOKENS as GDN_PREFILL_MIN_TOKENS,
)
from aiter.ops.triton.gated_delta_net.fused_gdn_prefill_qkvz import (
    _V_HEADS as GDN_PREFILL_V_HEADS,
)
from aiter.ops.triton.utils._triton import arch_info
from op_tests.op_benchmarks.triton.bench_attn_res import main as bench_attn_res_main
from op_tests.op_benchmarks.triton.bench_batched_gemm_a8w8 import (
    main as bench_batched_gemm_a8w8_main,
)
from op_tests.op_benchmarks.triton.bench_batched_gemm_a16wfp4 import (
    main as bench_batched_gemm_a16wfp4_main,
)
from op_tests.op_benchmarks.triton.bench_batched_gemm_afp4wfp4 import (
    main as bench_batched_gemm_afp4wfp4_main,
)
from op_tests.op_benchmarks.triton.bench_batched_gemm_bf16 import (
    main as bench_batched_gemm_bf16_main,
)
from op_tests.op_benchmarks.triton.bench_causal_conv1d_prefill import (
    main as bench_causal_conv1d_prefill_main,
)
from op_tests.op_benchmarks.triton.bench_chunk_kda import (
    K3_HEAD_DIM as KDA_PREFILL_HEAD_DIM,
)
from op_tests.op_benchmarks.triton.bench_chunk_kda import (
    main as bench_chunk_kda_main,
)
from op_tests.op_benchmarks.triton.bench_fp8_mqa_logits import (
    main as bench_fp8_mqa_logits_main,
)
from op_tests.op_benchmarks.triton.bench_fused_attention_qk_norm_rope import (
    HEAD_DIM as QK_NORM_ROPE_HEAD_DIM,
)
from op_tests.op_benchmarks.triton.bench_fused_attention_qk_norm_rope import (
    QUERY_HEADS as QK_NORM_ROPE_Q_HEADS,
)
from op_tests.op_benchmarks.triton.bench_fused_attention_qk_norm_rope import (
    main as bench_fused_attention_qk_norm_rope_main,
)
from op_tests.op_benchmarks.triton.bench_fused_clamp_act_mul import (
    main as bench_fused_clamp_act_mul_main,
)
from op_tests.op_benchmarks.triton.bench_fused_deepseek_v4_k_cache import (
    main as bench_fused_dsv4_k_cache_main,
)
from op_tests.op_benchmarks.triton.bench_fused_deepseek_v4_qnorm_rope_kv_insert import (
    main as bench_fused_dsv4_qnorm_rope_kv_insert_main,
)
from op_tests.op_benchmarks.triton.bench_fused_gdn_decode_qkvz import (
    main as bench_fused_gdn_decode_main,
)
from op_tests.op_benchmarks.triton.bench_fused_gdn_prefill_qkvz import (
    main as bench_fused_gdn_prefill_main,
)
from op_tests.op_benchmarks.triton.bench_fused_kv_compress_sparse_attn import (
    VARIANTS as KV_COMPRESSOR_VARIANTS,
)
from op_tests.op_benchmarks.triton.bench_fused_kv_compress_sparse_attn import (
    main as bench_fused_kv_compress_main,
)
from op_tests.op_benchmarks.triton.bench_fused_rms_gated_mxfp4_quant import (
    main as bench_fused_rms_gated_mxfp4_quant_main,
)
from op_tests.op_benchmarks.triton.bench_fused_sigmoid_mul import (
    main as bench_fused_sigmoid_mul_main,
)
from op_tests.op_benchmarks.triton.bench_gated_delta_rule_block import (
    main as bench_gated_delta_rule_block_main,
)
from op_tests.op_benchmarks.triton.bench_gemm_a8w8_blockscale import (
    main as bench_gemm_a8w8_blockscale_main,
)
from op_tests.op_benchmarks.triton.bench_gemm_a8w8_per_token_scale import (
    main as bench_gemm_a8w8_per_token_scale_main,
)
from op_tests.op_benchmarks.triton.bench_gemm_a16w16 import (
    main as bench_gemm_a16w16_main,
)
from op_tests.op_benchmarks.triton.bench_gemm_afp4wfp4 import (
    main as bench_gemm_afp4wfp4_main,
)
from op_tests.op_benchmarks.triton.bench_gemm_afp8wfp8 import (
    main as bench_gemm_afp8wfp8_main,
)
from op_tests.op_benchmarks.triton.bench_kda import main as bench_kda_main
from op_tests.op_benchmarks.triton.bench_mha import main as bench_mha_main
from op_tests.op_benchmarks.triton.bench_mhc_dsv4 import main as bench_mhc_dsv4_main
from op_tests.op_benchmarks.triton.bench_mhc_fused_post_pre_delayed_rmsnorm import (
    main as bench_mhc_fused_post_pre_main,
)
from op_tests.op_benchmarks.triton.bench_mla_decode import main as bench_mla_main
from op_tests.op_benchmarks.triton.bench_moe_gemm_a4w4 import (
    main as bench_moe_gemm_a4w4_main,
)
from op_tests.op_benchmarks.triton.bench_moe_gemm_a8w4 import (
    main as bench_moe_gemm_a8w4_main,
)
from op_tests.op_benchmarks.triton.bench_moe_gemm_a8w8 import (
    main as bench_moe_gemm_a8w8_main,
)
from op_tests.op_benchmarks.triton.bench_moe_gemm_a8w8_blockscale import (
    main as bench_moe_gemm_a8w8_blockscale_main,
)
from op_tests.op_benchmarks.triton.bench_moe_routing import (
    main as bench_moe_routing_main,
)
from op_tests.op_benchmarks.triton.bench_moe_situ_epilogue import (
    main as bench_moe_situ_epilogue_main,
)
from op_tests.op_benchmarks.triton.bench_pa_decode_sparse import (
    _INPUT_CACHE as SPARSE_MQA_INPUT_CACHE,
)
from op_tests.op_benchmarks.triton.bench_pa_decode_sparse import (
    main as bench_pa_decode_sparse_main,
)
from op_tests.op_benchmarks.triton.bench_pa_mqa_logits_mxfp4 import (
    main as bench_pa_mqa_logits_mxfp4_main,
)
from op_tests.op_benchmarks.triton.bench_rmsnorm import main as bench_rmsnorm_main
from op_tests.op_benchmarks.triton.bench_rope import main as bench_rope_main
from op_tests.op_benchmarks.triton.bench_sparse_attention_dsv4 import (
    HEAD_DIM as SPARSE_PREFILL_HEAD_DIM,
)
from op_tests.op_benchmarks.triton.bench_sparse_attention_dsv4 import (
    main as bench_sparse_attention_dsv4_main,
)
from op_tests.op_benchmarks.triton.bench_topk import main as bench_topk_main
from op_tests.op_benchmarks.triton.bench_unified_attention import DEFAULT_BLOCK_SIZE
from op_tests.op_benchmarks.triton.bench_unified_attention import (
    main as bench_unified_attention_main,
)


def disable_aiter_logs() -> None:
    logging.getLogger("aiter").disabled = True


disable_aiter_logs()

KERNEL_DICT: dict[str, Callable[[list[str]], None]] = {
    "gemm_a16w16": bench_gemm_a16w16_main,
    "gemm_a8w8_per_token_scale": bench_gemm_a8w8_per_token_scale_main,
    "gemm_a8w8_blockscale": bench_gemm_a8w8_blockscale_main,
    "gemm_afp4wfp4": bench_gemm_afp4wfp4_main,
    "gemm_afp8wfp8": bench_gemm_afp8wfp8_main,
    "batched_gemm_a8w8": bench_batched_gemm_a8w8_main,
    "batched_gemm_afp4wfp4": bench_batched_gemm_afp4wfp4_main,
    "batched_gemm_a16wfp4": bench_batched_gemm_a16wfp4_main,
    "batched_gemm_bf16": bench_batched_gemm_bf16_main,
    "moe_op_gemm_a8w8": bench_moe_gemm_a8w8_main,
    "moe_op_gemm_a8w8_blockscale": bench_moe_gemm_a8w8_blockscale_main,
    "moe_op_gemm_a8w4": bench_moe_gemm_a8w4_main,
    "moe_op_gemm_a4w4": bench_moe_gemm_a4w4_main,
    "rmsnorm": bench_rmsnorm_main,
    # Fused RMSNorm + residual add + MXFP4 quant. Reuses bench_rmsnorm.py
    # (via its --quant mxfp4 mode), so there is no separate bench script.
    "fused_rms_mxfp4_quant": bench_rmsnorm_main,
    # Nearest bench to the gated norm of Kimi o_norm and Qwen3.5. It adds an
    # MXFP4 quant that these norms do not have.
    "fused_rms_gated_mxfp4_quant": bench_fused_rms_gated_mxfp4_quant_main,
    "rope": bench_rope_main,
    "mha": bench_mha_main,
    "mla": bench_mla_main,
    "mhc": bench_mhc_dsv4_main,
    "mhc_fused_post_pre": bench_mhc_fused_post_pre_main,
    "kda_attention_prefill": bench_chunk_kda_main,
    "kda_attention_decode": bench_kda_main,
    "attn_res": bench_attn_res_main,
    "causal_conv1d_prefill": bench_causal_conv1d_prefill_main,
    "gated_delta_net_prefill": bench_fused_gdn_prefill_main,
    "gated_delta_net_decode": bench_fused_gdn_decode_main,
    "gated_delta_rule_prefill": bench_gated_delta_rule_block_main,
    "sparse_mqa": bench_pa_decode_sparse_main,
    "sparse_mqa_prefill": bench_sparse_attention_dsv4_main,
    "fused_clamp_act_mul": bench_fused_clamp_act_mul_main,
    "moe_situ_epilogue": bench_moe_situ_epilogue_main,
    "fused_sigmoid_mul": bench_fused_sigmoid_mul_main,
    "fused_qk_norm_rope": bench_fused_attention_qk_norm_rope_main,
    "dsv4_qnorm_rope_kv_insert": bench_fused_dsv4_qnorm_rope_kv_insert_main,
    "dsv4_k_cache": bench_fused_dsv4_k_cache_main,
    "unified_attention": bench_unified_attention_main,
    "kv_compressor": bench_fused_kv_compress_main,
    "fp8_mqa_logits": bench_fp8_mqa_logits_main,
    "pa_mqa_logits_mxfp4": bench_pa_mqa_logits_mxfp4_main,
    "moe_routing": bench_moe_routing_main,
    # Only the top-k of the scores of the compressed keys of the indexer.
    "topk_indexer": bench_topk_main,
}

# Shape dicts from model_shapes.json (int, str values)
ShapeDict: TypeAlias = dict[str, int | str]
# model -> kernel -> list of shapes
ModelShapesData: TypeAlias = dict[str, dict[str, list[ShapeDict]]]
# One benchmark result row (metric value; "B" can be None for GEMM)
ResultRow: TypeAlias = dict[str, int | float | str | None]

ROPE_METRIC_NOTE = (
    "Note: RoPE reports only total flops, i.e. total floating-point operations, not throughput (TFLOPS). "
    "Time measurement is not available because short-running kernels cannot be measured accurately "
    "through triton.testing.do_bench; use rocprof for accurate runtime."
)

MLA_METRIC_NOTE = "Note: MLA benchmark only reports time (ms)."

# Provider of bench_pa_decode_sparse.py for each arch. gfx1250 reads fp8 Q and
# the 640 B record. gfx950 reads bf16 Q and the 584 B record.
SPARSE_MQA_PROVIDERS: dict[str, str] = {
    "gfx1250": "v4_a8w8",
    "gfx1250-strict": "v4_a8w8",
    "gfx950": "v4_a16w8",
}

# Metrics that a bench reports, for the kernels that do not report all of them.
# run_benchmarks skips such a kernel for the other metrics.
KERNEL_METRICS: dict[str, tuple[str, ...]] = {
    "fused_clamp_act_mul": ("time", "bandwidth"),
    "fused_rms_gated_mxfp4_quant": ("time", "bandwidth"),
    "mhc_fused_post_pre": ("time", "bandwidth"),
    "causal_conv1d_prefill": ("time", "bandwidth"),
    "kv_compressor": ("time", "bandwidth"),
    "fp8_mqa_logits": ("time", "throughput"),
    "moe_situ_epilogue": ("time",),
    "gated_delta_rule_prefill": ("time",),
    "fused_sigmoid_mul": ("time", "bandwidth"),
    "fused_qk_norm_rope": ("time", "bandwidth"),
    "dsv4_qnorm_rope_kv_insert": ("time", "bandwidth"),
    "dsv4_k_cache": ("time", "bandwidth"),
    "moe_routing": ("time",),
    "topk_indexer": ("time",),
}

# The fused Q/K norm + RoPE kernel rotates the first 64 dims of each head.
QK_NORM_ROPE_ROTARY_DIM = 64

# The fused KV compressor bench supports only this head dimension.
KV_COMPRESSOR_HEAD_DIM = 512

# These decode kernels use batch_size as token concurrency. They take the
# context or state size from the shape, so only the first seq_len runs.
DECODE_ONLY_KERNELS = ("gated_delta_net_decode", "kda_attention_decode")

# model_shapes.json model name -> bench_mla_decode.py --model value
# (<family>-<size> from utils/model_configs.json). The MLA benchmark is skipped
# for models that aren't in this mapping.
MLA_BENCH_MODELS: dict[str, str] = {
    "DeepSeek-R1": "deepseek-V3",
    "Kimi-K2 Thinking": "kimik25-tp4",
    "Kimi-K3": "kimik3-tp1",
}


def _last_number(stdout: str, label: str) -> float:
    """Return the last number on the last non-empty line of a bench's stdout."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    # Reject nan and inf. A failed shape prints them.
    values = []
    if lines and not re.search(r"\b(nan|inf)\b", lines[-1], re.IGNORECASE):
        values = re.findall(r"-?\d+(?:\.\d+)?", lines[-1])
    if not values:
        last_line = lines[-1] if lines else ""
        raise ValueError(f"Unexpected {label} bench output format: {last_line!r}")
    return float(values[-1])


class KernelHandler(ABC):
    """Base class for kernel-specific benchmark logic and result building."""

    def __init__(self) -> None:
        self._model: str | None = None
        self._kernel: str | None = None
        self._metric: str | None = None
        self._gemm_layout: str | None = None
        self._mha_layout: str | None = None
        self._shape: ShapeDict | None = None
        self._batch_size: int | None = None
        self._seq_len: int | None = None
        self._M: int | None = None  # batch_size * seq_len
        self._tp: int | None = None

    def set_run(
        self,
        model: str,
        kernel: str,
        metric: str,
        gemm_layout: str,
        mha_layout: str,
        tp: int,
    ) -> None:
        """Set run-level parameters (constant for all shapes for this kernel)."""
        self._model = model
        self._kernel = kernel
        self._metric = metric
        self._gemm_layout = gemm_layout
        self._mha_layout = mha_layout
        self._tp = tp

    def set_iteration(self, shape: ShapeDict, batch_size: int, seq_len: int) -> None:
        """Set iteration-level parameters (current shape, batch_size, seq_len). M = batch_size * seq_len."""
        self._shape = shape
        self._batch_size = batch_size
        self._seq_len = seq_len
        self._M = batch_size * seq_len

    def to_str(self) -> str:
        shape_str = (
            ", ".join(f"{k}={v}" for k, v in sorted(self._shape.items()))
            if self._shape is not None
            else "None"
        )

        return (
            f"model={self._model} | "
            f"kernel={self._kernel} | "
            f"batch_size={self._batch_size} seq_len={self._seq_len} M={self._M} | "
            f"shape={{ {shape_str} }}"
        )

    def _shard(self, value: int) -> int:
        return max(value // self._tp, 1)

    def _shard_keys(self, s: dict, keys: list[str]) -> None:
        for key in keys:
            s[key] = self._shard(s[key])

    @abstractmethod
    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        """Return shapes adjusted for tensor parallelism."""
        ...

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        """Return why the bench cannot run this TP-adjusted shape, or None."""
        return None

    def iteration_unsupported_reason(self) -> str | None:
        """Return why the bench cannot run the current iteration, or None.

        Called after set_iteration(). Use it for limits that depend on the sweep
        values (see unsupported_reason). The reason must not contain batch_size
        or seq_len. The caller prints them.
        """
        return None

    def seq_lens_for(self, shape: ShapeDict, seq_lens: list[int]) -> list[int]:
        """Return the seq_lens to run for this shape."""
        return seq_lens[:1] if self._kernel in DECODE_ONLY_KERNELS else seq_lens

    def release(self) -> None:
        """Free state that a bench script keeps between calls.

        Called once per (model, kernel), before release_gpu_memory().
        """
        return

    @abstractmethod
    def build_args(self) -> str:
        """Return args_str for the bench subprocess."""
        ...

    @abstractmethod
    def parse_stdout(self, stdout: str) -> float | str:
        """Parse benchmark stdout and return the numeric result."""
        ...

    @abstractmethod
    def build_result_row(self, bench_result: float | str) -> ResultRow:
        """Build the single result dict from current run/iteration state and bench_result."""
        ...


class GemmKernelHandler(KernelHandler):
    """Handler for GEMM and batched GEMM benchmarks."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            if s.get("TP_dim") in ("N", "K", "B"):
                key = s["TP_dim"]
                s[key] = self._shard(s[key])
            result.append(s)
        return result

    def build_args(self) -> str:
        shape = self._shape
        M = self._M
        N = shape["N"]
        K = shape["K"]
        if "B" in shape:
            B = shape["B"]
            return f"--shape {B} {M} {N} {K} --metric {self._metric} --layout {self._gemm_layout}"
        return (
            f"--shape {M} {N} {K} --metric {self._metric} --layout {self._gemm_layout}"
        )

    def parse_stdout(self, stdout: str) -> float:
        lines = [line for line in stdout.splitlines() if line.strip()]
        data_line = lines[-1]
        last_row_values = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", data_line)))
        if len(last_row_values) not in (5, 6):
            raise ValueError(f"Unexpected GEMM bench output format: {last_row_values}")
        return last_row_values[-1]

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": None,
            "seq_len": None,
            "B": shape.get("B", None),
            "M": self._M,
            "N": shape["N"],
            "K": shape["K"],
            "gemm_layout": self._gemm_layout,
            self._metric: bench_result,
        }


# gemm_afp8wfp8 runs the 32x32 weight scales and the 1x32 activation scales
# of DeepSeek-V4.1. It needs K to be a multiple of 32 after the TP split.
GEMM_AFP8WFP8_SCALE_ARGS = (
    "--w-scale-group-size 32 32 --x-scale-group-size 32 --dtype bf16"
)
GEMM_AFP8WFP8_K_MULTIPLE = 32


class GemmAfp8Wfp8KernelHandler(GemmKernelHandler):
    """Handler for the FP8 GEMM with compact 32x32 scales."""

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        if self._gemm_layout != "TN":
            return f"the bench supports only the TN layout, not {self._gemm_layout}"
        k = int(shape["K"])
        if k % GEMM_AFP8WFP8_K_MULTIPLE:
            return (
                f"the bench needs K to be a multiple of {GEMM_AFP8WFP8_K_MULTIPLE}; "
                f"this shape has K={k} at TP={self._tp}"
            )
        return None

    def build_args(self) -> str:
        return f"{super().build_args()} {GEMM_AFP8WFP8_SCALE_ARGS}"


# MoE benchmarks print one line per batch. Each layer group is
# "<name> <us>us <TF/s> TF/s <TB/s> TB/s", optionally followed by " [kernel]".
# a4w4 omits that bracket and prints the kernel name once after the groups.
# `total` is both GEMMs back to back, the whole MLP.
# The bench prints a fixed number of significant digits, so a large value can end
# in a bare decimal point ("1071.") and the fraction digits are optional.
_MOE_TOTAL_RE = re.compile(
    r"total\s+"
    r"(?P<us>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)us\s+"
    r"(?P<tflops>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s+TF/s\s+"
    r"(?P<tbps>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s+TB/s"
)


# The a4w4 and a8w4 benches need about 20 bytes per element of the first
# projection. Measured on a 288 GiB gfx950: Kimi-K2 Thinking fits.
# DeepSeek-V4-Pro and Kimi-K3 at TP=1 do not.
MOE_FP32_INIT_KERNELS = ("moe_op_gemm_a4w4", "moe_op_gemm_a8w4")
# The MoE benches that take --swiglu-limit (the DeepSeek-V4 SwiGLU clamp).
MOE_SWIGLU_LIMIT_KERNELS = ("moe_op_gemm_a4w4", "moe_op_gemm_a8w4")
MOE_BENCH_BYTES_PER_WEIGHT = 20


class MoeKernelHandler(KernelHandler):
    """Handler for MoE benchmarks."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        return [{**s, "Dim2": self._shard(s["Dim2"])} for s in shapes]

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        if self._kernel not in MOE_FP32_INIT_KERNELS:
            return None
        gib = 2**30
        # Dim2 is already divided by TP.
        weights = int(shape["E"]) * int(shape["Dim1"]) * int(shape["Dim2"])
        needed = weights * MOE_BENCH_BYTES_PER_WEIGHT
        total = torch.cuda.get_device_properties(0).total_memory
        if needed <= total:
            return None
        return (
            f"needs about {needed / gib:.0f} GiB at TP={self._tp}. The "
            f"device has {total / gib:.0f} GiB. Use a larger --TP"
        )

    def build_args(self) -> str:
        shape = self._shape
        M = self._M
        E = shape["E"]
        dim1 = shape["Dim1"]
        dim2 = shape["Dim2"]
        topk = shape["TopK"]
        args = f"--M {M} --shape {dim1} {dim2} --experts {E} {topk}"
        # Only the a8w4 bench has an activation format flag.
        if "act_dtype" in shape and self._kernel == "moe_op_gemm_a8w4":
            args += f" --act-dtype {shape['act_dtype']}"
        if "swiglu_limit" in shape and self._kernel in MOE_SWIGLU_LIMIT_KERNELS:
            args += f" --swiglu-limit {shape['swiglu_limit']}"
        return args

    def parse_stdout(self, stdout: str) -> float:
        matches = list(_MOE_TOTAL_RE.finditer(stdout))
        if not matches:
            raise ValueError(f"Unexpected MoE bench output format: {stdout!r}")
        measurement = matches[-1]
        us = float(measurement.group("us"))
        tflops = float(measurement.group("tflops"))
        tbps = float(measurement.group("tbps"))
        metric = self._metric
        if metric == "time":
            return us * 1e-3  # us -> ms
        if metric == "throughput":
            return tflops
        if metric == "bandwidth":
            return tbps * 1e3  # TB/s -> GB/s
        raise ValueError(f"Unknown metric: {metric}")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        row: ResultRow = {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": None,
            "seq_len": None,
            "M": self._M,
            "experts": shape["E"],
            "moe_dim1": shape["Dim1"],
            "moe_dim2": shape["Dim2"],
            "topk": shape["TopK"],
        }
        # Keep the variant in the row. It selects a different kernel path.
        if "act_dtype" in shape and self._kernel == "moe_op_gemm_a8w4":
            row["act_dtype"] = shape["act_dtype"]
        if "swiglu_limit" in shape and self._kernel in MOE_SWIGLU_LIMIT_KERNELS:
            row["swiglu_limit"] = shape["swiglu_limit"]
        row[self._metric] = bench_result
        return row


class RmsnormKernelHandler(KernelHandler):
    """Handler for RMSNorm benchmarks."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        return shapes

    def build_args(self) -> str:
        shape = self._shape
        M = self._M
        N = shape["N"]
        return f"--shape {M} {N} --metric {self._metric}"

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "RMSNorm")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": None,
            "seq_len": None,
            "M": self._M,
            "N": shape["N"],
            self._metric: bench_result,
        }


class FusedRmsMxfp4QuantKernelHandler(RmsnormKernelHandler):
    """Handler for fused RMSNorm + residual add + MXFP4 quant.

    Identical shape handling to RMSNorm (reads N from model_shapes.json); only
    the bench args differ, flipping bench_rmsnorm.py into its fused-quant mode.
    """

    def build_args(self) -> str:
        return super().build_args() + " --quant mxfp4 --add-residual"


class FusedRmsGatedMxfp4QuantKernelHandler(KernelHandler):
    """Handler for gated RMSNorm + MXFP4 quant (bench_fused_rms_gated_mxfp4_quant.py).

    The norm runs per head. The width of a row is num_heads * head_dim, and
    head_dim is the group size of the norm.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["num_heads"])
            result.append(s)
        return result

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        n = self._width(shape)
        if n % 32:
            return (
                f"the bench needs a row width that is a multiple of 32; "
                f"this shape has N={n} at TP={self._tp}"
            )
        return None

    @staticmethod
    def _width(shape: ShapeDict) -> int:
        return int(shape["num_heads"]) * int(shape["head_dim"])

    def build_args(self) -> str:
        shape = self._shape
        return (
            f"--shape {self._M} {self._width(shape)} {shape['head_dim']} "
            f"--provider fused --activation {shape.get('activation', 'sigmoid')} "
            f"--metric {self._metric}"
        )

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "gated RMSNorm + MXFP4 quant")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": None,
            "seq_len": None,
            "M": self._M,
            "N": self._width(shape),
            "group_size": int(shape["head_dim"]),
            "activation": shape.get("activation", "sigmoid"),
            self._metric: bench_result,
        }


class RopeKernelHandler(KernelHandler):
    """Handler for RoPE benchmarks.

    A shape with "inverse": true runs the backward RoPE kernel (the inverse
    rotation) on one sbhd tensor: the DeepSeek-V4 attention output.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, [k for k in ("num_heads", "num_kv_heads") if k in s])
            result.append(s)
        return result

    def _inverse(self) -> bool:
        return bool(self._shape.get("inverse", False))

    def build_args(self) -> str:
        # There is no support for two_inputs + bshd layout, so we pass bs*sq as seq_len
        shape = self._shape
        M = self._M
        num_heads = int(shape["num_heads"])
        head_dim = int(shape["head_dim"])
        rotate_style = str(shape["rotate_style"]).lower()
        if self._inverse():
            # One tensor with positions. Only the sbhd layout has this kernel.
            return (
                f"-B 1 -S {M} -H {num_heads} -Q 1 -D {head_dim} "
                f"--rotate_style {rotate_style} --two_inputs false --pos true "
                "--bwd true -l sbhd"
            )
        num_kv_heads = int(shape["num_kv_heads"])
        two_inputs = str(shape["two_inputs"]).lower()
        positions = str(shape["positions"]).lower()
        Q = num_heads // num_kv_heads
        return (
            f"-B 1 -S {M} -H {num_kv_heads} -Q {Q} -D {head_dim} "
            f"--rotate_style {rotate_style} --two_inputs {two_inputs} --pos {positions} -l thd"
        )

    def parse_stdout(self, stdout: str) -> str:
        bench_result = None
        for line in stdout.splitlines():
            if "Total flops" in line:
                nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", line)
                if nums:
                    val = float(nums[0])
                    bench_result = f"{val:.6e}"
                    break
        if bench_result is None:
            raise ValueError(f"Unexpected RoPE bench output format: {stdout[:200]!r}")
        return bench_result

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        row: ResultRow = {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": None,
            "seq_len": self._M,
            "hq": shape["num_heads"],
            "hkv": shape.get("num_kv_heads"),
            "dqk": None,
            "dv": None,
            # The shape "head_dim" is the rotated width.
            "rotary_dim": shape["head_dim"],
            "rotate_style": shape["rotate_style"],
        }
        if self._inverse():
            row["inverse"] = True
        row["rope_total_flops"] = bench_result
        return row


class MhaKernelHandler(KernelHandler):
    """Handler for MHA forward benchmarks (bench_mha.py)."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hq", "hkv"])
            result.append(s)
        return result

    def build_args(self) -> str:
        shape = self._shape
        # bshd uses fwd. thd uses fwd_varlen with equal sequence lengths.
        fn = "fwd_varlen" if self._mha_layout == "thd" else "fwd"
        window_left = int(shape.get("sliding_window_left", -1))
        window_right = int(shape.get("sliding_window_right", -1))
        sink = shape.get("sink", None)
        # Pass both window bounds. An omitted window option in bench_mha.py runs its default sweep
        # (dense plus a representative causal sliding window case).
        # Leave -backend / -impl at bench_mha defaults (triton / default): native
        # Triton supports a left window and a sink. A right window needs dao_ai,
        # which rejects sinks; no model shape currently uses a right window.
        args = (
            f"-fn {fn} -causal true --dtype bf16 -b {self._batch_size} "
            f"-hq {shape['hq']} -hk {shape['hkv']} -sq {self._seq_len} -sk {self._seq_len} "
            f"-d {shape['dqk']} -dv {shape['dv']} "
            f"--window-size-left {window_left} --window-size-right {window_right} "
            f"--metric {self._metric}"
        )
        if fn == "fwd_varlen":
            args += " -equal_seqlens"
        if sink:
            args += " -sink"
        return args

    def parse_stdout(self, stdout: str) -> float:
        # Expected output (4 lines):
        #   [0] "[1/1] <model> B=... HQ=... ..."   (progress)
        #   [1] "bench_mha:"
        #   [2] "model  BATCH  HQ  HK  N_CTX_Q  N_CTX_K  D_HEAD  D_HEAD_V  ..."   (header)
        #   [3] "0  <model>  <b>  <hq>  <hk>  <sq>  <sk>  ...  <value>"   (data)
        lines = [line.split() for line in stdout.strip().splitlines() if line.strip()]
        if len(lines) < 4:
            raise ValueError(
                f"Unexpected MHA bench output: expected at least 4 lines, got {len(lines)}"
            )
        if lines[1] != ["bench_mha:"]:
            raise ValueError(f"Unexpected MHA bench output: second line {lines[1]!r}")
        data = lines[3]
        if len(data) < 15:
            raise ValueError(f"Unexpected MHA bench data line: {data!r}")
        return float(data[-1])

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "hq": shape["hq"],
            "hkv": shape["hkv"],
            "dqk": shape["dqk"],
            "dv": shape["dv"],
            "mha_layout": self._mha_layout,
            "sink": bool(shape.get("sink", False)),
            "sliding_window": shape.get("sliding_window_left", None),
            self._metric: bench_result,
        }


class MlaKernelHandler(KernelHandler):
    """Handler for MLA decode forward benchmarks (bench_mla_decode.py)."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hq", "hkv"])
            result.append(s)
        return result

    def build_args(self) -> str:
        return (
            f"--model {MLA_BENCH_MODELS[self._model]} --dtype bf16 "
            f"--tensor-parallelism {self._tp} "
            f"-b {self._batch_size} --seqlen {self._seq_len} -equal_seqlens -causal"
        )

    def parse_stdout(self, stdout: str) -> float:
        lines = [line.split() for line in stdout.strip().splitlines() if line.strip()]
        if len(lines) < 3:
            raise ValueError(
                f"Unexpected MLA bench output: expected at least 3 lines, got {len(lines)}"
            )
        if lines[0] != ["bench_mla_decode:"]:
            raise ValueError(f"Unexpected MLA bench output: first line {lines[0]!r}")
        data = lines[2]
        if len(data) < 10:
            raise ValueError(f"Unexpected MLA bench data line: {data!r}")
        # Columns: row_idx, model, B, H, S, kv_lora_rank, qk_rope_head_dim,
        #          rotary_dim, num_kv_splits, <time>.
        # The benchmark takes the head count from model_configs.json, so check
        # it against the head count from model_shapes.json.
        if int(float(data[3])) != self._shape["hq"]:
            raise ValueError(
                f"MLA bench head count H={data[3]} doesn't match hq={self._shape['hq']}"
            )
        return float(data[9])

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "hq": shape["hq"],
            "hkv": shape["hkv"],
            "dqk": shape["dqk"],
            "dv": shape["dv"],
            self._metric: bench_result,
        }


class SparseMqaKernelHandler(KernelHandler):
    """Handler for DeepSeek-V4 sparse MQA decode benchmarks."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hq"])
            result.append(s)
        return result

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        hkv = int(shape.get("hkv", 1))
        dqk = int(shape["dqk"])
        dv = int(shape.get("dv", dqk))
        if hkv != 1 or dv != dqk:
            return (
                "the sparse MQA bench needs hkv=1 and dv=dqk; "
                f"this shape has hkv={hkv}, dqk={dqk}, dv={dv}"
            )
        return None

    def seq_lens_for(self, shape: ShapeDict, seq_lens: list[int]) -> list[int]:
        # Only a shape with compress_ratio depends on seq_len.
        return seq_lens if "compress_ratio" in shape else seq_lens[:1]

    def _key_lens(self) -> tuple[int, int]:
        """Return the window and compressed key counts for this seq_len."""
        shape = self._shape
        if "compress_ratio" not in shape:
            return int(shape["kv_len"]), int(shape["extra_len"])
        extra = self._seq_len // int(shape["compress_ratio"])
        # extra_len, if set, is the top-k cap.
        if "extra_len" in shape:
            extra = min(extra, int(shape["extra_len"]))
        return min(self._seq_len, int(shape["kv_len"])), extra

    def release(self) -> None:
        # The bench script caches the tensors of all shapes here.
        SPARSE_MQA_INPUT_CACHE.clear()

    def build_args(self) -> str:
        shape = self._shape
        kv_len, extra_len = self._key_lens()
        return (
            f"--shape {self._batch_size} {shape['hq']} {shape['dqk']} {kv_len} "
            f"--providers {SPARSE_MQA_PROVIDERS[arch_info.get_arch()]} --pool paged "
            f"--page {shape.get('page', 64)} --extra-len {extra_len} "
            f"--extra-page {shape.get('extra_page', 64)} "
            f"--metric {self._metric} --timer profiler"
        )

    def parse_stdout(self, stdout: str) -> float:
        result = _last_number(stdout, "sparse_mqa")
        if self._metric == "time":
            return result * 1e-3  # us -> ms
        if self._metric == "bandwidth":
            return result * 1e3  # TB/s -> GB/s
        return result

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        kv_len, extra_len = self._key_lens()
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": (
                self._seq_len if "compress_ratio" in shape else kv_len + extra_len
            ),
            "hq": shape["hq"],
            "hkv": shape.get("hkv", 1),
            "dqk": shape["dqk"],
            "dv": shape.get("dv", shape["dqk"]),
            "compress_ratio": shape.get("compress_ratio"),
            "kv_len": kv_len,
            "extra_len": extra_len,
            "page": shape.get("page", 64),
            "extra_page": shape.get("extra_page", 64),
            self._metric: bench_result,
        }


class SparseMqaPrefillKernelHandler(KernelHandler):
    """Handler for DeepSeek-V4 sparse MQA prefill (pa_prefill_sparse).

    The bench runs M = batch_size x seq_len queries. Each query attends to the
    window keys and to the compressed keys that the indexer selected. The
    bench draws ragged key counts, from a quarter of the maximum to the maximum.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hq"])
            result.append(s)
        return result

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        hkv = int(shape.get("hkv", 1))
        dqk = int(shape["dqk"])
        dv = int(shape.get("dv", dqk))
        if hkv != 1 or dqk != SPARSE_PREFILL_HEAD_DIM or dv != dqk:
            return (
                f"the sparse prefill bench needs hkv=1 and dqk=dv="
                f"{SPARSE_PREFILL_HEAD_DIM}; this shape has hkv={hkv}, "
                f"dqk={dqk}, dv={dv}"
            )
        return None

    def _dims(self) -> tuple[int, int, int]:
        """Return the number of queries, KV rows and the maximum keys per query."""
        shape = self._shape
        window = min(self._seq_len, int(shape["kv_len"]))
        extra = 0
        pool = self._M
        if "compress_ratio" in shape:
            ratio = int(shape["compress_ratio"])
            extra = self._seq_len // ratio
            # extra_len, if set, is the top-k cap.
            if "extra_len" in shape:
                extra = min(extra, int(shape["extra_len"]))
            pool += self._M // ratio
        return self._M, pool, window + extra

    def iteration_unsupported_reason(self) -> str | None:
        if self._dims()[2] < 1:
            return "the shape selects no keys"
        return None

    def build_args(self) -> str:
        queries, pool, topk = self._dims()
        return (
            "--shapes prefill --no-check --backends pa_prefill_sparse "
            f"--prefill_cfgs {queries},{self._shape['hq']},{pool},{topk}"
        )

    def parse_stdout(self, stdout: str) -> float:
        # The last table row holds the run: | Q | H | Kv | topk | ... |
        rows = [
            [cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in stdout.splitlines()
            if line.lstrip().startswith("|")
        ]
        header = next((r for r in rows if r and r[0] == "Q"), None)
        if header is None or len(rows) < 3:
            raise ValueError(f"Unexpected sparse prefill bench output: {stdout!r}")
        column = {
            "time": "pa_prefill_sparse ms",
            "throughput": "pa_prefill_sparse TFLOPS",
            "bandwidth": "pa_prefill_sparse GB/s",
        }[self._metric]
        value = rows[-1][header.index(column)]
        if re.search(r"\b(nan|inf)\b", value, re.IGNORECASE):
            raise ValueError(f"Invalid sparse prefill bench value: {value!r}")
        return float(value)

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        queries, pool, topk = self._dims()
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "hq": shape["hq"],
            "dqk": shape["dqk"],
            "compress_ratio": shape.get("compress_ratio"),
            "kv_len": shape["kv_len"],
            "extra_len": shape.get("extra_len"),
            "topk": topk,
            self._metric: bench_result,
        }


class MoeSituEpilogueKernelHandler(KernelHandler):
    """Handler for the merged MoE SiTU epilogue (Kimi-K3).

    The kernel applies SiTU to the shared expert and splits the merged
    projection into the shared output, the router logits and the routed latent.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            # The shared expert is column parallel. The router and the routed
            # latent are replicated on each rank.
            self._shard_keys(s, ["shared_intermediate_size"])
            result.append(s)
        return result

    def build_args(self) -> str:
        shape = self._shape
        return (
            f"--m {self._M} "
            f"--shared-intermediate-size {shape['shared_intermediate_size']} "
            f"--num-experts {shape['num_experts']} "
            f"--routed-latent-size {shape['routed_latent_size']}"
        )

    def parse_stdout(self, stdout: str) -> float:
        # The bench prints a table of microseconds. The last column is the value.
        return _last_number(stdout, "moe_situ_epilogue") * 1e-3  # us -> ms

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "shared_intermediate_size": shape["shared_intermediate_size"],
            "experts": shape["num_experts"],
            "routed_latent_size": shape["routed_latent_size"],
            self._metric: bench_result,
        }


class TopkKernelHandler(KernelHandler):
    """Handler for the top-k of the DeepSeek-V4 indexer (bench_topk.py).

    One row for each sequence, with seq_len // compress_ratio candidates (a
    decode step).
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        # The indexer is replicated on each rank.
        return [shape.copy() for shape in shapes]

    def _dims(self) -> tuple[int, int, int]:
        """Return the rows, the candidates and the top-k of the bench."""
        shape = self._shape
        n = max(self._seq_len // int(shape["compress_ratio"]), 1)
        # The indexer cannot select more keys than it has.
        return self._batch_size, n, min(int(shape["topk"]), n)

    def build_args(self) -> str:
        rows, n, topk = self._dims()
        return f"--shape {rows} {n} --topk {topk} --metric {self._metric}"

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "topk")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        rows, n, topk = self._dims()
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": rows,
            "N": n,
            "topk": topk,
            "compress_ratio": int(self._shape["compress_ratio"]),
            self._metric: bench_result,
        }


class MoeRoutingKernelHandler(KernelHandler):
    """Handler for the full MoE routing (bench_moe_routing.py).

    It times the score function, the top-k and the sort of the tokens by expert.
    The router GEMM and the hash routing layers are not part of it.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        # The router is replicated on each rank.
        return [shape.copy() for shape in shapes]

    def _score_mode(self) -> str:
        return str(self._shape.get("score_mode", "softmax"))

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        if shape.get("score_mode", "softmax") == "softmax" and shape.get("bias"):
            return "a selection bias needs score_mode sigmoid or sqrtsoftplus"
        return None

    def build_args(self) -> str:
        shape = self._shape
        args = (
            f"-M {self._M} -N {shape['N']} --topk {shape['topk']} "
            f"--score-mode {self._score_mode()} "
            f"--dtype {shape.get('dtype', 'fp32')} "
            f"--routed-scaling-factor {shape.get('routed_scaling_factor', 1.0)}"
        )
        if shape.get("bias", False):
            args += " --bias"
        if shape.get("renorm", False):
            args += " --renorm"
        return args

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "moe_routing")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "N": shape["N"],
            "topk": shape["topk"],
            "score_mode": self._score_mode(),
            "bias": bool(shape.get("bias", False)),
            "renorm": bool(shape.get("renorm", False)),
            "routed_scaling_factor": shape.get("routed_scaling_factor", 1.0),
            self._metric: bench_result,
        }


class IndexerLogitsKernelHandler(KernelHandler):
    """Base handler for the DeepSeek-V4 indexer logits (one decode step).

    The indexer scores seq_len // compress_ratio compressed keys for each of
    the tokens_per_seq query tokens of a sequence. Its heads are replicated, so
    the tool does not divide them by TP.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        return [shape.copy() for shape in shapes]

    def _q_len(self) -> int:
        return int(self._shape.get("tokens_per_seq", 1))

    def _kv_len(self) -> int:
        """Return the keys for each sequence. It is never below the query length."""
        keys = self._seq_len // int(self._shape["compress_ratio"])
        return max(keys, self._q_len(), 1)

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "num_heads_q": shape["num_heads_q"],
            "head_dim": shape["head_dim"],
            "compress_ratio": shape["compress_ratio"],
            "q_len": self._q_len(),
            "kv_len": self._kv_len(),
            self._metric: bench_result,
        }


class Fp8MqaLogitsKernelHandler(IndexerLogitsKernelHandler):
    """Handler for the FP8 indexer logits (bench_fp8_mqa_logits.py)."""

    def build_args(self) -> str:
        shape = self._shape
        return (
            f"--batch_size {self._batch_size} --seq_q_l {self._q_len()} "
            f"--seq_kv_l {self._kv_len()} --num_heads_q {shape['num_heads_q']} "
            f"--head_dim {shape['head_dim']} --metric {self._metric}"
        )

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "fp8_mqa_logits")


class PaMqaLogitsMxfp4KernelHandler(IndexerLogitsKernelHandler):
    """Handler for the paged MXFP4 indexer logits (bench_pa_mqa_logits_mxfp4.py)."""

    def build_args(self) -> str:
        shape = self._shape
        return (
            f"--batch {self._batch_size} --q-len {self._q_len()} "
            f"--kv-len {self._kv_len()} --heads {shape['num_heads_q']} "
            f"--head-size {shape['head_dim']} --json"
        )

    def parse_stdout(self, stdout: str) -> float:
        # The bench prints one JSON line. "uniq_tbs" is the unique bytes moved.
        lines = [line for line in stdout.splitlines() if line.startswith("{")]
        if not lines:
            raise ValueError("The pa_mqa_logits_mxfp4 bench printed no JSON row")
        row = json.loads(lines[-1])["rows"][-1]
        if "err_msg" in row:
            raise ValueError(f"The pa_mqa_logits_mxfp4 bench failed: {row['err_msg']}")
        if self._metric == "time":
            return float(row["us"]) * 1e-3  # us -> ms
        if self._metric == "bandwidth":
            return float(row["uniq_tbs"]) * 1e3  # TB/s -> GB/s
        return float(row["tflops"])


class KvCompressorKernelHandler(KernelHandler):
    """Handler for the DeepSeek-V4 fused KV compressor.

    The bench runs M = batch_size x seq_len tokens in one launch. It has tuned
    variants only for the compress ratios in KV_COMPRESSOR_VARIANTS.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        return [shape.copy() for shape in shapes]

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        ratios = sorted(
            int(v["compress_ratio"]) for v in KV_COMPRESSOR_VARIANTS.values()
        )
        ratio = int(shape["compress_ratio"])
        head_dim = int(shape["head_dim"])
        if ratio not in ratios:
            return (
                f"the compressor bench has variants for compress ratios {ratios}; "
                f"this shape has compress_ratio={ratio}"
            )
        if head_dim != KV_COMPRESSOR_HEAD_DIM:
            return (
                f"the compressor bench supports only head_dim={KV_COMPRESSOR_HEAD_DIM}; "
                f"this shape has head_dim={head_dim}"
            )
        return None

    def build_args(self) -> str:
        return f"--variant cr{self._shape['compress_ratio']} --tokens {self._M}"

    def parse_stdout(self, stdout: str) -> float:
        lines = [line for line in stdout.splitlines() if line.strip()]
        # Row: tokens, single (us), 2-stage (us), single GB/s, us/token, speedup.
        last_line = lines[-1] if lines else ""
        values = last_line.split()
        error = f"Unexpected compressor bench output: {last_line!r}"
        if len(values) != 6:
            raise ValueError(error)
        try:
            if self._metric == "time":
                return float(values[1]) * 1e-3  # us -> ms
            return float(values[3])  # GB/s
        except ValueError as exc:
            raise ValueError(error) from exc

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "compress_ratio": shape["compress_ratio"],
            "head_dim": shape["head_dim"],
            self._metric: bench_result,
        }


class MhcKernelHandler(KernelHandler):
    """Handler for DeepSeek-V4 manifold-constrained hyper-connections."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        return [shape.copy() for shape in shapes]

    def build_args(self) -> str:
        shape = self._shape
        return (
            f"-M {self._M} -n {shape['n']} -C {shape['C']} "
            f"--op {shape['op']} --dtype bf16 --metric {self._metric}"
        )

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "mhc")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "n": shape["n"],
            "C": shape["C"],
            "mhc_op": shape["op"],
            self._metric: bench_result,
        }


class MhcFusedPostPreKernelHandler(MhcKernelHandler):
    """Handler for the fused delayed mHC seam (post of layer i, pre of layer i+1)."""

    def build_args(self) -> str:
        shape = self._shape
        return (
            f"-M {self._M} -n {shape['n']} -C {shape['C']} "
            f"--mode {shape.get('mode', 'post')} --metric {self._metric}"
        )

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "n": shape["n"],
            "C": shape["C"],
            "mhc_mode": shape.get("mode", "post"),
            self._metric: bench_result,
        }


class KdaAttentionKernelHandler(KernelHandler):
    """Handler for Kimi Delta Attention prefill and decode benchmarks."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hq"])
            result.append(s)
        return result

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        dqk = int(shape["dqk"])
        dv = int(shape["dv"])
        if self._kernel == "kda_attention_prefill":
            if dqk == dv == KDA_PREFILL_HEAD_DIM:
                return None
            return (
                "the KDA prefill bench supports only "
                f"dqk=dv={KDA_PREFILL_HEAD_DIM}; this shape has dqk={dqk}, dv={dv}"
            )
        if dv != dqk:
            return (
                "the KDA decode bench needs dv=dqk; "
                f"this shape has dqk={dqk}, dv={dv}"
            )
        return None

    def _tokens(self) -> int:
        """Prefill sequence length, or decode tokens per sequence per step."""
        if self._kernel == "kda_attention_prefill":
            return self._seq_len
        return int(self._shape.get("tokens_per_seq", 1))

    def build_args(self) -> str:
        shape = self._shape
        common = (
            f"--batch_sizes {self._batch_size} --seq_lens {self._tokens()} "
            f"--num_heads {shape['hq']} --backends gluon"
        )
        if self._kernel == "kda_attention_prefill":
            metric = "throughput" if self._metric == "bandwidth" else self._metric
            return f"{common} --metric {metric} --forward-only"
        return (
            f"{common} --head_dim {shape['dqk']} -metric {self._metric} "
            "--gate --paged --state_dtype fp32 --dtype bf16 --no-spread"
        )

    def parse_stdout(self, stdout: str) -> float:
        result = _last_number(stdout, "KDA")
        if self._metric == "time":
            return result * 1e-3  # us -> ms
        return result * 1e3  # TB/s -> GB/s

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._tokens(),
            "hq": shape["hq"],
            "dqk": shape["dqk"],
            "dv": shape["dv"],
            self._metric: bench_result,
        }


class AttnResKernelHandler(KernelHandler):
    """Handler for Kimi attention-residual benchmarks."""

    # Shape field and the bench_attn_res.py flag it enables.
    _FUSION_FLAGS = (
        ("add_hidden", "--add-hidden"),
        ("add_hidden2", "--add-hidden2"),
        ("close_block", "--close-block"),
        ("onorm", "--onorm"),
    )

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        return [shape.copy() for shape in shapes]

    def build_args(self) -> str:
        shape = self._shape
        op = str(shape.get("op", "gate"))
        args = (
            f"-N {self._M} -D {shape['D']} -L {shape['L']} "
            f"--op {op} --metric {self._metric} --dtype bf16"
        )
        if op == "fwd":
            args += f" --layout {shape.get('layout', 'packed')}"
        for field, flag in self._FUSION_FLAGS:
            if shape.get(field):
                args += f" {flag}"
        return args

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "attn_res")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        op = str(shape.get("op", "gate"))
        row: ResultRow = {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "D": shape["D"],
            "L": shape["L"],
            "attn_res_op": op,
        }
        # Only the forward op has a layout. Fusion flags select different
        # kernels. Keep them in the row to tell the variants apart.
        if op == "fwd":
            row["layout"] = shape.get("layout", "packed")
        for field, _ in self._FUSION_FLAGS:
            row[field] = bool(shape.get(field))
        row[self._metric] = bench_result
        return row


class CausalConv1dPrefillKernelHandler(KernelHandler):
    """Handler for the short causal conv of KDA and Gated DeltaNet (prefill).

    The conv runs on q, k and v together: 2 x k_dim + v_dim channels. The tool
    splits the channels over TP.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            keys = ["k_dim", "v_dim"] + (["row_stride"] if "row_stride" in s else [])
            self._shard_keys(s, keys)
            result.append(s)
        return result

    @staticmethod
    def _row_stride(shape: ShapeDict) -> int:
        """Return the row stride of x. It is the channel count if not set."""
        channels = 2 * int(shape["k_dim"]) + int(shape["v_dim"])
        return max(int(shape.get("row_stride", channels)), channels)

    def build_args(self) -> str:
        shape = self._shape
        seqlens = " ".join([str(self._seq_len)] * self._batch_size)
        return (
            f"--seqlens {seqlens} --k-dim {shape['k_dim']} --v-dim {shape['v_dim']} "
            f"--row-stride {self._row_stride(shape)} --one-path "
            f"--metric {self._metric}"
        )

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "causal_conv1d_prefill")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "k_dim": shape["k_dim"],
            "v_dim": shape["v_dim"],
            "row_stride": self._row_stride(shape),
            self._metric: bench_result,
        }


class GatedDeltaNetKernelHandler(KernelHandler):
    """Handler for fused Qwen Gated DeltaNet prefill and decode benchmarks."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hk"])
            result.append(s)
        return result

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        hk = int(shape["hk"])
        hv = hk * int(shape.get("ratio", 2))
        dqk = int(shape["dqk"])
        dv = int(shape.get("dv", dqk))
        if self._kernel == "gated_delta_net_decode":
            if dv == dqk:
                return None
            return f"the decode bench needs dv=dqk; this shape has dqk={dqk}, dv={dv}"
        supported = (
            GDN_PREFILL_K_HEADS,
            GDN_PREFILL_V_HEADS,
            GDN_PREFILL_HEAD_DIM,
            GDN_PREFILL_HEAD_DIM,
        )
        if (hk, hv, dqk, dv) == supported:
            return None
        return (
            "the fused prefill kernel supports only "
            f"hk={supported[0]}, hv={supported[1]}, dqk=dv={supported[2]} per GPU; "
            f"this shape has hk={hk}, hv={hv}, dqk={dqk}, dv={dv} at TP={self._tp}"
        )

    def iteration_unsupported_reason(self) -> str | None:
        if self._kernel != "gated_delta_net_prefill":
            return None
        tokens = self._M
        if (
            GDN_PREFILL_MIN_TOKENS <= tokens <= GDN_PREFILL_MAX_TOKENS
            and self._batch_size <= GDN_PREFILL_MAX_BATCH
        ):
            return None
        return (
            "the fused prefill kernel covers "
            f"{GDN_PREFILL_MIN_TOKENS}-{GDN_PREFILL_MAX_TOKENS} tokens "
            f"(batch_size x seq_len) and batch_size <= {GDN_PREFILL_MAX_BATCH}"
        )

    def build_args(self) -> str:
        shape = self._shape
        common = f"--num-k-heads {shape['hk']} --head-dim {shape['dqk']}"
        if self._kernel == "gated_delta_net_prefill":
            return f"--shapes {self._batch_size}x{self._seq_len} {common}"

        args = (
            f"--batch {self._batch_size} {common} "
            f"--ratio {shape.get('ratio', 2)} "
            f"--layout {shape.get('layout', 'flat')} "
            f"--slots {shape.get('slots', 512)} "
            f"--state-dtype {shape.get('state_dtype', 'fp32')}"
        )
        if not shape.get("fp8", False):
            args += " --no-fp8"
        return args

    def parse_stdout(self, stdout: str) -> float:
        lines = [line for line in stdout.splitlines() if line.strip()]
        is_prefill = self._kernel == "gated_delta_net_prefill"
        if is_prefill and "(uncovered)" in lines[-1]:
            raise ValueError(
                "The fused prefill kernel has no tile for "
                f"batch={self._batch_size}, tokens={self._M}. It covers "
                f"{GDN_PREFILL_MIN_TOKENS}-{GDN_PREFILL_MAX_TOKENS} tokens "
                f"and batch <= {GDN_PREFILL_MAX_BATCH}."
            )
        values = lines[-1].split()
        # Prefill rows: batch, seqlen, tokens, tile, us, Mtok/s, TB/s, %peak.
        # Decode rows: batch, us, GB moved, TB/s, %peak.
        if len(values) != (8 if is_prefill else 5):
            raise ValueError(f"Unexpected Gated DeltaNet bench output: {lines[-1]!r}")
        try:
            if self._metric == "time":
                return float(values[-4]) * 1e-3  # us -> ms
            return float(values[-2]) * 1e3  # TB/s -> GB/s
        except (IndexError, ValueError) as error:
            raise ValueError(
                f"Unexpected Gated DeltaNet bench output: {lines[-1]!r}"
            ) from error

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        ratio = int(shape.get("ratio", 2))
        is_decode = self._kernel == "gated_delta_net_decode"
        row: ResultRow = {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": 1 if is_decode else self._seq_len,
            "hk": shape["hk"],
            "hv": int(shape["hk"]) * ratio,
            "dqk": shape["dqk"],
            "dv": shape.get("dv", shape["dqk"]),
        }
        # The prefill kernel has one fixed (interleaved) QKVZ layout.
        if is_decode:
            row["layout"] = shape.get("layout", "flat")
            row["state_dtype"] = shape.get("state_dtype", "fp32")
            row["fp8"] = bool(shape.get("fp8", False))
            row["slots"] = shape.get("slots", 512)
        row[self._metric] = bench_result
        return row


class GatedDeltaRulePrefillKernelHandler(KernelHandler):
    """Handler for the non-fused Gated DeltaNet prefill.

    It runs chunk_gated_delta_rule_opt_vk. The fused QKVZ prefill kernel
    (gated_delta_net_prefill) fixes the head counts. This bench takes them from
    the shape, so it covers the other TP ranks and Qwen3.5 sizes. It runs the
    Triton backend only and reports the wall time of the whole block (K1..K6).
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hk"])
            result.append(s)
        return result

    def _num_v_heads(self, shape: ShapeDict) -> int:
        return int(shape["hk"]) * int(shape.get("ratio", 2))

    def build_args(self) -> str:
        shape = self._shape
        return (
            f"--t {self._seq_len} --n {self._batch_size} "
            f"--num-k-heads {shape['hk']} --num-v-heads {self._num_v_heads(shape)} "
            f"--head-dim-k {shape['dqk']} --head-dim-v {shape.get('dv', shape['dqk'])} "
            "--backends triton --summary-only --summary-metrics 'wall total'"
        )

    def parse_stdout(self, stdout: str) -> float:
        # The summary row ends with the wall time in us.
        return _last_number(stdout, "gated_delta_rule_prefill") * 1e-3  # us -> ms

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "hk": shape["hk"],
            "hv": self._num_v_heads(shape),
            "dqk": shape["dqk"],
            "dv": shape.get("dv", shape["dqk"]),
            self._metric: bench_result,
        }


class FusedClampActMulKernelHandler(KernelHandler):
    """Handler for SwiGLU with clamp (bench_fused_clamp_act_mul.py)."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["N"])
            result.append(s)
        return result

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        n = int(shape["N"])
        if n % CLAMP_ACT_MUL_N_MULTIPLE:
            return (
                f"the bench needs N to be a multiple of {CLAMP_ACT_MUL_N_MULTIPLE}; "
                f"this shape has N={n} at TP={self._tp}"
            )
        return None

    def _rows(self) -> int:
        """Return the rows of the bench: one per token and per selected expert."""
        return self._M * int(self._shape.get("topk", 1))

    def build_args(self) -> str:
        shape = self._shape
        return (
            f"--shape {self._rows()} {shape['N']} "
            f"--swiglu-limit {shape['swiglu_limit']} "
            f"--quant {shape.get('quant', 'none')} --weighted 0 "
            f"--metric {self._metric}"
        )

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "fused_clamp_act_mul")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": None,
            "seq_len": None,
            "M": self._M,
            "N": shape["N"],
            "topk": int(shape.get("topk", 1)),
            "swiglu_limit": f"{float(shape['swiglu_limit']):g}",
            "quant": shape.get("quant", "none"),
            self._metric: bench_result,
        }


class Dsv4QnormRopeKvInsertKernelHandler(KernelHandler):
    """Handler for the DeepSeek-V4 Q/KV producer (norm, RoPE, quant, insert).

    The bench has the variants of the Q pack. fused: the producer emits the
    a8w8 Q pair. unfused: it writes only the bf16 Q. split: the unfused producer
    and the standalone Q pack.
    """

    VARIANTS = ("fused", "unfused", "split")
    # The attention kernel needs a head count that is a multiple of this.
    HEAD_PAD = 16

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hq"])
            result.append(s)
        return result

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        variant = shape.get("variant", "fused")
        if variant not in self.VARIANTS:
            return f"the variant must be one of {self.VARIANTS}; got {variant!r}"
        return None

    def _padded_heads(self) -> int:
        heads = int(self._shape["hq"])
        return max(self.HEAD_PAD, -(-heads // self.HEAD_PAD) * self.HEAD_PAD)

    def build_args(self) -> str:
        shape = self._shape
        args = (
            f"--tokens {self._M} --heads {shape['hq']} "
            f"--padded-heads {self._padded_heads()} "
            f"--variant {shape.get('variant', 'fused')}"
        )
        if not shape.get("write_q", True):
            args += " --no-write-q"
        return args

    def parse_stdout(self, stdout: str) -> float:
        # Last row: tokens, microseconds, GB/s.
        lines = [line for line in stdout.splitlines() if line.strip()]
        values = lines[-1].split() if lines else []
        error = f"Unexpected DeepSeek-V4 producer bench output: {lines[-1:]!r}"
        if len(values) != 3:
            raise ValueError(error)
        try:
            if self._metric == "time":
                return float(values[1]) * 1e-3  # us -> ms
            return float(values[2])  # GB/s
        except ValueError as exc:
            raise ValueError(error) from exc

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "hq": shape["hq"],
            "variant": shape.get("variant", "fused"),
            "write_q": bool(shape.get("write_q", True)),
            self._metric: bench_result,
        }


class Dsv4KCacheKernelHandler(KernelHandler):
    """Handler for the DeepSeek-V4 paged K-cache writer and reader.

    The bench times both ops in one run. The record follows the arch: gfx950
    uses the 584 B packed record. The others use the 640 B aligned record of
    the gfx1250 provider of sparse_mqa.
    """

    RECORD_BYTES = {"gfx950": 584}
    DEFAULT_RECORD_BYTES = 640
    OPS = ("insert", "gather")

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        # One KV head, replicated on each rank.
        return [shape.copy() for shape in shapes]

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        op = shape.get("op", "insert")
        if op not in self.OPS:
            return f"the op must be one of {self.OPS}; got {op!r}"
        return None

    def build_args(self) -> str:
        rec = self.RECORD_BYTES.get(arch_info.get_arch(), self.DEFAULT_RECORD_BYTES)
        return f"--reqs {self._batch_size} --seqs {self._seq_len} --rec {rec}"

    def parse_stdout(self, stdout: str) -> float:
        # Last row: rec, seq, write us, write GB/s, read us, read GB/s.
        lines = [line for line in stdout.splitlines() if line.strip()]
        values = lines[-1].split() if lines else []
        error = f"Unexpected DeepSeek-V4 K-cache bench output: {lines[-1:]!r}"
        if len(values) != 6:
            raise ValueError(error)
        first = 2 if self._shape.get("op", "insert") == "insert" else 4
        try:
            if self._metric == "time":
                return float(values[first]) * 1e-3  # us -> ms
            return float(values[first + 1])  # GB/s
        except ValueError as exc:
            raise ValueError(error) from exc

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "op": shape.get("op", "insert"),
            "record_bytes": self.RECORD_BYTES.get(
                arch_info.get_arch(), self.DEFAULT_RECORD_BYTES
            ),
            self._metric: bench_result,
        }


class FusedQkNormRopeKernelHandler(KernelHandler):
    """Handler for the fused Q/K norm + partial RoPE (Qwen3.5 full attention).

    On each rank, the kernel needs QK_NORM_ROPE_Q_HEADS query heads, one KV
    head, head dim 256 and rotary dim 64.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hq", "hkv"])
            result.append(s)
        return result

    def unsupported_reason(self, shape: ShapeDict) -> str | None:
        hq, hkv = int(shape["hq"]), int(shape["hkv"])
        head_dim = int(shape["head_dim"])
        rotary_dim = int(shape["rotary_dim"])
        if (hq, hkv, head_dim, rotary_dim) != (
            QK_NORM_ROPE_Q_HEADS,
            1,
            QK_NORM_ROPE_HEAD_DIM,
            QK_NORM_ROPE_ROTARY_DIM,
        ):
            return (
                f"the fused kernel needs {QK_NORM_ROPE_Q_HEADS} query heads, 1 KV "
                f"head, head_dim={QK_NORM_ROPE_HEAD_DIM} and "
                f"rotary_dim={QK_NORM_ROPE_ROTARY_DIM} on each GPU; this shape "
                f"has hq={hq}, hkv={hkv}, head_dim={head_dim}, "
                f"rotary_dim={rotary_dim} at TP={self._tp}"
            )
        return None

    def build_args(self) -> str:
        return f"-M {self._M} --metric {self._metric}"

    def parse_stdout(self, stdout: str) -> float:
        return _last_number(stdout, "fused_qk_norm_rope")

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "hq": shape["hq"],
            "hkv": shape["hkv"],
            "head_dim": shape["head_dim"],
            "rotary_dim": shape["rotary_dim"],
            self._metric: bench_result,
        }


class FusedSigmoidMulKernelHandler(KernelHandler):
    """Handler for the fused x * sigmoid(gate) (Kimi-K3 MLA output gate).

    The row width is num_heads x head_dim. The gate can be a slice of a wider
    row (the merged q_a, kv_a and gate projection). row_prefix is the width of
    the replicated columns before the gate.
    """

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["num_heads"])
            result.append(s)
        return result

    @staticmethod
    def _width(shape: ShapeDict) -> int:
        return int(shape["num_heads"]) * int(shape["head_dim"])

    def build_args(self) -> str:
        shape = self._shape
        width = self._width(shape)
        args = f"-N {self._M} -D {width} --provider fused --metric {self._metric}"
        if "row_prefix" in shape:
            row_stride = int(shape["row_prefix"]) + width
            args += f" --layout strided --row_stride {row_stride}"
        return args

    def parse_stdout(self, stdout: str) -> float:
        result = _last_number(stdout, "fused_sigmoid_mul")
        return result * 1e-3 if self._metric == "time" else result  # us -> ms

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "M": self._M,
            "N": self._width(shape),
            "row_prefix": shape.get("row_prefix"),
            self._metric: bench_result,
        }


class UnifiedAttnKernelHandler(KernelHandler):
    """Handler for unified attention benchmarks (bench_unified_attention.py)."""

    def get_tp_shapes(self, shapes: list[ShapeDict]) -> list[ShapeDict]:
        result = []
        for shape in shapes:
            s = shape.copy()
            self._shard_keys(s, ["hq", "hkv"])
            result.append(s)
        return result

    def build_args(self) -> str:
        shape = self._shape
        sliding_window = shape.get("sliding_window", None)
        args = (
            f"-b {self._batch_size} -hq {shape['hq']} -hk {shape['hkv']} "
            f"-d {shape['dqk']} -dv {shape['dv']} -sq {self._seq_len} -sk {self._seq_len} "
            f"--metric {self._metric}"
        )
        # A shape without block_size uses bench_unified_attention's own default.
        block_size = shape.get("block_size")
        if block_size is not None:
            args += f" -block_size {int(block_size)}"
        if sliding_window is not None:
            args += f" -sliding_window {sliding_window}"
        if shape.get("output_gate", False):
            args += " -output_gate"
        return args

    def parse_stdout(self, stdout: str) -> float:
        lines = [line.split() for line in stdout.strip().splitlines() if line.strip()]
        if len(lines) < 3:
            raise ValueError(
                f"Unexpected unified_attention bench output: expected at least 3 lines, got {len(lines)}"
            )
        data = lines[2]
        if len(data) < 10:
            raise ValueError(f"Unexpected unified_attention bench data line: {data!r}")
        return float(data[9])

    def build_result_row(self, bench_result: float | str) -> ResultRow:
        shape = self._shape
        block_size = shape.get("block_size")
        return {
            "Model": self._model,
            "Kernel": self._kernel,
            "batch_size": self._batch_size,
            "seq_len": self._seq_len,
            "hq": shape["hq"],
            "hkv": shape["hkv"],
            "dqk": shape["dqk"],
            "dv": shape["dv"],
            "sliding_window": shape.get("sliding_window", None),
            "block_size": (
                int(block_size) if block_size is not None else DEFAULT_BLOCK_SIZE
            ),
            "output_gate": shape.get("output_gate", False),
            self._metric: bench_result,
        }


_HANDLER_RULES: list[tuple[Callable[[str], bool], type[KernelHandler]]] = [
    # Before the broad "moe" rule: the name contains "moe".
    (lambda k: k == "moe_situ_epilogue", MoeSituEpilogueKernelHandler),
    (lambda k: k == "moe_routing", MoeRoutingKernelHandler),
    (lambda k: "moe" in k, MoeKernelHandler),
    (lambda k: k == "gemm_afp8wfp8", GemmAfp8Wfp8KernelHandler),
    (lambda k: "gemm" in k and "moe" not in k, GemmKernelHandler),
    (lambda k: k == "rmsnorm", RmsnormKernelHandler),
    (lambda k: k == "fused_rms_mxfp4_quant", FusedRmsMxfp4QuantKernelHandler),
    (
        lambda k: k == "fused_rms_gated_mxfp4_quant",
        FusedRmsGatedMxfp4QuantKernelHandler,
    ),
    (lambda k: k == "rope", RopeKernelHandler),
    (lambda k: k == "mha", MhaKernelHandler),
    (lambda k: k == "mla", MlaKernelHandler),
    (lambda k: k == "topk_indexer", TopkKernelHandler),
    (lambda k: k == "kv_compressor", KvCompressorKernelHandler),
    (lambda k: k == "fp8_mqa_logits", Fp8MqaLogitsKernelHandler),
    (lambda k: k == "pa_mqa_logits_mxfp4", PaMqaLogitsMxfp4KernelHandler),
    (lambda k: k == "mhc", MhcKernelHandler),
    (lambda k: k == "mhc_fused_post_pre", MhcFusedPostPreKernelHandler),
    (lambda k: k.startswith("kda_attention_"), KdaAttentionKernelHandler),
    (lambda k: k == "causal_conv1d_prefill", CausalConv1dPrefillKernelHandler),
    (lambda k: k == "attn_res", AttnResKernelHandler),
    (lambda k: k.startswith("gated_delta_net_"), GatedDeltaNetKernelHandler),
    (lambda k: k == "gated_delta_rule_prefill", GatedDeltaRulePrefillKernelHandler),
    (lambda k: k == "sparse_mqa", SparseMqaKernelHandler),
    (lambda k: k == "sparse_mqa_prefill", SparseMqaPrefillKernelHandler),
    (lambda k: k == "fused_clamp_act_mul", FusedClampActMulKernelHandler),
    (lambda k: k == "dsv4_qnorm_rope_kv_insert", Dsv4QnormRopeKvInsertKernelHandler),
    (lambda k: k == "dsv4_k_cache", Dsv4KCacheKernelHandler),
    (lambda k: k == "fused_qk_norm_rope", FusedQkNormRopeKernelHandler),
    (lambda k: k == "fused_sigmoid_mul", FusedSigmoidMulKernelHandler),
    (lambda k: k == "unified_attention", UnifiedAttnKernelHandler),
]


def _get_handler(kernel: str) -> KernelHandler:
    for rule, handler in _HANDLER_RULES:
        if rule(kernel):
            return handler()
    raise ValueError(f"Kernel {kernel} not supported")


def read_json(json_path: str) -> ModelShapesData:
    script_dir = os.path.dirname(os.path.realpath(__file__))
    full_path = os.path.join(script_dir, json_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(
            f"Required file not found: {json_path!r}. "
            f"bench_models.py depends on this file for model shape definitions. "
            f"Expected path: {full_path}"
        )
    with open(full_path, "r") as f:
        data: ModelShapesData = json.load(f)
    return data


def validate_result(value: float | str, handler: KernelHandler) -> float | str:
    # Time, throughput, and bandwidth are always positive. Zero or negative is
    # considered sentinel value.
    try:
        number = float(value)
    except (TypeError, ValueError):
        print(f"Non-numeric result on {handler.to_str()}: {value!r}")
        return "N/A"
    if not math.isfinite(number) or number <= 0:
        print(f"Invalid result on {handler.to_str()}: {value!r}")
        return "N/A"
    return value


def release_gpu_memory() -> None:
    """Free GPU memory that one kernel left behind.

    Caches in bench scripts are not freed here. Use KernelHandler.release().
    """
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def call_function(
    bench_fn: Callable[[list[str]], None], handler: KernelHandler
) -> float | str:
    stdout = io.StringIO()
    stderr = io.StringIO()
    result: float | str = "N/A"

    try:
        with (
            warnings.catch_warnings(record=True) as captured_warnings,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            bench_fn(shlex.split(handler.build_args()))
        warning_output = "".join(
            warnings.formatwarning(
                message=w.message,
                category=w.category,
                filename=w.filename,
                lineno=w.lineno,
                line=w.line,
            )
            for w in captured_warnings
        )
        if warning_output:
            # TODO: Replace this print statement with proper logging - warning.
            print(f"Warnings stream isn't empty: [{warning_output}]")
        stderr_output = stderr.getvalue()
        if stderr_output:
            # TODO: Replace this print statement with proper logging - error.
            print(f"Standard error stream isn't empty: [{stderr_output}]")
        # Stderr alone does not fail the call. Parse stdout first.
        try:
            result = validate_result(handler.parse_stdout(stdout.getvalue()), handler)
        except (ValueError, IndexError):
            if not stderr_output:
                raise
    except OutOfResources as e:
        # Parse the error message to extract required LDS and hardware limit.
        # Expected format: "out of resource: shared memory, Required: XXXX, Hardware limit: XXXX..."
        match = re.search(r"Required:\s*(\d+),\s*Hardware limit:\s*(\d+)", str(e))
        if match:
            required = int(match.group(1))
            hw_limit = int(match.group(2))
            ratio: float = required / hw_limit
            print(
                f"Out of LDS on {handler.to_str()}: {required} / {hw_limit} "
                f"({ratio:.1f}x)"
            )
        else:
            print(f"Out of resources while benchmarking {handler.to_str()}. {e}")

    except (Exception, SystemExit) as e:  # noqa: BLE001
        print(
            f"Unexpected error while benchmarking {handler.to_str()}. {type(e).__name__}: {e}"
        )

    # Close matplotlib figures to silence errors and avoid memory leaks.
    plt.close("all")
    return result


def print_and_save_results(
    results: list[ResultRow], metric: str, output_file: str
) -> None:
    # Every kernel can be skipped. An empty frame has no Model column.
    if not results:
        print("\nNo results: every selected kernel or shape was skipped.")
        return

    df = pd.DataFrame(results)

    # Exclude metric columns and float-valued columns from Int64 conversion.
    # routed_scaling_factor is a real float (1.5, 2.5). Any other numeric column
    # is cast only when every value is a whole number, as the cast fails on 1.5.
    metric_cols = {"time", "throughput", "bandwidth"}
    cols = df.select_dtypes(include="number").columns.difference(
        metric_cols | {"rope_total_flops", "routed_scaling_factor"}
    )
    cols = [c for c in cols if (df[c].dropna() % 1 == 0).all()]
    df[cols] = df[cols].astype("Int64")

    unit = {"time": "ms", "throughput": "tflops", "bandwidth": "GBps"}
    for m in metric_cols:
        if m in df.columns:
            df[f"{m}({unit[m]})"] = df.pop(m)
    if "rope_total_flops" in df.columns:
        df["total_flops(tflops)"] = df.pop("rope_total_flops")

    # Print results grouped by model and kernel
    for model, idf in df.groupby("Model"):
        print(f"\n=== Model: {model} ===")
        for kernel, jdf in idf.groupby("Kernel"):
            print(f"\nKernel: {kernel}")
            print(
                jdf.drop(columns=["Model", "Kernel"])
                .dropna(axis=1)
                .to_string(index=False)
            )

    if (df["Kernel"] == "rope").any():
        print(f"\n{ROPE_METRIC_NOTE}")

    if (df["Kernel"] == "mla").any():
        print(f"\n{MLA_METRIC_NOTE}")

    # Save results to CSV file
    output_path = (
        f"{os.path.join(os.path.dirname(os.path.realpath(__file__)), output_file)}.csv"
    )
    print(f"\nSaving results to {output_path}...\n")
    df.to_csv(output_path, index=False)


def run_benchmarks(
    data: ModelShapesData,
    batch_sizes: list[int],
    seq_lens: list[int],
    TP: int,
    gemm_layout: str,
    mha_layout: str,
    metric: str,
) -> list[ResultRow]:
    results: list[ResultRow] = []
    for model, kernels in data.items():
        print(f"Running benchmarks for {model}...")
        for kernel, shapes in kernels.items():

            if (
                any(s in kernel for s in ["fp4", "a4", "w4"])
                and not arch_info.is_fp4_avail()
            ):
                print(f"FP4 is not supported on this device. Skipping {kernel}.")
                continue

            # FP8xFP8 path, verified on gfx950 and gfx1250.
            # gfx942: FNUZ tensors, USE_FNUZ=False.
            # gfx1200/gfx1201: RDNA; this script is CDNA only.
            if kernel == "moe_op_gemm_a8w8" and arch_info.get_arch() not in (
                "gfx950",
                "gfx1250",
            ):
                print(
                    f"moe_op_gemm_a8w8 is not verified on this device. Skipping {kernel}."
                )
                continue

            if (
                kernel in ("gemm_afp8wfp8", "fp8_mqa_logits")
                and not arch_info.is_fp8_avail()
            ):
                print(f"FP8 is not supported on this device. Skipping {kernel}.")
                continue

            # bench_mla_decode.py hardcodes the DeepSeek-V3 MLA dimensions and
            # takes only the head count from model_configs.json. Run it only for
            # models with a model_configs.json entry in MLA_BENCH_MODELS.
            if kernel == "mla" and model not in MLA_BENCH_MODELS:
                print(
                    f"Skipping mla for model '{model}': "
                    "bench_mla_decode.py has no config for this model."
                )
                continue

            if kernel == "mhc" and metric == "throughput":
                print(
                    "Skipping mhc: throughput is not supported; "
                    "use --metric time or bandwidth."
                )
                continue

            if kernel == "pa_mqa_logits_mxfp4" and arch_info.get_arch() != "gfx950":
                print(f"{kernel} runs on gfx950 only. Skipping {kernel}.")
                continue

            # gfx1250 runs the v4_a8w8 provider and gfx950 runs v4_a16w8.
            if kernel == "sparse_mqa" and arch_info.get_arch() not in (
                SPARSE_MQA_PROVIDERS
            ):
                print(f"{kernel} runs on gfx950 and gfx1250 only. Skipping {kernel}.")
                continue

            if kernel.startswith("kda_attention_"):
                if arch_info.get_arch() not in ("gfx950", "gfx1250"):
                    print(f"KDA is not supported on this device. Skipping {kernel}.")
                    continue
                if metric == "throughput":
                    print(
                        f"Skipping {kernel}: TFLOPS throughput is not supported; "
                        "use --metric time or bandwidth."
                    )
                    continue

            if kernel == "fused_qk_norm_rope" and arch_info.get_arch() != "gfx950":
                print(f"{kernel} runs on gfx950 only. Skipping {kernel}.")
                continue

            if kernel == "attn_res" and metric == "throughput":
                print(
                    "Skipping attn_res: throughput is not supported; "
                    "use --metric time or bandwidth."
                )
                continue

            if kernel.startswith("gated_delta_net_"):
                if arch_info.get_arch() != "gfx950":
                    print(
                        "Fused Gated DeltaNet is not supported on this device. "
                        f"Skipping {kernel}."
                    )
                    continue
                if metric == "throughput":
                    print(
                        f"Skipping {kernel}: TFLOPS throughput is not supported; "
                        "use --metric time or bandwidth."
                    )
                    continue

            if metric not in KERNEL_METRICS.get(kernel, (metric,)):
                print(
                    f"Skipping {kernel}: the {metric} metric is not supported; "
                    f"use --metric {' or '.join(KERNEL_METRICS[kernel])}."
                )
                continue

            # MLA only reports time (ms)
            run_metric = "time" if kernel == "mla" else metric

            bench_fn = KERNEL_DICT[kernel]
            handler = _get_handler(kernel)

            handler.set_run(model, kernel, run_metric, gemm_layout, mha_layout, TP)
            tp_shapes = handler.get_tp_shapes(shapes)
            try:
                for shape in tp_shapes:
                    reason = handler.unsupported_reason(shape)
                    if reason is not None:
                        print(f"Skipping {kernel} for model '{model}': {reason}.")
                        continue
                    for batch_size in batch_sizes:
                        for seq_len in handler.seq_lens_for(shape, seq_lens):
                            handler.set_iteration(shape, batch_size, seq_len)
                            reason = handler.iteration_unsupported_reason()
                            if reason is not None:
                                print(
                                    f"Skipping {kernel} for model '{model}' at "
                                    f"batch_size={batch_size} seq_len={seq_len}: "
                                    f"{reason}."
                                )
                                continue
                            bench_result = call_function(bench_fn, handler)
                            results.append(handler.build_result_row(bench_result))
            finally:
                # Once per (model, kernel). A flush after every call slows a
                # long sweep.
                handler.release()
                release_gpu_memory()
    return results


def parse_arg_list(
    raw_values: list[str],
    parser: argparse.ArgumentParser,
    value_name: str = "Value",
) -> list[int]:
    """Parse a list of integers or start:stop:step ranges."""
    result = []
    for value in raw_values:
        if ":" in value:
            parts = value.split(":")
            if len(parts) != 3:
                parser.error(
                    f"Invalid range '{value}'. " "Ranges must be start:stop:step."
                )

            try:
                start, stop, step = map(int, parts)
            except ValueError:
                parser.error(f"Invalid integers in range '{value}'.")

            if start <= 0 or step <= 0:
                parser.error(f"Values must be positive in range '{value}'.")
            if start > stop:
                parser.error(f"Start must be <= stop in range '{value}'.")
            result.extend(range(start, stop + 1, step))
        else:
            try:
                val = int(value)
            except ValueError:
                parser.error(f"Invalid integer value '{value}'.")

            if val <= 0:
                parser.error(f"{value_name} must be positive.")
            result.append(val)

    return sorted(set(result))  # Remove duplicates and sort


def parse_args(
    available_models: list[str], available_kernels: list[str]
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model benchmarking tool",
        allow_abbrev=False,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--batch_size",
        type=str,
        nargs="+",
        default=["1"],
        help=(
            "Batch size(s) to sweep. Accepts:\n"
            "  Single value:            --batch_size 1\n"
            "  Multiple values:         --batch_size 1 2 4\n"
            "  Range start:stop:step:   --batch_size 1:8:2\n"
            "  Combinations of values and ranges are also accepted.\n"
            "Default: 1."
        ),
    )
    parser.add_argument(
        "--seq_len",
        type=str,
        nargs="+",
        default=["4096"],
        help=(
            "Sequence length(s) to sweep. Accepts:\n"
            "  Single value:            --seq_len 512\n"
            "  Multiple values:         --seq_len 256 512 1024\n"
            "  Range start:stop:step:   --seq_len 128:1024:128\n"
            "  Combinations of values and ranges are also accepted.\n"
            "For non-attention kernels, M = batch_size x seq_len is passed as M.\n"
            "Default: 4096."
        ),
    )
    parser.add_argument(
        "--TP",
        type=int,
        choices=[1, 2, 4, 8],
        default=8,
        help="Tensor parallel size. Default: 8.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=["throughput", "bandwidth", "time"],
        default="time",
        help=(
            "Metric to report (throughput=TFLOPS, bandwidth=GB/s, time=ms). Default: time. "
            "RoPE reports total flops (total floating-point operations) in a separate column (see note in output). "
            "MLA benchmark only reports time (ms). "
            "mhc, attn_res, KDA and Gated DeltaNet skip throughput. "
            "Other kernels skip a metric that their bench does not report "
            "(see KERNEL_METRICS)."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name filter: case-insensitive regex matched against model names "
            "(default: all models). "
            "e.g. 'llama3' to include only Llama3 family, "
            "'llama|qwen' to include both Llama and Qwen families, "
            "'^(?!.*deepseek)' to exclude DeepSeek family."
            f"\nAvailable models: {', '.join(available_models)}."
        ),
    )
    parser.add_argument(
        "--kernel",
        default=None,
        help=(
            "Kernel name filter: case-insensitive regex matched against kernel names "
            "(default: all kernels). "
            "e.g. 'gemm' to include any kernel name containing gemm, "
            "'moe|rmsnorm' for MoE and RMSNorm."
            f"\nAvailable kernels: {', '.join(available_kernels)}."
        ),
    )
    parser.add_argument(
        "--gemm_layout",
        type=str,
        choices=["TN", "TT", "NN", "NT"],
        default="TN",
        help="GEMM layout. Default: TN.",
    )
    parser.add_argument(
        "--mha_layout",
        type=str,
        choices=["bshd", "thd"],
        default="thd",
        help="Multi-head attention (MHA) layout (bshd or thd). Default: thd.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="bench_results",
        help="Name for the CSV output file. Default: bench_results.",
    )

    args = parser.parse_args()
    args.batch_size = parse_arg_list(args.batch_size, parser, value_name="Batch size")
    args.seq_len = parse_arg_list(args.seq_len, parser, value_name="Sequence length")

    return args


def filter_models_and_kernels(
    data: ModelShapesData,
    available_models: list[str],
    model_pattern: str | None,
    kernel_pattern: str | None,
) -> ModelShapesData | None:

    def _filter_by_regex(
        pattern: str, pattern_name: str, candidates: list[str]
    ) -> list[str]:
        try:
            pat = re.compile(pattern, re.IGNORECASE)
        except re.error:
            print(
                f"Invalid {pattern_name} regex: {pattern!r} - running all {pattern_name}s."
            )
            return candidates
        return [n for n in candidates if pat.search(n) is not None]

    if model_pattern is not None:
        matched_models = _filter_by_regex(model_pattern, "model", available_models)
        data = {m: data[m] for m in matched_models}
        if not data:
            print("There are no models after filtering by model name.")
            return None

    if kernel_pattern is not None:
        filtered: ModelShapesData = {}
        for m, kernels in data.items():
            matched_kernels = _filter_by_regex(
                kernel_pattern, "kernel", sorted(kernels.keys())
            )
            kept = {k: kernels[k] for k in matched_kernels}
            if kept:
                filtered[m] = kept
        data = filtered
        if not data:
            print("There are no models/kernels after filtering by kernel name.")
            return None

    return data


def main() -> None:
    data = read_json("model_shapes.json")
    available_models = sorted(data.keys())
    available_kernels = sorted(KERNEL_DICT.keys())
    args = parse_args(available_models, available_kernels)

    models = args.model
    kernels = args.kernel
    batch_sizes = args.batch_size
    seq_lens = args.seq_len
    TP = args.TP
    metric = args.metric
    gemm_layout = args.gemm_layout
    mha_layout = args.mha_layout
    output_file = args.output_file

    filtered_data = filter_models_and_kernels(data, available_models, models, kernels)
    if filtered_data is None:
        return
    data = filtered_data

    results = run_benchmarks(
        data, batch_sizes, seq_lens, TP, gemm_layout, mha_layout, metric
    )

    print_and_save_results(results, metric, output_file)


if __name__ == "__main__":
    main()
