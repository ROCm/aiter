# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused MLA qkv_a projection + q/kv latent RMSNorm for FP8 block-scaled weights.

Gluon split-K schedules for decode batches M = 1, 2, 4, 8, 16, 32 on gfx950.
fused_mla_qkv_a_proj_rmsnorm_supported reports the calls that are covered.
"""

import functools

import torch
import triton

from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

__all__ = [
    "fused_mla_qkv_a_proj_rmsnorm",
    "fused_mla_qkv_a_proj_rmsnorm_supported",
]

_CONFIG_NAME = "FUSED_MLA_QKV_A_PROJ_RMSNORM"
_GROUP = 128  # FP8 quant group of the activation and block size of the weight scales
_WEIGHT_DTYPE = torch.float8_e4m3fn


@functools.cache
def _schedule(m: int) -> dict | None:
    """Schedule of batch size ``m`` from the config file, or ``None`` when M has no row."""
    cfg_dir = resolve_config_dir("fusions", _CONFIG_NAME, backend="gluon")
    return load_config_json(f"{cfg_dir}/DEFAULT.json").get(f"M_{m}")


def _k_multiple(schedule: dict) -> int:
    """K must be a multiple of this value: the K groups one split-K step consumes."""
    if schedule["producer"] == "chains":
        return _GROUP * schedule["chains"] * schedule["splits"]
    return _GROUP * schedule["groups_per_wave"] * schedule["waves"]


def fused_mla_qkv_a_proj_rmsnorm_supported(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    rope_dim: int = 64,
) -> tuple[bool, str]:
    """(True, "") when this call is covered, else (False, reason). It checks the
    shape, dtype, device and layout of every tensor, because the kernels use fixed strides.
    """
    arch = arch_info.get_arch()
    if arch != "gfx950":
        return False, f"gfx950 only, got {arch}"

    named = {
        "hidden": hidden,
        "weight": weight,
        "weight_scale": weight_scale,
        "q_norm_weight": q_norm_weight,
        "kv_norm_weight": kv_norm_weight,
    }
    for name, t in named.items():
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            return False, f"{name} must be a CUDA tensor"
    if any(t.device != hidden.device for t in named.values()):
        return False, "all inputs must be on the same device"
    if hidden.ndim != 2 or hidden.dtype is not torch.bfloat16 or hidden.stride(1) != 1:
        return False, "hidden must be a bf16 [M, K] tensor with stride(1) == 1"
    if (
        weight.ndim != 2
        or weight.dtype is not _WEIGHT_DTYPE
        or not weight.is_contiguous()
    ):
        return False, f"weight must be a contiguous {_WEIGHT_DTYPE} [N, K] tensor"
    if q_norm_weight.ndim != 1 or kv_norm_weight.ndim != 1:
        return False, "q_norm_weight and kv_norm_weight must be 1-D"
    if (
        q_norm_weight.dtype is not torch.bfloat16
        or kv_norm_weight.dtype is not torch.bfloat16
    ):
        return False, "q_norm_weight and kv_norm_weight must be bf16"
    if not (q_norm_weight.is_contiguous() and kv_norm_weight.is_contiguous()):
        return False, "q_norm_weight and kv_norm_weight must be contiguous"

    m, k = hidden.shape
    n = weight.shape[0]
    q, kv = q_norm_weight.numel(), kv_norm_weight.numel()
    if weight.shape[1] != k:
        return False, f"weight K {weight.shape[1]} != hidden K {k}"
    if not (0 < rope_dim <= 128) or q + kv + rope_dim != n:
        return False, (
            f"weight N {n} != q {q} + kv {kv} + rope_dim {rope_dim} (0 < rope_dim <= 128)"
        )
    if k % _GROUP != 0 or q % _GROUP != 0 or kv % _GROUP != 0:
        return False, f"K, q and kv widths must be multiples of {_GROUP}"
    scale_shape = (triton.cdiv(n, _GROUP), k // _GROUP)
    if (
        weight_scale.dtype is not torch.float32
        or tuple(weight_scale.shape) != scale_shape
        or not weight_scale.is_contiguous()
    ):
        return False, f"weight_scale must be a contiguous fp32 {scale_shape} tensor"

    schedule = _schedule(m)
    if schedule is None:
        return False, f"no schedule for M={m} (covered: 1, 2, 4, 8, 16, 32)"
    if k % _k_multiple(schedule) != 0 or n % schedule["tile_n"] != 0:
        return False, (
            f"K {k} must be a multiple of {_k_multiple(schedule)} and N {n} a multiple of "
            f"{schedule['tile_n']} for M={m}"
        )
    return True, ""


def _run_small(
    hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, rope_dim, eps, cfg
):
    from aiter.ops.triton._gluon_kernels.gfx950.fusions.fused_mla_qkv_a_proj_rmsnorm import (
        _finish,
        _project_native,
        _project_stream,
        _project_two,
    )

    producers = {
        "native": _project_native,
        "two": _project_two,
        "stream": _project_stream,
    }
    m, k = hidden.shape
    q, kv = q_norm_weight.numel(), kv_norm_weight.numel()
    n = q + kv + rope_dim
    parts = k // (_GROUP * cfg["groups_per_wave"] * cfg["waves"])
    pitch = triton.cdiv(n, cfg["scratch_alignment"]) * cfg["scratch_alignment"]
    device = hidden.device
    partial = torch.empty((parts, m, pitch), dtype=torch.float32, device=device)
    outputs = torch.empty((m * n,), dtype=torch.bfloat16, device=device)
    q_out = outputs[: m * q].view(m, q)
    kv_out = outputs[m * q : m * (q + kv)].view(m, kv)
    rope_out = outputs[m * (q + kv) :].view(m, rope_dim)

    options = {}
    if cfg["waves_per_eu"]:
        options["waves_per_eu"] = cfg["waves_per_eu"]
    if cfg["fragment_n"]:
        options["FN"] = cfg["fragment_n"]
    producers[cfg["producer"]][n // cfg["tile_n"], parts](
        hidden,
        weight,
        weight_scale,
        partial,
        m,
        pitch,
        k,
        hidden.stride(0),
        cfg["tile_n"],
        cfg["groups_per_wave"],
        cfg["waves"],
        cfg["activation_vec"],
        num_warps=cfg["waves"],
        enable_fp_fusion=cfg["waves"] != 1,
        **options,
    )
    _finish[m, cfg["q_shards"] + cfg["kv_shards"]](
        partial,
        q_norm_weight,
        kv_norm_weight,
        q_out,
        kv_out,
        rope_out,
        m,
        pitch,
        m * pitch,
        q,
        kv,
        rope_dim,
        eps,
        parts,
        cfg["q_shards"],
        cfg["kv_shards"],
        triton.next_power_of_2(q),
        triton.next_power_of_2(kv if cfg["narrow_rope"] else kv + rope_dim),
        triton.next_power_of_2(rope_dim),
        cfg["narrow_rope"],
        cfg["buffer_q_gamma"],
        cfg["buffer_q_output"],
        cfg["q_vec"],
        cfg["kv_vec"],
        num_warps=cfg["finish_num_warps"],
        enable_fp_fusion=False,
    )
    return q_out, kv_out, rope_out


def _run_chains(
    hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, rope_dim, eps, cfg
):
    from aiter.ops.triton._gluon_kernels.gfx950.fusions.fused_mla_qkv_a_proj_rmsnorm import (
        _finish,
        _m32_project,
    )

    m, k = hidden.shape
    q, kv = q_norm_weight.numel(), kv_norm_weight.numel()
    n = q + kv + rope_dim
    device = hidden.device
    partial = torch.empty((m, cfg["splits"], n), dtype=torch.float32, device=device)
    outputs = torch.empty((m * n,), dtype=torch.bfloat16, device=device)
    q_out = outputs[: m * q].view(m, q)
    kv_out = outputs[m * q : m * (q + kv)].view(m, kv)
    rope_out = outputs[m * (q + kv) :].view(m, rope_dim)
    _m32_project[cfg["splits"], n // cfg["tile_n"]](
        hidden,
        weight,
        weight_scale,
        partial,
        m,
        n,
        k,
        hidden.stride(0),
        cfg["tile_n"],
        cfg["splits"],
        cfg["chains"],
        cfg["fold_vec"],
        cfg["fold_row_lanes"],
        tuple(cfg["fold_order"]),
        num_warps=cfg["num_warps"],
        waves_per_eu=cfg["waves_per_eu"],
        enable_fp_fusion=True,
    )
    # partial is [m, splits, n]: one q shard and one kv shard per row.
    _finish[m, 2](
        partial,
        q_norm_weight,
        kv_norm_weight,
        q_out,
        kv_out,
        rope_out,
        m,
        cfg["splits"] * n,
        n,
        q,
        kv,
        rope_dim,
        eps,
        cfg["splits"],
        1,
        1,
        triton.next_power_of_2(q),
        triton.next_power_of_2(kv + rope_dim),
        triton.next_power_of_2(rope_dim),
        False,
        False,
        False,
        cfg["finish_q_vec"],
        cfg["finish_kv_vec"],
        num_warps=cfg["finish_num_warps"],
        enable_fp_fusion=False,
    )
    return q_out, kv_out, rope_out


def fused_mla_qkv_a_proj_rmsnorm(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    *,
    rope_dim: int = 64,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused qkv_a projection + q/kv RMSNorm of an MLA layer, FP8 block-scaled weight.

    Computes ``y = quant_1x128(hidden) @ weight^T`` with the 128x128 weight scales, rounds
    ``y`` to BF16, and returns ``(rmsnorm(y[:, :q]) * q_norm_weight, rmsnorm(y[:, q:q+kv])
    * kv_norm_weight, y[:, q+kv:])``. The activation quant is dynamic per (row, 128 group)
    FP8 e4m3 with ``scale = amax / 448``, as ``get_hip_quant(QuantType.per_1x128)``.

    Args:
        hidden: bf16 ``[M, K]`` activation (``stride(1) == 1``).
        weight: fp8 e4m3fn ``[N, K]`` fused ``q_a | kv_a | k_pe`` weight, permuted by
            ``shuffle_weight(w, layout=(16, 16))``.
        weight_scale: fp32 ``[ceil(N / 128), K / 128]`` block scales (row-major).
        q_norm_weight: bf16 ``[q_lora_rank]`` RMSNorm weight.
        kv_norm_weight: bf16 ``[kv_lora_rank]`` RMSNorm weight.
        rope_dim: width of the k_pe slice (keyword-only).
        eps: RMSNorm epsilon of both norms (keyword-only).

    Returns:
        ``(q_lora, kv_lora, k_pe)``: bf16 ``[M, q_lora_rank]``, ``[M, kv_lora_rank]`` and
        ``[M, rope_dim]``.

    Limits: gfx950, M in {1, 2, 4, 8, 16, 32}; see
    :func:`fused_mla_qkv_a_proj_rmsnorm_supported`.

    Raises:
        ValueError: if the call is not supported.
    """
    ok, reason = fused_mla_qkv_a_proj_rmsnorm_supported(
        hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, rope_dim
    )
    if not ok:
        raise ValueError(
            f"fused_mla_qkv_a_proj_rmsnorm does not support this call: {reason}"
        )
    _LOGGER.info(
        "FUSED_MLA_QKV_A_PROJ_RMSNORM: hidden=%s weight=%s rope_dim=%d",
        tuple(hidden.shape),
        tuple(weight.shape),
        rope_dim,
    )
    cfg = _schedule(hidden.shape[0])
    run = _run_chains if cfg["producer"] == "chains" else _run_small
    return run(
        hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, rope_dim, eps, cfg
    )
