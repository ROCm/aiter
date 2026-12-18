# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launcher and config dispatch for gfx1250 MXFP8 MHA forward (Gluon).

Resolves tile geometry, LDS ring depth, short-sequence pipeline stages, N-first
WMMA layouts, and causal batch-chunk grid mapping from
``configs/<arch>/gluon/attention/mha/mxfp8.json`` and launches
``_mha_fwd_subtiled``.
"""

import math

import torch
import triton
import triton.experimental.gluon.language as gl

from aiter.ops.triton._gluon_kernels.gfx1250.attention.mha_mxfp8 import (
    _HAS_SCHED_BARRIER,
    _mha_fwd_subtiled,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir

# ---------------------------------------------------------------------------
# Config dispatch
# ---------------------------------------------------------------------------


def _match_dispatch_rule(
    rule: dict,
    mode: str,
    base_config: dict,
    seqlen_q: int,
    seqlen_k: int,
    batch: int | None,
    num_q_heads: int | None,
    head_dim: int | None,
) -> bool:
    if rule.get("mode") != mode:
        return False
    if "head_dim" in rule and head_dim != rule["head_dim"]:
        return False
    if "min_seqlen_k" in rule and seqlen_k < rule["min_seqlen_k"]:
        return False
    if "max_seqlen_k" in rule and seqlen_k > rule["max_seqlen_k"]:
        return False
    if (
        "unaligned_seqlen_k_mod" in rule
        and seqlen_k % rule["unaligned_seqlen_k_mod"] == 0
    ):
        return False
    if "min_programs" in rule:
        if batch is None or num_q_heads is None:
            return False
        block_m = rule["config"].get("BLOCK_M", base_config["BLOCK_M"])
        programs = batch * num_q_heads * triton.cdiv(seqlen_q, block_m)
        if programs < rule["min_programs"]:
            return False
    return True


def get_mha_fwd_config(
    seqlen_q,
    seqlen_k,
    causal,
    *,
    batch=None,
    num_q_heads=None,
    num_k_heads=None,
    head_dim=None,
) -> dict:
    """Select the tile geometry, WMMA schedule, and causal batch-chunk factor.

    Merge order:
    1. Copy the mode default (``default``, ``causal``, or ``causal_unequal_seqs``).
    2. Merge the first matching rule from ``dispatch`` (if any).
    3. Resolve ``CAUSAL_BATCH_CHUNK`` from ``causal_batch_chunk`` when present.
    4. Apply ``n_first_schedule`` geometry rules when ``_HAS_SCHED_BARRIER`` is
       true, ``seqlen_k % BLOCK_N == 0``, and ``USE_N_FIRST_SCHEDULE`` is unset.
    """
    cfg_dir = resolve_config_dir("attention", "MHA", backend="gluon")
    configs = load_config_json(f"{cfg_dir}/mxfp8.json")
    if causal:
        key = "causal_unequal_seqs" if seqlen_q < seqlen_k else "causal"
    else:
        key = "default"
    config = dict(configs[key])
    for rule in configs.get("dispatch", ()):
        if _match_dispatch_rule(
            rule, key, config, seqlen_q, seqlen_k, batch, num_q_heads, head_dim
        ):
            config.update(rule["config"])
            break

    block_n = config["BLOCK_N"]
    chunk_rule = configs.get("causal_batch_chunk")
    if (
        causal
        and chunk_rule
        and "CAUSAL_BATCH_CHUNK" not in config
        and batch is not None
        and num_q_heads is not None
        and triton.cdiv(seqlen_k, block_n) >= 3
    ):
        grid_m = triton.cdiv(seqlen_q, config["BLOCK_M"])
        chunk = chunk_rule["chunk"]
        if (
            chunk > 1
            and batch >= chunk
            and batch % chunk == 0
            and grid_m >= chunk_rule["min_grid_m"]
            and num_q_heads * grid_m <= chunk_rule["max_programs_per_batch"]
        ):
            config["CAUSAL_BATCH_CHUNK"] = chunk

    if not _HAS_SCHED_BARRIER or seqlen_k % block_n or "USE_N_FIRST_SCHEDULE" in config:
        return config
    geometry = (
        f"{key}-M={config['BLOCK_M']}-N={block_n}"
        f"-BUF={config['NUM_BUFFERS']}-W={config['num_warps']}"
    )
    rule = configs.get("n_first_schedule", {}).get(geometry, {})
    min_tiles = rule.get("min_kv_tiles", {}).get(str(head_dim))
    if min_tiles is not None:
        # Bottom-right causal row i sees SK - SQ + i + 1 keys; average over SQ rows.
        twice_mean_keys = 2 * seqlen_k - (seqlen_q - 1 if causal else 0)
        max_mean = rule.get("max_mean_visible_kv_tiles")
        config["USE_N_FIRST_SCHEDULE"] = seqlen_k >= min_tiles * block_n and (
            max_mean is None or twice_mean_keys <= 2 * block_n * max_mean
        )
    return config


# ---------------------------------------------------------------------------
# WMMA layouts & launch grid
# ---------------------------------------------------------------------------


def get_wmma_layouts(BLOCK_M, head_dim_pow2, num_warps, n_first_schedule=False):
    """Build transposed 16x16x128 WMMA3 layouts for QK and O accumulators.

    With ``n_first_schedule=True``, prepending ``[[0, 1], [0, 2]]`` to
    ``reg_bases`` visits four adjacent 16-column fragments before stepping to
    the next row tile, keeping consecutive WMMAs in the same 256-VGPR bank.
    """
    tiles_per_warp = BLOCK_M // num_warps // 16
    assert tiles_per_warp > 0
    num_warps_log2 = int(math.log2(num_warps))
    tiles_per_warp_log2 = int(math.log2(tiles_per_warp))
    base = 1
    warp_bases = []
    reg_bases = []
    for _ in range(tiles_per_warp_log2):
        reg_bases.append([base, 0])
        base *= 2
    for _ in range(num_warps_log2):
        warp_bases.append([base, 0])
        base *= 2

    if n_first_schedule:
        reg_bases = [[0, 1], [0, 2], *reg_bases]

    WMMA_LAYOUT_QK = gl.amd.AMDWMMALayout(
        3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=reg_bases,
        instr_shape=[16, 16, 128],
    )
    WMMA_LAYOUT_O = gl.amd.AMDWMMALayout(
        3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=reg_bases,
        instr_shape=[16, 16, 128],
    )
    return WMMA_LAYOUT_QK, WMMA_LAYOUT_O


def _build_launch_grid(
    batch: int, num_q_heads: int, grid_m: int, causal_batch_chunk: int
) -> tuple[int, int, int]:
    """Build the 3D launch grid, folding ``causal_batch_chunk`` batches into M."""
    if causal_batch_chunk > 1:
        return (num_q_heads, grid_m * causal_batch_chunk, batch // causal_batch_chunk)
    return (num_q_heads, grid_m, batch)


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def mha_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    o: torch.Tensor | None = None,
    sm_scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """
    Multi-head attention forward with MXFP8 (e4m3) Q, K and V.

    q:         [B, HQ, SQ, D] (layout "bhsd") dtype float8_e4m3fn.
    k, v:      [B, HK, SK, D] dtype float8_e4m3fn. HQ must be a multiple of HK
               (grouped query attention; HK == HQ is plain MHA). SK may differ
               from SQ; with causal=True it must satisfy SK >= SQ.
    q_scale, k_scale, v_scale: mx scales
    o:         optional output buffer, same shape as q, dtype bfloat16. The
               kernel downcasts the fp32 accumulator on the way out, so
               bfloat16 is the only supported output dtype.
    sm_scale:  softmax scale; defaults to 1 / sqrt(D).
    causal:    causal mask aligned to the bottom-right corner: query i attends
               to keys j <= i + (SK - SQ).

    Returns:
    o:         same shape as q, dtype bfloat16.
    """
    arch = get_arch()
    assert arch in ("gfx1250", "gfx1250-strict"), "Only supported on the gfx1250 family"

    for t, name in zip((q, k, v), ("q", "k", "v")):
        assert t.dtype == torch.float8_e4m3fn, f"{name} must be float8_e4m3fn"
        assert t.dim() == 4, f"{name} must be 4D, got {t.dim()}D"

    batch, num_q_heads, seqlen_q, head_dim = q.shape
    _, num_k_heads, seqlen_k, _ = k.shape
    assert k.shape == v.shape, "k and v must have the same shape"
    assert (
        k.shape[0] == batch and k.shape[3] == head_dim
    ), "k/v must match q in batch and head_dim"
    assert (
        num_q_heads % num_k_heads == 0
    ), f"num_q_heads ({num_q_heads}) must be a multiple of num_k_heads ({num_k_heads})"
    # With the bottom-right causal alignment, SQ > SK would leave the first
    # SQ - SK query rows without any visible key.
    assert (
        not causal or seqlen_k >= seqlen_q
    ), f"causal requires seqlen_k ({seqlen_k}) >= seqlen_q ({seqlen_q})"

    config = get_mha_fwd_config(
        seqlen_q,
        seqlen_k,
        causal,
        batch=batch,
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        head_dim=head_dim,
    )
    BLOCK_M = config["BLOCK_M"]
    BLOCK_N = config["BLOCK_N"]
    NUM_BUFFERS = config["NUM_BUFFERS"]

    head_dim_pow2 = triton.next_power_of_2(head_dim)
    assert head_dim_pow2 >= 64, "tested only on head_dim_pow2 >= 64"
    causal_offset = seqlen_k - seqlen_q
    use_causal_offset = causal_offset > 0

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim**0.5)

    if o is None:
        o = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    else:
        assert o.shape == q.shape, "output must have the same shape as q"
        # The kernel stores acc.to(bfloat16) through a descriptor typed by o.
        assert o.dtype == torch.bfloat16, "output must be bfloat16"

    stride_q_z, stride_q_h, stride_q_m, stride_q_d = (q.stride(i) for i in range(4))
    stride_q_scale_z, stride_q_scale_h, stride_q_scale_m, stride_q_scale_d = (
        q_scale.stride(i) for i in range(4)
    )
    stride_k_z, stride_k_h, stride_k_n, stride_k_d = (k.stride(i) for i in range(4))
    stride_k_scale_z, stride_k_scale_h, stride_k_scale_n, stride_k_scale_d = (
        k_scale.stride(i) for i in range(4)
    )
    stride_v_z, stride_v_h, stride_v_n, stride_v_d = (v.stride(i) for i in range(4))
    stride_v_scale_z, stride_v_scale_h, stride_v_scale_n, stride_v_scale_d = (
        v_scale.stride(i) for i in range(4)
    )
    stride_o_z, stride_o_h, stride_o_m, stride_o_d = (o.stride(i) for i in range(4))

    # Pair two K rows per TDM transfer when SK is even and D needs no padding.
    preshuffle_factor_k = 2 if (seqlen_k % 2 == 0 and head_dim == head_dim_pow2) else 1
    preshuffle_factor_v = 1
    stride_k_n *= preshuffle_factor_k

    n_first_schedule = config.get("USE_N_FIRST_SCHEDULE", False)
    WMMA_LAYOUT_QK, WMMA_LAYOUT_O = get_wmma_layouts(
        BLOCK_M, head_dim_pow2, config["num_warps"], n_first_schedule
    )

    short_seq = triton.cdiv(seqlen_k, BLOCK_N) < 3
    use_short_seq_warp_stages = short_seq and config["USE_SHORT_SEQ_WARP_STAGES"]

    grid_m = triton.cdiv(seqlen_q, BLOCK_M)
    causal_batch_chunk = config.get("CAUSAL_BATCH_CHUNK", 1)
    grid = _build_launch_grid(batch, num_q_heads, grid_m, causal_batch_chunk)

    _mha_fwd_subtiled[grid](
        q_ptr=q,
        k_ptr=k,
        v_ptr=v,
        q_scale_ptr=q_scale,
        k_scale_ptr=k_scale,
        v_scale_ptr=v_scale,
        o_ptr=o,
        stride_q_z=stride_q_z,
        stride_q_h=stride_q_h,
        stride_q_m=stride_q_m,
        stride_q_d=stride_q_d,
        stride_q_scale_z=stride_q_scale_z,
        stride_q_scale_h=stride_q_scale_h,
        stride_q_scale_m=stride_q_scale_m,
        stride_q_scale_d=stride_q_scale_d,
        stride_k_z=stride_k_z,
        stride_k_h=stride_k_h,
        stride_k_n=stride_k_n,
        stride_k_d=stride_k_d,
        stride_k_scale_z=stride_k_scale_z,
        stride_k_scale_h=stride_k_scale_h,
        stride_k_scale_n=stride_k_scale_n,
        stride_k_scale_d=stride_k_scale_d,
        stride_v_z=stride_v_z,
        stride_v_h=stride_v_h,
        stride_v_n=stride_v_n,
        stride_v_d=stride_v_d,
        stride_v_scale_z=stride_v_scale_z,
        stride_v_scale_h=stride_v_scale_h,
        stride_v_scale_n=stride_v_scale_n,
        stride_v_scale_d=stride_v_scale_d,
        stride_o_z=stride_o_z,
        stride_o_h=stride_o_h,
        stride_o_m=stride_o_m,
        stride_o_d=stride_o_d,
        SM_SCALE=sm_scale,
        CAUSAL=causal,
        NUM_Q_HEADS=num_q_heads,
        NUM_K_HEADS=num_k_heads,
        SEQLEN_Q=seqlen_q,
        SEQLEN_K=seqlen_k,
        USE_CAUSAL_OFFSET=use_causal_offset,
        CAUSAL_OFFSET=causal_offset,
        grid_m=grid_m,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=head_dim,
        HEAD_DIM_POW2=head_dim_pow2,
        NUM_BUFFERS=NUM_BUFFERS,
        EVEN_N=seqlen_k % BLOCK_N == 0,
        SHORT_SEQ=short_seq,
        USE_SHORT_SEQ_WARP_STAGES=use_short_seq_warp_stages,
        PRESHUFFLE_FACTOR_K=preshuffle_factor_k,
        PRESHUFFLE_FACTOR_V=preshuffle_factor_v,
        WMMA_LAYOUT_QK=WMMA_LAYOUT_QK,
        WMMA_LAYOUT_O=WMMA_LAYOUT_O,
        USE_N_FIRST_SCHEDULE=n_first_schedule,
        CAUSAL_BATCH_CHUNK=causal_batch_chunk,
        num_warps=config["num_warps"],
        waves_per_eu=0,
    )

    return o
