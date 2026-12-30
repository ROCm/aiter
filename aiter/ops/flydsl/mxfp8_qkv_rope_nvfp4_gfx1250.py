# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 MiniMax-M3 decode QKV chain: the native-MXFP8 QKV GEMM, the q/k Gemma
RMS norm + partial RoPE, bf16 q / index-q and the NVFP4 K / V / index-K row
inserts in one launch (kernels/mxfp8_qkv_rope_nvfp4_gfx1250.py).

The bytes are those of ``gemm_a8w8_blockscale(isBpreshuffled=True)`` followed by
``fused_qknorm_idxrqknorm`` (NVFP4 row-layout K/V, NVFP4 index rows) on the same
pre-norm rows: the tail reproduces fused_qknorm_idxrqknorm bit for bit, the GEMM
rows differ from the tuned GEMM's only by its FP32 K order (~1e-4 of the bf16
values flip one ulp).

A rank's head shape -- q heads, kv heads, index-q heads and the hidden size (TP4:
16, 1, 1 or 4 under the indexer CP, 6144; TP1 / DP attention: 64, 4, 4, 6144) -- is
served where ``_CHAIN_ROWS`` has rows for it; any other shape or row count keeps
the unfused GEMM + fused_qknorm_idxrqknorm (``mxfp8_qkv_chain_supported`` False).
The TP1 rows are opt-in: ``AITER_QKV_CHAIN_TP1=1`` (default off, read once), so a
decode node under DP attention keeps the unfused pair until it is switched on; their
49-64-row entry also needs ``AITER_QKV_CHAIN_TP1_64=1`` (``_OPT_IN_ROWS``).
Rows for a new shape come from ``python op_tests/test_mxfp8_qkv_norm_rope_nvfp4_insert.py``
(its sweep prints the winning configs against the unfused path).
"""

from __future__ import annotations

import functools
import os
import struct

import torch

from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

D = 128
NQ, NKV, ROT = 16, 1, 64  # the TP4 rank's q / kv heads (the defaults); rotary 64
K_DIM = 6144
# (num_heads, num_kv_heads, num_index_heads, hidden) of a rank -> [(max rows,
# config)]; config = (tile_m, ns, ks, kw, wm, wn, depth, astage, wcpol, owner_keeps).
# Graph-replay sweeps on MI455X, cold weights. A cluster is one head's ns x ks
# workgroups; head-aligned clusters with ns = 1 take a whole head (128 columns) a
# workgroup and keep the cluster count <= the concurrent cluster slots (16 shader
# engines x 16 // (ns * ks)), so every cluster is resident.
_CHAIN_ROWS = {
    # MiniMax-M3.1 TP4 (bench_qkv_chain.py / validate_k3.py, 24 weight copies):
    # non-temporal weight loads (wcpol 1) everywhere; one m-tile up to 96 rows
    # (65-96: 6 K-waves, owner-kept rows), 64-row tiles past that; from 49 rows the
    # activation slab goes to LDS by TDM (astage 2). Up to 16 rows a head is 4
    # column-split x 4 K-split workgroups (clusters of 16, 32 columns a workgroup):
    # -0.6..-0.9 us a call against ns 2 at 1-16 rows (same K order, same bytes).
    (NQ, NKV, 1, K_DIM): [
        (16, (16, 4, 4, 6, 1, 2, 2, 1, 1, 0)),
        (32, (32, 2, 4, 6, 1, 2, 2, 1, 1, 0)),
        (48, (48, 2, 4, 6, 1, 2, 2, 1, 1, 0)),
        (64, (64, 2, 4, 6, 1, 2, 2, 2, 1, 0)),
        (80, (80, 2, 4, 6, 1, 2, 2, 2, 1, 1)),
        (96, (96, 2, 4, 6, 1, 2, 2, 2, 1, 1)),
        (192, (64, 2, 4, 4, 1, 2, 2, 2, 1, 1)),
    ],
    # TP4 under the indexer CP (4 index-q heads, 23 heads): past 128 rows the 69
    # clusters of the 64-row tiles outrun the shader engines and the unfused chain
    # is as fast.
    (NQ, NKV, 4, K_DIM): [
        (16, (16, 4, 4, 6, 1, 2, 2, 1, 1, 0)),
        (32, (32, 2, 4, 6, 1, 2, 2, 1, 1, 0)),
        (48, (48, 2, 4, 6, 1, 2, 2, 1, 1, 0)),
        (64, (64, 2, 4, 6, 1, 2, 2, 2, 1, 0)),
        (80, (80, 2, 4, 6, 1, 2, 2, 2, 1, 1)),
        (96, (96, 2, 4, 6, 1, 2, 2, 2, 1, 1)),
        (128, (64, 2, 4, 4, 1, 2, 2, 2, 1, 1)),
    ],
    # MiniMax-M3.1 TP1 under DP attention (64 q / 4 kv / 4 index-q heads, 77 heads):
    # the op test's sweep against the tuned GEMM + fused_qknorm_idxrqknorm (hipgraph
    # of rotated cold calls, events): -1.9..-2.6 us to 32 rows, -1.0..-1.2 at 40-48.
    # Past 48 rows every head cluster of the 48-row layout re-reads the activation
    # and the unfused chain is faster (+1.3 us at 56 rows, +9 at 104-128); the
    # opt-in 64-row entry (a wave on all 8 column blocks) is faster again at 49-64.
    # To 32 rows the 77 head clusters of 16 workgroups run 2 waves a workgroup (2
    # K-waves of 2 column blocks): with 8 waves the 1232 workgroups do not all fit at
    # once and the last clusters start after the first finish (the kernel's time does
    # not change with the weights in cache at 16 rows). 33-48 rows: one 3-rank
    # cluster a head, the activation by TDM, a rank's own K part kept in LDS. Against
    # the previous rows (hipgraph of 16 cold weight copies, the activation rewritten
    # before each call, interleaved rounds): -0.6 us at 8 rows, -1.0 at 16, -0.5 at
    # 24, -0.3 at 32, -0.6 at 40-48.
    (64, 4, 4, K_DIM): [
        (16, (16, 4, 4, 2, 1, 1, 2, 1, 1, 0)),
        (32, (32, 4, 4, 2, 1, 1, 2, 1, 1, 0)),
        (48, (48, 1, 3, 8, 1, 2, 2, 2, 1, 1)),
        # 49-64 rows (DEP8 decode, 7-8 requests x 8 MTP rows), opt-in on top of the
        # TP1 switch (``_OPT_IN_ROWS``): one 3-rank cluster a head, 8 K-waves each on
        # all 8 column blocks of the head (the 48-row entry gives a wave 4), the
        # activation by TDM, a rank's own K part kept in LDS.
        # MI455X, one GPU, hipgraph of 60 layers of the served attention chain at
        # 8 x 202K tokens: 55.0 -> 51.1 us a layer at 64 rows, 53.4 -> 49.4 at 56 (an
        # upper bound: the unfused pair ran slower there than in serving, where the
        # chain makes QKV + q/k-norm 9.7 % faster a layer). Not bitwise against the
        # unfused pair: its FP32 K order is not the GEMM's (rare bf16 values flip one
        # ulp, as above), and end-to-end greedy text can diverge.
        (64, (64, 1, 3, 8, 1, 1, 2, 2, 1, 1)),
    ],
}
MAX_TOKENS = max(r for rows in _CHAIN_ROWS.values() for r, _ in rows)
# Head shapes whose rows are served only where their env switch is on (default
# off): the TP1 / DP-attention rows change which kernels a decode node runs.
_OPT_IN_ENV = {(64, 4, 4, K_DIM): "AITER_QKV_CHAIN_TP1"}
# Single rows served only where their own switch is on too (default off):
# (head shape, max rows) -> env.
_OPT_IN_ROWS = {((64, 4, 4, K_DIM), 64): "AITER_QKV_CHAIN_TP1_64"}


@functools.cache
def _opted_in(env: str) -> bool:
    """Whether the switch ``env`` is on (read once a process)."""
    return os.environ.get(env, "0").strip().lower() not in ("", "0", "false", "no", "off")


def mxfp8_qkv_chain_config(
    m: int,
    num_index_heads: int = 1,
    *,
    num_heads: int = NQ,
    num_kv_heads: int = NKV,
    hidden_size: int = K_DIM,
):
    """The chain config for ``m`` tokens of a rank's head shape (10 fields), or None
    where the unfused GEMM + fused_qknorm_idxrqknorm keeps the call."""
    key = (num_heads, num_kv_heads, num_index_heads, hidden_size)
    env = _OPT_IN_ENV.get(key)
    if env is not None and not _opted_in(env):
        return None
    for max_rows, cfg in _CHAIN_ROWS.get(key, ()):
        if 0 < m <= max_rows:
            row_env = _OPT_IN_ROWS.get((key, max_rows))
            return cfg if row_env is None or _opted_in(row_env) else None
    return None


def mxfp8_qkv_chain_supported(
    m: int, num_heads: int, num_kv_heads: int, head_dim: int, rotary_dim: int,
    hidden_size: int, num_index_heads: int = 1,
) -> bool:  # fmt: skip
    """Whether the fused chain takes this call: gfx1250, 128-wide heads with rotary
    64, and a ``_CHAIN_ROWS`` row for the rank's head shape at ``m`` tokens (an
    opt-in shape's rows only with its switch on, ``_OPT_IN_ENV``; an opt-in row
    only with its own as well, ``_OPT_IN_ROWS``)."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return (
        get_gfx_runtime() == "gfx1250"
        and (head_dim, rotary_dim) == (D, ROT)
        and mxfp8_qkv_chain_config(
            m,
            num_index_heads,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            hidden_size=hidden_size,
        )
        is not None
    )


@functools.cache
def _launcher():
    from .kernels.mxfp8_qkv_rope_nvfp4_gfx1250 import (
        launch_mxfp8_qkv_norm_rope_nvfp4_insert,
    )

    return launch_mxfp8_qkv_norm_rope_nvfp4_insert


@capture_scoped_cache
def _slab_cached(device: torch.device, stream_id: int, numel: int) -> torch.Tensor:
    """FP32 split partial planes, one per (device, stream); a capture gets its own."""
    del stream_id
    with persistent_alloc(device):
        return torch.empty(numel, dtype=torch.float32, device=device)


def _slab(device, numel):
    bucket = 1 << max(20, (numel - 1).bit_length())  # token counts share a bucket
    return _slab_cached(device, torch.cuda.current_stream(device).cuda_stream, bucket)


def mxfp8_qkv_norm_rope_nvfp4_insert(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    index_slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    index_cache: torch.Tensor,
    index_scale: torch.Tensor,
    q_out: torch.Tensor,
    index_q_out: torch.Tensor,
    eps: float,
    *,
    num_index_heads: int = 1,
    qkv_out: torch.Tensor | None = None,
    config: tuple | None = None,
) -> None:
    """One launch of the QKV chain. The rank's head shape is read off the operands:
    nq = ``q_out``'s width / 128, nkv = the caches' head dimension, niq =
    ``num_index_heads``, K = ``x``'s width.

    Args:
        x, x_scale: e4m3 [M, K] (unit column stride, 16-byte row stride) and its
            row-major e8m0 [M, K / 32] (the AR + RMSNorm + MXFP8 producer's output).
        w, w_scale: the (16, 16)-preshuffled e4m3 [N, K] QKV weight, N =
            (nq + 2 nkv + niq + 1) * 128 ([q | k | v | index-q | index-k]), and its
            32x4-shuffled e8m0 [N, K / 32] (shuffle_mxfp8_bpreshuffle_scale).
        cos_sin_cache: bf16 [max_pos, 64] ([cos | sin], rotary 64); positions,
            slot_mapping, index_slot_mapping: int64 [M] (slot -1 skips the token).
        k_cache, v_cache: u8 [pages, nkv, 128, 64] NVFP4 payloads; k_scale, v_scale:
            their E4M3 planes [pages, nkv, 128, 8] (u8 / e4m3 views, shared strides).
        index_cache, index_scale: u8 [pages, 128, 64] and [pages, 128, 8].
        q_out: bf16 [M, nq * 128]; index_q_out: bf16 [M, niq * 128].
        qkv_out: optional bf16 [M, N], the reduced pre-norm rows (for checks).
        config: a config to run instead of the table's (the sweep's candidates).
    """
    from .kernels.tensor_shim import _run_compiled, ptr_arg
    import flydsl.expr as fx

    m = x.shape[0]
    if m == 0:
        return
    niq = num_index_heads
    k = x.shape[1]
    if q_out.dim() != 2 or q_out.shape[1] % D or k_cache.dim() != 4:
        raise ValueError("mxfp8_qkv_norm_rope_nvfp4_insert: q_out / cache ranks")
    nq = q_out.shape[1] // D
    nkv = k_cache.shape[1]
    n = (nq + 2 * nkv + niq + 1) * D
    cfg = config or mxfp8_qkv_chain_config(
        m, niq, num_heads=nq, num_kv_heads=nkv, hidden_size=k
    )
    if cfg is None:
        raise ValueError(
            f"mxfp8_qkv_norm_rope_nvfp4_insert: no config for M={m} at heads "
            f"(q {nq}, kv {nkv}, index-q {niq}), K={k}"
        )
    if (
        tuple(w.shape) != (n, k)
        or k % 128
        or x.stride(1) != 1
        or x.stride(0) % 16
        or tuple(x_scale.shape) != (m, k // 32)
        or tuple(w_scale.shape) != (n, k // 32)
        or not (x_scale.is_contiguous() and w_scale.is_contiguous() and w.is_contiguous())
    ):
        raise ValueError("mxfp8_qkv_norm_rope_nvfp4_insert: operand shapes / strides")
    if (
        k_cache.shape[1:] != (nkv, 128, D // 2)
        or k_scale.shape[1:] != (nkv, 128, D // 16)
        or k_cache.stride() != v_cache.stride()
        or k_scale.stride() != v_scale.stride()
        or k_cache.stride()[2:] != (D // 2, 1)
        or k_scale.stride()[2:] != (D // 16, 1)
        or index_cache.shape[1:] != (128, D // 2)
        or index_scale.shape[1:] != (128, D // 16)
        or index_cache.stride()[1:] != (D // 2, 1)
        or index_scale.stride()[1:] != (D // 16, 1)
    ):
        raise ValueError("mxfp8_qkv_norm_rope_nvfp4_insert: NVFP4 row-layout caches")
    if (
        q_out.dtype != torch.bfloat16
        or not q_out.is_contiguous()
        or q_out.shape[0] != m
        or index_q_out.dtype != torch.bfloat16
        or not index_q_out.is_contiguous()
        or tuple(index_q_out.shape) != (m, niq * D)
        or cos_sin_cache.shape[1] != ROT
        or not cos_sin_cache.is_contiguous()
        or eps < 2.0**-126  # v_rsq_f32 without ocml's denormal scaling
    ):
        raise ValueError("mxfp8_qkv_norm_rope_nvfp4_insert: outputs / rope / eps")
    cfg = tuple(cfg) + (1, 0, 0)[len(cfg) - 7:] if len(cfg) < 10 else tuple(cfg)
    tile_m, ns, ks, kw, wm, wn, depth, astage, wcpol, owner_keeps = cfg
    mpad = (m + tile_m - 1) // tile_m * tile_m
    slab = _slab(x.device, ks * mpad * n)
    write_qkv = qkv_out is not None
    eps_bits = struct.unpack("<i", struct.pack("<f", float(eps)))[0]
    stream = torch.cuda.current_stream(x.device)
    spec = (
        tile_m, ns, ks, kw, wm, wn, depth, niq, write_qkv, astage, wcpol, owner_keeps,
        nq, nkv, k,
    )  # fmt: skip
    _run_compiled(
        _launcher(),
        ptr_arg(x), ptr_arg(x_scale), ptr_arg(w), ptr_arg(w_scale), ptr_arg(slab),
        ptr_arg(q_out), ptr_arg(index_q_out), ptr_arg(qkv_out if write_qkv else q_out),
        ptr_arg(q_norm_weight), ptr_arg(k_norm_weight), ptr_arg(index_q_norm_weight),
        ptr_arg(index_k_norm_weight), ptr_arg(cos_sin_cache), ptr_arg(positions),
        ptr_arg(slot_mapping), ptr_arg(index_slot_mapping), ptr_arg(k_cache),
        ptr_arg(v_cache), ptr_arg(k_scale), ptr_arg(v_scale), ptr_arg(index_cache),
        ptr_arg(index_scale),
        m, x.stride(0), mpad, cos_sin_cache.shape[0],
        k_cache.stride(0), k_cache.stride(1), k_scale.stride(0), k_scale.stride(1),
        index_cache.stride(0), index_scale.stride(0), eps_bits,
        fx.Stream(stream),
        *spec,
        specialization_key=("mxfp8_qkv_chain", x.device.index) + spec,
    )  # fmt: skip
