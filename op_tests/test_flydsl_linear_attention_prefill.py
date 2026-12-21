# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness + perf sweep for the GDN prefill K5 hidden-state scan.

Backends per shape: FlyDSL opt, Triton ``opt_vk``, and the HIP/C++ K5 kernel
where the shape allows it. The pure-torch fp32 reference is never timed.

Shapes: Qwen3.5-35B (Hv=32) and -397B (Hv=64), TP 1/2/4/8, dense prompts and
varlen batches. ``PREFILL_PARAMS`` / ``PREFILL_TEST_IDS`` hold the full catalog
consumed by ``csrc/gdn_k5/chunk_gdn_h_opt_tune.py``.

Run the default sweep::

    python op_tests/test_flydsl_linear_attention_prefill.py

Filter to one model / TP / shape family::

    python op_tests/test_flydsl_linear_attention_prefill.py \\
        --model 397b --tp 4 --seqlen 8192 --total-tokens 32768 \\
        --mode varlen --snapshot-dtype bf16 fp32

Reproduce the whole tuner catalog (slow -- the torch reference is O(T*H))::

    python op_tests/test_flydsl_linear_attention_prefill.py \\
        --model 35b 397b --tp 1 2 4 8 --mode dense varlen \\
        --seqlen 1024 2048 4096 8192 16384 32768 65536 \\
        --total-tokens 8192 16384 32768 65536 --snapshot-dtype bf16 fp32
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
import zlib
from dataclasses import dataclass
from unittest import mock

import pandas as pd
import torch
from flydsl.utils.env import runtime as flydsl_runtime_env

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops.flydsl import linear_attention_prefill_kernels as _k5_mod
from aiter.ops.flydsl.kernels.kernels_common import ceildiv
from aiter.ops.flydsl.linear_attention_prefill_kernels import (
    _BLOCKED_MAX_WORK_PER_CHUNK,
    _BLOCKED_MIN_BLOCK_CHUNKS,
    _BLOCKED_MIN_CHUNKS,
    _GDN_K5_TARGET_SEGMENTS,
    chunk_gated_delta_rule_fwd_h_flydsl_opt,
)
from aiter.ops.prefill_batch_metadata import (
    build_gated_delta_rule_prefill_metadata,
)
from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h_opt_vk,
)
from aiter.test_common import (
    assertAllclose,
    benchmark,
    run_perftest,
)

# HIP/C++ K5 (chunk_gated_delta_rule_fwd_h.cu), JIT-compiled on first call.
try:
    from aiter.ops.chunk_gated_delta_rule_fwd_h import (
        chunk_gated_delta_rule_fwd_h_hip_fn,
    )

    _HAS_HIP_K5 = True
except ImportError:
    chunk_gated_delta_rule_fwd_h_hip_fn = None
    _HAS_HIP_K5 = False

SUPPORTED_GFX = ["gfx942", "gfx950"]


# -- Case catalog (imported by the tuner / block benchmark) --------------


@dataclass
class PrefillArgs:
    K: int
    V: int
    Hk: int
    Hv: int
    tp: int
    full_prompt_len: int
    model_name: str = ""
    BT: int = 64
    max_num_batched_tokens: int = 32768
    dtype: torch.dtype = torch.bfloat16
    is_varlen: bool = True
    output_final_state: bool = True
    # SSM-state dtype for h0 / final_state; the f32 accumulator is unchanged
    # either way, so bf16 only trims HBM traffic and footprint.
    ssm_state_dtype: torch.dtype = torch.float32
    # Per-chunk h-snapshot dtype, independent of the SSM state dtype.
    # None -> k.dtype (bf16 store specialization); torch.float32 -> fp32 one.
    snapshot_dtype: object = None  # torch.dtype | None
    # Explicit segment lengths that override ``_build_context_lens``, for
    # trace-derived ragged batches the "equal segments + remainder" recipe
    # cannot express.
    context_lens: object = None  # list[int] | None
    # Disambiguates ids when many trace shapes share the same (T, num_seqs).
    trace_tag: str = ""
    # Disambiguates ids when a group sweeps ``max_num_batched_tokens``.
    bt_tag: str = ""
    # Dense-path batch size. B>1 builds ``g`` as [B, H, T_flat], exercising the
    # ``i_n*H*T_flat`` batch stride in the kernel's ``g_head_base``. The varlen
    # path ignores this (always B=1, N segments).
    dense_batch: int = 1
    # False takes the ``g=None`` (USE_G=False) path, where the last chunk's
    # padding rows must be masked or their v_new corrupts the state update.
    use_g: bool = True
    # False (default) -> token-major [B, T_flat, H] (== HIP default);
    # True -> head-major [B, H, T_flat].
    g_head_major: bool = False

    @property
    def Hg(self):
        return self.Hk // self.tp

    @property
    def H(self):
        return self.Hv // self.tp

    def resolve_context_lens(self):
        """Per-segment token counts: the captured trace list, or the
        equal-length recipe ``_build_context_lens`` emits."""
        if self.context_lens is not None:
            return list(self.context_lens)
        return _build_context_lens(self.full_prompt_len, self.max_num_batched_tokens)

    def __repr__(self):
        # Elide a trace case's cu_seqlens; they run to 64+ entries.
        if self.context_lens is not None:
            n = len(self.context_lens)
            T = sum(self.context_lens)
            tag = self.model_name or "trace"
            tag += f"_T{T}_n{n}"
            if self.trace_tag:
                tag += f"_{self.trace_tag}"
            if not self.use_g:
                tag += "_nog"
            if self.g_head_major:
                tag += "_ghm"
            return tag
        tag = self.model_name + "_" if self.model_name else ""
        tag += f"K{self.K}_V{self.V}_Hk{self.Hk}_Hv{self.Hv}"
        tag += f"_TP{self.tp}_T{self.full_prompt_len}"
        if self.bt_tag:
            tag += f"_{self.bt_tag}"
        if not self.is_varlen:
            tag += "_novarlen"
        if self.dense_batch != 1:
            tag += f"_B{self.dense_batch}"
        if not self.use_g:
            tag += "_nog"
        if self.g_head_major:
            tag += "_ghm"
        if not self.output_final_state:
            tag += "_nofs"
        if self.ssm_state_dtype == torch.bfloat16:
            tag += "_stateBF16"
        if self.snapshot_dtype == torch.float32:
            tag += "_snapFP32"
        return tag


@dataclass
class PrefillGroup:
    """A family of ``PrefillArgs`` cases sharing every field except ``tp`` and
    ``full_prompt_len``.

    ``expand_groups`` materialises the (tps x full_prompt_lens) Cartesian
    product into the flat list ``PREFILL_PARAMS`` exposes. ``PrefillArgs.__repr__``
    encodes (tp, full_prompt_len), so ids stay unique within a ``model_name``.
    """

    model_name: str
    Hv: int
    tps: list
    full_prompt_lens: list
    Hk: int = 16
    K: int = 128
    V: int = 128
    BT: int = 64
    dtype: torch.dtype = torch.bfloat16
    is_varlen: bool = True
    output_final_state: bool = True
    ssm_state_dtype: torch.dtype = torch.float32
    # Per-chunk h-snapshot dtype; None -> k.dtype (bf16). See PrefillArgs.
    snapshot_dtype: object = None  # torch.dtype | None
    # Semantics for ``max_num_batched_tokens``:
    #   - list/tuple : sweep one case per element (Cartesian with the rest),
    #           each element being one of the specs below. For varlen this
    #           sweeps the batch size N = mnbt // full_prompt_len, and ids gain
    #           an ``mnbt{value}`` suffix.
    #   - int : a fixed scheduler budget across the full_prompt_len sweep.
    #   - "full_prompt_len" : tie it to each case, so ``_build_context_lens``
    #           returns exactly one segment (the dense rows).
    #   - None (default) : the ``PrefillArgs`` default of 32768, e.g.
    #           ``_build_context_lens(1024, 32768)`` -> 32 segments of 1024.
    max_num_batched_tokens: object = None
    # Trace-derived ragged expansion. When set, the group materialises the
    # (tps x full_prompt_lens x head_seqlens) product with an explicit
    # cu_seqlens instead of the equal-split recipe, which probes how sensitive
    # a backend is to where the segment boundary falls.
    head_seqlens: object = None  # list[int] | None
    mid_seqlen: int = 10000
    # Segments per case when ``head_seqlens`` is set:
    #   3 (default): [head, mid_seqlen, full_len - head - mid_seqlen]
    #   2          : [head, full_len - head]; ``mid_seqlen`` is ignored
    num_segments: int = 3
    # See PrefillArgs for the three fields below.
    dense_batch: int = 1
    use_g: bool = True
    g_head_major: bool = False


def expand_groups(groups):
    out = []
    for g in groups:
        # A list of specs sweeps one case per value; ids only gain the
        # ``mnbt{value}`` suffix when there is more than one.
        mnbt_specs = g.max_num_batched_tokens
        if not isinstance(mnbt_specs, (list, tuple)):
            mnbt_specs = [mnbt_specs]
        _sweep_mnbt = len(mnbt_specs) > 1
        for tp in g.tps:
            for full_len in g.full_prompt_lens:
                for mnbt_spec in mnbt_specs:
                    if mnbt_spec == "full_prompt_len":
                        mnbt = full_len
                    elif mnbt_spec is None:
                        mnbt = 32768  # PrefillArgs dataclass default
                    else:
                        mnbt = mnbt_spec
                    bt_tag = f"mnbt{mnbt}" if _sweep_mnbt else ""

                    # No head_seqlens means the equal split _build_context_lens
                    # produces; otherwise one case per (tp, full_len, head).
                    if g.head_seqlens is None:
                        out.append(
                            PrefillArgs(
                                K=g.K,
                                V=g.V,
                                Hk=g.Hk,
                                Hv=g.Hv,
                                tp=tp,
                                full_prompt_len=full_len,
                                model_name=g.model_name,
                                BT=g.BT,
                                max_num_batched_tokens=mnbt,
                                dtype=g.dtype,
                                is_varlen=g.is_varlen,
                                output_final_state=g.output_final_state,
                                ssm_state_dtype=g.ssm_state_dtype,
                                snapshot_dtype=g.snapshot_dtype,
                                bt_tag=bt_tag,
                                dense_batch=g.dense_batch,
                                use_g=g.use_g,
                                g_head_major=g.g_head_major,
                            )
                        )
                    else:
                        for head in g.head_seqlens:
                            if g.num_segments == 2:
                                tail = full_len - head
                                if tail <= 0:
                                    raise ValueError(
                                        f"head_seqlens (num_segments=2) produced "
                                        f"non-positive tail ({tail}) for "
                                        f"group={g.model_name!r} "
                                        f"full_prompt_len={full_len} head={head}."
                                    )
                                context_lens = [head, tail]
                                tag = f"head{head}_tail{tail}"
                            elif g.num_segments == 3:
                                tail = full_len - head - g.mid_seqlen
                                if tail <= 0:
                                    raise ValueError(
                                        f"head_seqlens (num_segments=3) produced "
                                        f"non-positive tail ({tail}) for "
                                        f"group={g.model_name!r} "
                                        f"full_prompt_len={full_len} head={head} "
                                        f"mid_seqlen={g.mid_seqlen}. Drop this "
                                        f"(full_len, head) combo or raise "
                                        f"full_prompt_len."
                                    )
                                context_lens = [head, g.mid_seqlen, tail]
                                tag = f"head{head}_mid{g.mid_seqlen}"
                            else:
                                raise ValueError(
                                    f"num_segments={g.num_segments} unsupported; "
                                    f"only 2 or 3 are implemented."
                                )
                            if _sweep_mnbt:
                                tag = f"{tag}_mnbt{mnbt}"
                            out.append(
                                PrefillArgs(
                                    K=g.K,
                                    V=g.V,
                                    Hk=g.Hk,
                                    Hv=g.Hv,
                                    tp=tp,
                                    full_prompt_len=full_len,
                                    model_name=g.model_name,
                                    BT=g.BT,
                                    max_num_batched_tokens=mnbt,
                                    dtype=g.dtype,
                                    is_varlen=g.is_varlen,
                                    output_final_state=g.output_final_state,
                                    ssm_state_dtype=g.ssm_state_dtype,
                                    snapshot_dtype=g.snapshot_dtype,
                                    context_lens=context_lens,
                                    trace_tag=tag,
                                    dense_batch=g.dense_batch,
                                    use_g=g.use_g,
                                    g_head_major=g.g_head_major,
                                )
                            )
    return out


# Qwen3.5 GDN prefill deployments: Hk=16 KV heads, K=V=128, chunk BT=64.
K5_MODELS = {
    "35b": {"label": "Qwen3.5-35B", "Hv": 32},
    "397b": {"label": "Qwen3.5-397B", "Hv": 64},
}
_DENSE_PROMPT_LENS = [1024, 2048, 4096, 8192, 16384, 32768, 65536]
_VARLEN_SEQLENS = [1024, 2048, 4096, 8192]
_VARLEN_TOTAL_T = [8192, 16384, 32768, 65536]
_K5_TPS = [1, 2, 4, 8]
_SNAPSHOT_DTYPES = {"bf16": None, "fp32": torch.float32}  # None -> k.dtype (bf16)
_STATE_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _k5_dense_groups(model_name: str, hv: int) -> list[PrefillGroup]:
    """Dense prefill: TP x T sweep x bf16/fp32 per-chunk snapshot."""
    groups: list[PrefillGroup] = []
    for tp in _K5_TPS:
        groups.append(
            PrefillGroup(
                model_name=f"{model_name}-dense-tp{tp}-bf16snap",
                Hv=hv,
                tps=[tp],
                full_prompt_lens=_DENSE_PROMPT_LENS,
                is_varlen=False,
                output_final_state=False,
                max_num_batched_tokens="full_prompt_len",
            )
        )
        groups.append(
            PrefillGroup(
                model_name=f"{model_name}-dense-tp{tp}-fp32snap",
                Hv=hv,
                tps=[tp],
                full_prompt_lens=_DENSE_PROMPT_LENS,
                is_varlen=False,
                output_final_state=False,
                max_num_batched_tokens="full_prompt_len",
                snapshot_dtype=torch.float32,
            )
        )
    return groups


def _k5_varlen_groups(model_name: str, hv: int) -> list[PrefillGroup]:
    """Varlen prefill: TP x seqlen x total T x bf16/fp32 snapshot."""
    groups: list[PrefillGroup] = []
    for tp in _K5_TPS:
        groups.append(
            PrefillGroup(
                model_name=f"{model_name}-varlen-tp{tp}-bf16snap",
                Hv=hv,
                tps=[tp],
                full_prompt_lens=_VARLEN_SEQLENS,
                max_num_batched_tokens=_VARLEN_TOTAL_T,
            )
        )
        groups.append(
            PrefillGroup(
                model_name=f"{model_name}-varlen-tp{tp}-fp32snap",
                Hv=hv,
                tps=[tp],
                full_prompt_lens=_VARLEN_SEQLENS,
                max_num_batched_tokens=_VARLEN_TOTAL_T,
                snapshot_dtype=torch.float32,
            )
        )
    return groups


_PREFILL_GROUPS = [
    *_k5_dense_groups(K5_MODELS["35b"]["label"], K5_MODELS["35b"]["Hv"]),
    *_k5_dense_groups(K5_MODELS["397b"]["label"], K5_MODELS["397b"]["Hv"]),
    *_k5_varlen_groups(K5_MODELS["35b"]["label"], K5_MODELS["35b"]["Hv"]),
    *_k5_varlen_groups(K5_MODELS["397b"]["label"], K5_MODELS["397b"]["Hv"]),
]

# Full tuner catalog. ``csrc/gdn_k5/chunk_gdn_h_opt_tune.py`` loads this module
# by path and zips these two lists, so both must stay module-level and aligned.
PREFILL_PARAMS = expand_groups(_PREFILL_GROUPS)
PREFILL_TEST_IDS = [repr(p) for p in PREFILL_PARAMS]


# -- Helpers -------------------------------------------------------------


def _dtype_size(dtype: torch.dtype) -> int:
    return torch.empty(0, dtype=dtype, device="cpu").element_size()


def _build_context_lens(full_prompt_len, max_tokens=32768):
    context_lens = []
    remaining = max_tokens
    while remaining > 0:
        cur = min(full_prompt_len, remaining)
        context_lens.append(cur)
        remaining -= cur
    return context_lens


def _build_cu_seqlens(context_lens, device="cuda"):
    return torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(context_lens, device=device), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )


def _case_seed(context_lens, case: PrefillArgs) -> int:
    """Per-case seed, so inputs do not depend on how many cases ran first.

    ``crc32`` rather than the builtin ``hash`` keeps it stable across
    processes regardless of ``PYTHONHASHSEED``.
    """
    return zlib.crc32(f"{case!r}|{list(context_lens)}".encode()) & 0x7FFFFFFF


def _make_inputs(case: PrefillArgs, context_lens, *, stable_coupling=False):
    """Build the K5 operands as the serving stack hands them over.

    ``k`` is GQA token-major ``[B, T, Hg, K]``; ``w``/``u`` are the head-major
    ``[B, H, T, K/V]`` contiguous buffers K4 produces (the un-permuted
    ``w_orig``/``u_orig`` views go to the torch reference only).
    """
    torch.manual_seed(_case_seed(context_lens, case))
    Hg, H = case.Hg, case.H
    device = "cuda"

    if case.is_varlen:
        cu_seqlens = _build_cu_seqlens(context_lens, device=device)
        T_total = int(cu_seqlens[-1].item())
        B, N = 1, len(context_lens)
    else:
        cu_seqlens = None
        T_total = sum(context_lens)
        B = case.dense_batch
        N = B

    dtype = case.dtype
    scale = 0.01 if stable_coupling else 0.1
    k = torch.randn(B, T_total, Hg, case.K, dtype=dtype, device=device) * scale
    w_orig = torch.randn(B, T_total, H, case.K, dtype=dtype, device=device) * scale
    u_orig = torch.randn(B, T_total, H, case.V, dtype=dtype, device=device) * scale

    if not case.use_g:
        g = None
    else:
        gate_scale = -1e-4 if stable_coupling else -0.5
        gh = torch.randn(B, H, T_total, dtype=torch.float32, device=device).abs()
        gh *= gate_scale
        if stable_coupling:
            # Weak chunk-local decay preserves cross-block state coupling.
            bos = 0
            for length in context_lens:
                for start in range(bos, bos + length, case.BT):
                    end = min(start + case.BT, bos + length)
                    gh[..., start:end] = gh[..., start:end].cumsum(dim=-1)
                bos += length
        else:
            gh = gh.cumsum(dim=-1)
        g = gh.contiguous() if case.g_head_major else gh.transpose(1, 2).contiguous()

    w_c = w_orig.permute(0, 2, 1, 3).contiguous()
    u_c = u_orig.permute(0, 2, 1, 3).contiguous()

    # Allocate in f32 first so the reference built off this tensor stays clean,
    # then cast down when a bf16 state is asked for.
    state_scale = 0.1 if stable_coupling else 0.01
    h0 = (
        torch.randn(N, H, case.V, case.K, dtype=torch.float32, device=device)
        * state_scale
    )
    if case.ssm_state_dtype != torch.float32:
        h0 = h0.to(case.ssm_state_dtype)

    return k, w_orig, u_orig, w_c, u_c, g, h0, cu_seqlens


def _build_prefill_metadata(context_lens, cu_seqlens, chunk_size: int = 64):
    """Prebuild the GDR chunk schedule a serving stack builds once per forward
    pass. Skipping it makes each wrapper rediscover the chunk counts with a
    blocking D2H copy. None for dense shapes, where the wrappers read the batch
    layout straight off the tensor shapes.
    """
    if cu_seqlens is None:
        return None
    return build_gated_delta_rule_prefill_metadata(
        list(context_lens),
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )


def _hip_k5_supported(case: PrefillArgs) -> bool:
    """The HIP K5 kernel only handles K=V=128, bf16 inputs, chunk_size=64."""
    return (
        _HAS_HIP_K5
        and case.K == 128
        and case.V == 128
        and case.dtype == torch.bfloat16
        and case.BT == 64
    )


def _normalize_opt_v_new(vn_opt):
    """Convert the kernels' v_new layout [B, H, T, V] back to [B, T, H, V]."""
    return vn_opt.permute(0, 2, 1, 3).contiguous()


# -- Pure-PyTorch reference ----------------------------------------------


def ref_chunk_gated_delta_rule_fwd_h(
    k,
    w,
    u,
    g,
    initial_state=None,
    output_final_state=False,
    chunk_size=64,
    cu_seqlens=None,
    g_head_major=False,
):
    """Reference in FP32 for correctness checking. Never timed."""
    B, T, Hg_dim, K_dim = k.shape
    H_dim, V_dim = u.shape[-2], u.shape[-1]
    BT_dim = chunk_size
    if cu_seqlens is None:
        NT = ceildiv(T, BT_dim)
    else:
        seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        NT = sum(ceildiv(int(seq_len), BT_dim) for seq_len in seq_lens)
    gqa_ratio = H_dim // Hg_dim

    h_out = k.new_zeros(B, NT, H_dim, V_dim, K_dim, dtype=torch.float32)
    v_new_out = torch.zeros_like(u, dtype=torch.float32)

    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    final_state = (
        torch.zeros(N, H_dim, V_dim, K_dim, dtype=torch.float32, device=k.device)
        if output_final_state
        else None
    )

    for b_idx in range(B):
        if cu_seqlens is not None:
            seqs = [
                (s, cu_seqlens[s].item(), cu_seqlens[s + 1].item()) for s in range(N)
            ]
        else:
            seqs = [(b_idx, 0, T)]

        chunk_offset = 0
        for seq_idx, bos, eos in seqs:
            seq_len = eos - bos
            seq_nt = ceildiv(seq_len, BT_dim)

            for i_h in range(H_dim):
                i_hg = i_h // gqa_ratio
                h_state = torch.zeros(
                    V_dim, K_dim, dtype=torch.float32, device=k.device
                )
                if initial_state is not None:
                    h_state = initial_state[seq_idx, i_h].float().clone()

                for i_t in range(seq_nt):
                    t_start = i_t * BT_dim
                    t_end = min(t_start + BT_dim, seq_len)
                    actual_bt = t_end - t_start

                    h_out[b_idx, chunk_offset + i_t, i_h] = h_state.clone()

                    w_chunk = w[b_idx, bos + t_start : bos + t_end, i_h].float()
                    u_chunk = u[b_idx, bos + t_start : bos + t_end, i_h].float()
                    b_v = u_chunk - w_chunk @ h_state.T
                    v_new_out[b_idx, bos + t_start : bos + t_end, i_h] = b_v

                    # g sequence for (b_idx, i_h) under either 3-D layout.
                    if g is None:
                        g_seq = None
                    elif g_head_major:
                        g_seq = g[b_idx, i_h]
                    else:
                        g_seq = g[b_idx, :, i_h]

                    mask = torch.zeros(BT_dim, dtype=torch.float32, device=k.device)
                    mask[:actual_bt] = 1.0
                    if g_seq is None:
                        # No decay: valid rows gate to 1, matching the kernel's
                        # pure padding masking under USE_G=False.
                        gate = mask[:actual_bt]
                    else:
                        last_idx = bos + t_end - 1
                        g_last = g_seq[last_idx].float()
                        g_chunk = g_seq[bos + t_start : bos + t_end].float()
                        gate = torch.where(
                            mask[:actual_bt].bool(),
                            torch.exp(g_last - g_chunk),
                            torch.zeros_like(g_chunk),
                        )
                        h_state = h_state * torch.exp(g_last)
                    b_v_gated = b_v * gate.unsqueeze(-1)

                    k_chunk = k[b_idx, bos + t_start : bos + t_end, i_hg].float()
                    b_v_gated_cast = b_v_gated.to(k.dtype).float()
                    h_state = h_state + b_v_gated_cast.T @ k_chunk

                if output_final_state:
                    final_state[seq_idx, i_h] = h_state

            chunk_offset += seq_nt

    return h_out, v_new_out.to(u.dtype), final_state


# -- Benchmark -----------------------------------------------------------


@benchmark()
def test_chunk_gdn_prefill_h_blocked(context_lens, mode, state_dtype, init_state):
    """Check cross-block state coupling and empty requests."""
    tag = f"blocked_{mode}_{state_dtype}_h0{init_state}"
    context_lens = list(context_lens)
    state_dtype = _STATE_DTYPES[state_dtype]
    case = PrefillArgs(
        K=128,
        V=128,
        Hk=4,
        Hv=16,
        tp=1,
        full_prompt_len=max(context_lens),
        model_name="K5-blocked",
        is_varlen=mode == "varlen",
        max_num_batched_tokens=sum(context_lens),
        context_lens=context_lens,
        trace_tag=tag,
        output_final_state=True,
        g_head_major=True,
        ssm_state_dtype=state_dtype,
    )
    k, w_orig, u_orig, w_c, u_c, g, h0, cu = _make_inputs(
        case, context_lens, stable_coupling=True
    )
    if not init_state:
        h0 = None  # exercises the use_initial_state=False specialization
    # Production and oracle gates use log2 and natural-log scales, respectively.
    g_log2 = g * math.log2(math.e)
    metadata = _build_prefill_metadata(context_lens, cu)
    ref_h, ref_vn, ref_fs = ref_chunk_gated_delta_rule_fwd_h(
        k,
        w_orig,
        u_orig,
        g=g,
        initial_state=h0,
        output_final_state=True,
        chunk_size=case.BT,
        cu_seqlens=cu,
        g_head_major=True,
    )
    common = {
        "initial_state": h0,
        "output_final_state": True,
        "chunk_size": case.BT,
        "cu_seqlens": cu,
        "state_dtype": state_dtype,
        "snapshot_dtype": None,
        "prefill_metadata": metadata,
        "use_exp2": True,
    }

    total_chunks = sum(ceildiv(length, case.BT) for length in context_lens)
    flops = 4 * total_chunks * case.BT * case.H * case.K * case.V
    nbytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (k, w_c, u_c, g_log2, h0)
        if tensor is not None
    )
    nbytes += u_c.numel() * u_c.element_size()
    nbytes += total_chunks * case.H * case.V * case.K * k.element_size()
    if h0 is not None:
        nbytes += h0.numel() * h0.element_size()
    ret = {"gfx": get_gfx_runtime()}
    # The gate needs every request non-empty, a long-enough sequence and a bounded
    # blocks x heads work per longest-sequence chunk; a row that silently fell back
    # to serial would not test the blocked kernels. Mirrors the wrapper's gate.
    chunk_counts = [ceildiv(n, case.BT) for n in context_lens]
    total_blocks = sum(
        ceildiv(
            count,
            max(_BLOCKED_MIN_BLOCK_CHUNKS, ceildiv(count, _GDN_K5_TARGET_SEGMENTS)),
        )
        for count in chunk_counts
    )
    expect_blocked = (
        all(n > 0 for n in context_lens)
        and max(chunk_counts) >= _BLOCKED_MIN_CHUNKS
        and total_blocks * case.H <= _BLOCKED_MAX_WORK_PER_CHUNK * max(chunk_counts)
    )
    with mock.patch.object(
        _k5_mod,
        "_chunk_gated_delta_rule_fwd_h_blocked",
        wraps=_k5_mod._chunk_gated_delta_rule_fwd_h_blocked,
    ) as blocked:
        (h, vn, fs), us = run_perftest(
            lambda: chunk_gated_delta_rule_fwd_h_flydsl_opt(
                k, w_c, u_c, g=g_log2, g_head_major=True, **common
            )
        )
    assert (blocked.call_count > 0) == expect_blocked, (
        f"{tag}: expected {'blocked' if expect_blocked else 'serial'} path, "
        f"got {'blocked' if blocked.call_count else 'serial'}"
    )
    # tol_err_ratio=0.0: any mismatching element raises; err is the mismatch ratio.
    err = max(
        assertAllclose(
            ref_h.to(dtypes.fp32),
            h.to(dtypes.fp32),
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=0.0,
            msg=f"{tag}: K5 h snapshots",
        ),
        assertAllclose(
            ref_vn.to(dtypes.fp32),
            _normalize_opt_v_new(vn).to(dtypes.fp32),
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=0.0,
            msg=f"{tag}: K5 v_new",
        ),
        assertAllclose(
            ref_fs.to(dtypes.fp32),
            fs.to(dtypes.fp32),
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=0.0,
            msg=f"{tag}: K5 final_state",
        ),
    )
    if 0 in context_lens and h0 is not None:
        empty_idx = context_lens.index(0)
        assert torch.equal(
            fs[empty_idx], h0[empty_idx]
        ), f"{tag}: empty-sequence final state must equal initial state"
    ret["flydsl us"] = us
    ret["flydsl TFLOPS"] = flops / us / 1e6
    ret["flydsl TB/s"] = nbytes / us / 1e6
    ret["flydsl err"] = err
    return ret


def _build_case(model, tp, seqlen, total_tokens, mode, snapshot_dtype, state_dtype):
    """Materialise the ``PrefillArgs`` for one sweep row.

    Dense rows mirror ``_k5_dense_groups`` (single segment, no final state);
    varlen rows mirror ``_k5_varlen_groups`` (``total_tokens // seqlen`` equal
    segments, final state written back).
    """
    spec = K5_MODELS[model]
    return PrefillArgs(
        K=128,
        V=128,
        Hk=16,
        Hv=spec["Hv"],
        tp=tp,
        full_prompt_len=seqlen,
        model_name=f"{spec['label']}-{mode}",
        max_num_batched_tokens=total_tokens,
        is_varlen=mode == "varlen",
        output_final_state=mode == "varlen",
        ssm_state_dtype=_STATE_DTYPES[state_dtype],
        snapshot_dtype=_SNAPSHOT_DTYPES[snapshot_dtype],
    )


@benchmark()
def test_chunk_gdn_prefill_h(
    model, tp, seqlen, total_tokens, mode, snapshot_dtype, state_dtype
):
    case = _build_case(
        model, tp, seqlen, total_tokens, mode, snapshot_dtype, state_dtype
    )
    context_lens = case.resolve_context_lens()
    k, w_orig, u_orig, w_c, u_c, g, h0, cu = _make_inputs(case, context_lens)
    ofs = case.output_final_state
    H, Hg, K, V, BT = case.H, case.Hg, case.K, case.V, case.BT

    # Triton/HIP consume a head-major g; FlyDSL takes the layout flag directly.
    g_hm = None
    if g is not None:
        g_hm = g if case.g_head_major else g.transpose(1, 2).contiguous()

    # Shared by every backend; without it the D2H stall would show up in the
    # measurement as host behaviour the production path does not have.
    metadata = _build_prefill_metadata(context_lens, cu)

    if case.is_varlen:
        B, N = 1, len(context_lens)
        total_chunks = sum(ceildiv(n, BT) for n in context_lens)
    else:
        B = N = case.dense_batch
        total_chunks = B * ceildiv(sum(context_lens), BT)
    T_flat = int(cu[-1].item()) if cu is not None else sum(context_lens)

    ref_h, ref_vn, ref_fs = ref_chunk_gated_delta_rule_fwd_h(
        k,
        w_orig,
        u_orig,
        g=g,
        initial_state=h0,
        output_final_state=ofs,
        chunk_size=BT,
        cu_seqlens=cu,
        g_head_major=case.g_head_major,
    )

    common = {
        "initial_state": h0,
        "output_final_state": ofs,
        "chunk_size": BT,
        "cu_seqlens": cu,
        "state_dtype": case.ssm_state_dtype,
        "snapshot_dtype": case.snapshot_dtype,
        "prefill_metadata": metadata,
        # ``g`` is natural-log space and the reference decays with ``exp``, so
        # the kernels must apply the LOG2E scale (exp2(x*LOG2E) == exp(x)). The
        # default True would read ``g`` as log2-space, a mismatch masked only by
        # gates decaying to 0.
        "use_exp2": False,
    }
    candidates = {
        "flydsl": lambda: chunk_gated_delta_rule_fwd_h_flydsl_opt(
            k, w_c, u_c, g=g, g_head_major=case.g_head_major, **common
        ),
        "triton": lambda: chunk_gated_delta_rule_fwd_h_opt_vk(
            k, w_c, u_c, g=g_hm, **common
        ),
    }
    # Unsupported shapes leave the HIP cells nan rather than dropping the row.
    if _hip_k5_supported(case):
        candidates["hip"] = lambda: chunk_gated_delta_rule_fwd_h_hip_fn(
            k, w_c, u_c, g=g_hm, g_head_major=True, **common
        )

    # Two bf16 MFMA GEMMs against the [V, K] state per (chunk, head):
    #   v_new = u - w @ h^T   ([BT,K] @ [K,V])  -> 2*BT*K*V
    #   h    += v_gated^T @ k ([V,BT] @ [BT,K]) -> 2*BT*V*K
    # Elementwise gate work is negligible. Padded tokens count, since a partial
    # chunk costs a full one.
    flops = 4 * (total_chunks * BT) * H * K * V
    esz = k.element_size()
    snap_esz = _dtype_size(case.snapshot_dtype or case.dtype)
    state_esz = _dtype_size(case.ssm_state_dtype)
    nbytes = (
        T_flat * Hg * K * esz  # k in
        + T_flat * H * K * esz  # w in
        + T_flat * H * V * esz  # u in
        + (T_flat * H * 4 if g is not None else 0)  # g in (fp32 cumulative gate)
        + T_flat * H * V * esz  # v_new out
        # the per-chunk h snapshots dominate: one [V, K] tile per chunk and head
        + total_chunks * H * V * K * snap_esz
        + N * H * V * K * state_esz  # initial state in
        + (N * H * V * K * state_esz if ofs else 0)  # final state out
    )

    ret = {"gfx": get_gfx(), "B": B, "N": N, "H": H, "T_flat": T_flat}
    for name, fn in candidates.items():
        (h, vn, fs), us = run_perftest(fn)

        # Output contract shared by all three backends.
        assert h.shape == (B, total_chunks // B, H, V, K), f"{name}: h shape {h.shape}"
        assert h.dtype == (case.snapshot_dtype or k.dtype), f"{name}: h dtype {h.dtype}"
        assert vn.shape == (B, H, T_flat, V), f"{name}: v_new shape {vn.shape}"
        if ofs:
            assert fs.shape == (N, H, V, K), f"{name}: final_state shape {fs.shape}"
            assert fs.dtype == case.ssm_state_dtype, f"{name}: fs dtype {fs.dtype}"
        else:
            assert fs is None, f"{name}: expected no final_state"

        err = assertAllclose(
            ref_h.to(dtypes.fp32),
            h.to(dtypes.fp32),
            rtol=2e-2,
            atol=2e-2,
            msg=f"{name}: K5 h snapshots",
        )
        err = max(
            err,
            assertAllclose(
                ref_vn.to(dtypes.fp32),
                _normalize_opt_v_new(vn).to(dtypes.fp32),
                rtol=2e-2,
                atol=2e-2,
                msg=f"{name}: K5 v_new",
            ),
        )
        if ofs:
            err = max(
                err,
                assertAllclose(
                    ref_fs.to(dtypes.fp32),
                    fs.to(dtypes.fp32),
                    rtol=2e-2,
                    atol=2e-2,
                    msg=f"{name}: K5 final_state",
                ),
            )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err

    return ret


def _sweep_rows(args, model):
    """Cartesian sweep of the CLI axes, minus the combinations K5 cannot run.

    Dense prefill is one contiguous prompt, so ``total_tokens`` is pinned to
    ``seqlen`` there and only shapes varlen batches (N = total_tokens //
    seqlen). Rows that collapse onto the same shape are dropped.
    """
    rows, seen = [], set()
    for tp, mode, seqlen, total, snap, state in itertools.product(
        args.tp,
        args.mode,
        args.seqlen,
        args.total_tokens,
        args.snapshot_dtype,
        args.state_dtype,
    ):
        if mode == "dense":
            total = seqlen
        elif total < seqlen:
            continue  # a varlen batch needs at least one full segment
        row = (model, tp, seqlen, total, mode, snap, state)
        if row not in seen:
            seen.add(row)
            rows.append(row)
    return rows


def _blocked_sweep_rows(args):
    """Cartesian sweep of the blocked-dispatch CLI axes."""
    rows = []
    for lens, mode, state, init in itertools.product(
        args.context_lens,
        args.blocked_mode,
        args.blocked_state_dtype,
        args.init_state,
    ):
        # str2tuple returns a bare int for a single value ("8257" -> 8257).
        lens = (lens,) if isinstance(lens, int) else tuple(lens)
        if mode == "dense" and len(lens) != 1:
            continue  # dense is a single prompt
        rows.append((lens, mode, state, init))
    return rows


def main():
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        aiter.logger.warning("GDN prefill K5 unsupported on %s; skipping", gfx)
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=list(K5_MODELS),
        nargs="*",
        default=["35b"],
        help=f"""Qwen3.5 GDN variant (sets Hv).
        {", ".join(f"{n}: Hv={s['Hv']}" for n, s in K5_MODELS.items())}
        e.g.: --model 35b 397b""",
    )
    parser.add_argument(
        "--tp",
        type=int,
        choices=_K5_TPS,
        nargs="*",
        default=[1, 8],
        help="""Tensor-parallel degree; H = Hv // tp, Hg = 16 // tp.
        e.g.: --tp 1 2 4 8""",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["dense", "varlen"],
        nargs="*",
        default=["dense", "varlen"],
        help="""Launch path. dense = one prompt, no final state;
        varlen = cu_seqlens batch, final state written back.
        e.g.: --mode varlen""",
    )
    parser.add_argument(
        "-t",
        "--seqlen",
        type=int,
        nargs="*",
        default=[1024, 4096],
        help=f"""Per-sequence prompt length (the dense prompt length, or the
        varlen segment length). Catalog values: dense {_DENSE_PROMPT_LENS},
        varlen {_VARLEN_SEQLENS}.
        e.g.: --seqlen 1024 4096""",
    )
    parser.add_argument(
        "--total-tokens",
        type=int,
        nargs="*",
        default=[8192],
        help=f"""Scheduler token budget for the varlen path (batch size
        N = total_tokens // seqlen); ignored by dense, which always runs one
        seqlen-long prompt. Catalog values: {_VARLEN_TOTAL_T}.
        e.g.: --total-tokens 8192 32768""",
    )
    parser.add_argument(
        "--snapshot-dtype",
        type=str,
        choices=list(_SNAPSHOT_DTYPES),
        nargs="*",
        default=["bf16", "fp32"],
        help="""Per-chunk h snapshot store dtype (bf16 = k.dtype default).
        e.g.: --snapshot-dtype bf16 fp32""",
    )
    parser.add_argument(
        "--state-dtype",
        type=str,
        choices=list(_STATE_DTYPES),
        nargs="*",
        default=["fp32"],
        help="""Persistent SSM initial/final state dtype.
        e.g.: --state-dtype fp32 bf16""",
    )
    parser.add_argument(
        "--context-lens",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(8257,), (8192, 0), (8257, 4097)],
        help="""Per-request prompt lengths of one blocked-sweep batch
        (comma-separated; 0 = empty request, varlen only).
        e.g.: --context-lens 8257 8192,0 8257,4097""",
    )
    parser.add_argument(
        "--blocked-mode",
        type=str,
        choices=["dense", "varlen"],
        nargs="*",
        default=["dense", "varlen"],
        help="""Blocked sweep launch path. dense = one prompt (B=1, no
        cu_seqlens), final state written back; varlen = cu_seqlens batch.
        e.g.: --blocked-mode varlen""",
    )
    parser.add_argument(
        "--blocked-state-dtype",
        type=str,
        choices=list(_STATE_DTYPES),
        nargs="*",
        default=["bf16", "fp32"],
        help="""SSM initial/final state dtype for the blocked sweep.
        e.g.: --blocked-state-dtype bf16 fp32""",
    )
    parser.add_argument(
        "--init-state",
        type=int,
        choices=[1, 0],
        nargs="*",
        default=[1, 0],
        help="""Pass an initial state (1) or none (0) in the blocked sweep.
        e.g.: --init-state 1 0""",
    )
    args = parser.parse_args()

    if gfx == "gfx950" and not flydsl_runtime_env.run_only:
        df = pd.DataFrame(
            [
                test_chunk_gdn_prefill_h_blocked(*row)
                for row in _blocked_sweep_rows(args)
            ]
        )
        aiter.logger.info(
            "chunk_gdn_prefill_h blocked dispatch summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
    else:
        aiter.logger.warning(
            "Skipping blocked dispatch cases: requires gfx950 and run-only disabled "
            "(gfx=%s, run_only=%s)",
            gfx,
            flydsl_runtime_env.run_only,
        )

    for model in args.model:  # one table per model (Hv differs -> different shapes)
        df = [test_chunk_gdn_prefill_h(*row) for row in _sweep_rows(args, model)]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "chunk_gdn_prefill_h (%s) summary (markdown):\n%s",
            K5_MODELS[model]["label"],
            df.to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
    # The default invocation also runs the decode/verify matrix in this process.
    if len(sys.argv) == 1 and get_gfx_runtime() in SUPPORTED_GFX:
        if __package__:
            from .flydsl_tests.test_flydsl_linear_attention import main as main_decode
        else:
            from flydsl_tests.test_flydsl_linear_attention import main as main_decode

        with torch.device("cuda"):
            main_decode()
