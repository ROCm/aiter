# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated DeltaProduct decode (forward only), gfx950.

Gated DeltaProduct (GDP) is the gated delta rule with ``N`` Householder updates for each
token (https://arxiv.org/abs/2502.10297). One kernel launch does the causal convolution,
the gates, the updates, the output and, as an option, the output gate with an RMSNorm. A
sequence can have a window of more than one token, for speculative decoding. The state
after each token of the window then goes to its own slot.
"""

import functools
import math

import torch

from aiter.ops.triton.gated_delta_net.fused_gdn_decode_qkvz import (
    _arch_supported,
    _gluon_supported,
)
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

_CONV_WIDTH = 4
_MAX_UPDATES = 4
_MAX_WINDOW = 8
_HEAD_DIMS = ((128, 64),)  # (K, V) with a unit test.
_LAYOUTS = ("qkv", "vkq")


@functools.cache
def _launch_config() -> dict:
    config_dir = resolve_config_dir(
        "attention", "GATED_DELTA_PRODUCT_DECODE", backend="gluon"
    )
    return dict(load_config_json(f"{config_dir}/DEFAULT.json")["any"])


def gated_delta_product_decode_supported(
    num_updates: int, window: int, k_dim: int, v_dim: int
) -> tuple[bool, str]:
    """Return ``(supported, reason)`` for :func:`gated_delta_product_decode`."""
    for probe in (_arch_supported, _gluon_supported):
        supported, reason = probe()
        if not supported:
            return False, reason
    if not 1 <= num_updates <= _MAX_UPDATES:
        return False, f"num_updates must be 1 to {_MAX_UPDATES}, got {num_updates}"
    if not 1 <= window <= _MAX_WINDOW:
        return False, f"the window must be 1 to {_MAX_WINDOW} tokens, got {window}"
    if (k_dim, v_dim) not in _HEAD_DIMS:
        return False, f"(k_dim, v_dim) must be in {_HEAD_DIMS}, got {(k_dim, v_dim)}"
    return True, ""


def _row_stride(name: str, x: torch.Tensor, shape: tuple, dtype: torch.dtype) -> int:
    """Check an input and return the distance between its rows, in elements."""
    if tuple(x.shape) != shape or x.dtype != dtype:
        raise ValueError(
            f"{name} must be {shape} {dtype}, got {tuple(x.shape)} {x.dtype}"
        )
    if x.shape[0] and not x[0].is_contiguous():
        raise ValueError(f"the rows of {name} must be contiguous, got {x.stride()}")
    return x.stride(0)


def gated_delta_product_decode(
    qkv: torch.Tensor,
    decay_logits: torch.Tensor,
    update_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weight: torch.Tensor,
    states: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    layout: str = "qkv",
    decay_lower_bound: float | None = None,
    scale: float | None = None,
    gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    """Gated DeltaProduct of the next tokens of each sequence. Updates the convolution
    states and the states in place.

    ``T`` is the number of tokens, ``B`` the sequences, ``W`` the tokens in a window,
    ``H`` the heads, ``N`` the updates for each token and ``S`` the slots of the pools.
    The rows of an input can have a larger stride.

    Args:
        qkv: Projections before the convolution ``[T, C]``, bf16, with
            ``C = H * (K + N * K + N * V)`` channels.
        decay_logits: ``[T, H]``, bf16. The decay in log space is
            ``g = -exp(a_log) * softplus(decay_logits + dt_bias)``.
        update_logits: ``[T, H * N]``, bf16. The update weight ``beta`` is the sigmoid.
        a_log: ``[H]``, fp32.
        dt_bias: ``[H]``, fp32.
        conv_states: Tokens before the convolution ``[S, C, W + 2]`` or longer, bf16,
            with any strides. A call writes the last two tokens before the window, and
            then the window.
        conv_weight: ``[C, 4]``, bf16.
        states: State pool ``[S, H, V, K]``, fp32.
        state_indices: int32 ``[B]``, or ``[B, W]`` for windows of more than one token.
            The state after token t of sequence i goes to slot ``state_indices[i, t]``.
            The convolution state is in slot ``state_indices[i, 0]``. Negative indices
            are padding. If the first index of a sequence is negative, or the index of
            the state that it starts from, its outputs are zero and its states do not
            change. Another token with a negative index does not store its state.
        cu_seqlens: int32 ``[B + 1]``. Sequence i has the tokens ``cu_seqlens[i]`` to
            ``cu_seqlens[i + 1]``, not more than ``W``. The outputs of the tokens after
            the last sequence are zero. Default: each sequence has ``W`` tokens.
        num_accepted_tokens: int32 ``[B]``, 1 to ``W``: how many tokens of the window
            before this one stay. The sequence starts from the state after the last of
            them. Default: 1.
        layout: Order of the channels. ``"qkv"``: q ``[H, K]``, k ``[H, N, K]``, v
            ``[H, N, V]``, and update logits ``[H, N]``. ``"vkq"``: v ``[N, H, V]``, k
            ``[N, H, K]``, q ``[H, K]``, and update logits ``[N, H]``.
        decay_lower_bound: Smallest ``g``. Default: no bound.
        scale: Factor of the outputs. Default: ``1 / sqrt(K)``.
        gate: Optional ``[T, H, V]``, bf16. The outputs are multiplied by its SiLU.
        norm_weight: Optional ``[H * V]``, bf16. RMSNorm of each head with this weight,
            after the gate.
        norm_eps: Epsilon of the RMSNorm.

    Returns:
        Outputs ``[T, H, V]``, bf16.

    Raises:
        ValueError: An input is not in the range of the kernel. Call
            :func:`gated_delta_product_decode_supported` first.
    """
    num_slots, num_heads, v_dim, k_dim = states.shape
    num_tokens = qkv.shape[0]
    num_updates = update_logits.shape[1] // num_heads
    if state_indices.dim() == 1:
        state_indices = state_indices[:, None]
    num_seqs, window = state_indices.shape
    supported, reason = gated_delta_product_decode_supported(
        num_updates, window, k_dim, v_dim
    )
    if not supported:
        raise ValueError(reason)
    if layout not in _LAYOUTS:
        raise ValueError(f"layout must be in {_LAYOUTS}, got {layout!r}")
    bf16, fp32, int32 = torch.bfloat16, torch.float32, torch.int32
    q_dim = num_heads * k_dim
    channels = q_dim + num_updates * num_heads * (k_dim + v_dim)
    num_updates_all = num_updates * num_heads
    qkv_stride = _row_stride("qkv", qkv, (num_tokens, channels), bf16)
    decay_stride = _row_stride(
        "decay_logits", decay_logits, (num_tokens, num_heads), bf16
    )
    update_stride = _row_stride(
        "update_logits", update_logits, (num_tokens, num_updates_all), bf16
    )
    for name, x in (("a_log", a_log), ("dt_bias", dt_bias)):
        _row_stride(name, x[None], (1, num_heads), fp32)
    conv_length = max(conv_states.shape[-1], window + _CONV_WIDTH - 2)
    conv_shape = (conv_states.shape[0], channels, conv_length)
    if tuple(conv_states.shape) != conv_shape or conv_states.dtype != bf16:
        raise ValueError(
            f"conv_states must be {conv_shape} {bf16}, got "
            f"{tuple(conv_states.shape)} {conv_states.dtype}"
        )
    _row_stride("conv_weight", conv_weight[None], (1, channels, _CONV_WIDTH), bf16)
    if conv_weight.data_ptr() % 8:  # The kernel loads the weights of a channel as one.
        raise ValueError("the address of conv_weight must be a multiple of 8 bytes")
    state_shape = (num_slots, num_heads, v_dim, k_dim)
    state_stride = _row_stride("states", states, state_shape, fp32)
    _row_stride("state_indices", state_indices, (num_seqs, window), int32)
    if cu_seqlens is not None:
        _row_stride("cu_seqlens", cu_seqlens[None], (1, num_seqs + 1), int32)
    elif num_tokens != num_seqs * window:
        raise ValueError(f"{num_tokens} tokens in {num_seqs} windows of {window}")
    if num_accepted_tokens is not None:
        accepted = num_accepted_tokens[None]
        _row_stride("num_accepted_tokens", accepted, (1, num_seqs), int32)
    gate_stride = 0
    if gate is not None:
        gate_stride = _row_stride("gate", gate, (num_tokens, num_heads, v_dim), bf16)
    if norm_weight is not None:
        _row_stride("norm_weight", norm_weight[None], (1, num_heads * v_dim), bf16)
    _LOGGER.info(
        "GATED_DELTA_PRODUCT_DECODE: qkv=%s, states=%s, state_indices=%s, layout=%s, "
        "gate=%s, norm=%s",
        tuple(qkv.shape),
        tuple(states.shape),
        tuple(state_indices.shape),
        layout,
        gate is not None,
        norm_weight is not None,
    )
    o = qkv.new_empty(num_tokens, num_heads, v_dim)
    if not num_tokens or not num_seqs:
        return o.zero_()

    # Import late: this module must load when Triton has no Gluon.
    from aiter.ops.triton._gluon_kernels.gfx950.gated_delta_net.gated_delta_product_decode import (
        _gated_delta_product_decode_kernel,
    )

    if layout == "qkv":
        first_q, first_k, first_v = 0, q_dim, q_dim * (1 + num_updates)
        head_step, update_step = num_updates, 1
    else:
        first_v, first_k = 0, num_updates_all * v_dim
        first_q = first_k + num_updates * q_dim
        head_step, update_step = 1, num_heads
    config = _launch_config()
    _gated_delta_product_decode_kernel[(num_seqs * num_heads,)](
        qkv,
        decay_logits,
        update_logits,
        a_log,
        dt_bias,
        conv_states,
        conv_weight.view(torch.int64),
        states,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        gate,
        norm_weight,
        o,
        num_seqs,
        num_tokens,
        -math.inf if decay_lower_bound is None else decay_lower_bound,
        k_dim**-0.5 if scale is None else scale,
        norm_eps,
        qkv_stride,
        decay_stride,
        update_stride,
        conv_states.stride(0),
        state_stride,
        state_indices.stride(0),
        gate_stride,
        H=num_heads,
        N=num_updates,
        K=k_dim,
        V=v_dim,
        W=window,
        FIRST_Q=first_q,
        FIRST_K=first_k,
        FIRST_V=first_v,
        HEAD_STEP=head_step,
        UPDATE_STEP=update_step,
        CHANNEL_STRIDE=conv_states.stride(1),
        TAP_STRIDE=conv_states.stride(2),
        NUM_WARPS=config["num_warps"],
        **config,
    )
    return o
