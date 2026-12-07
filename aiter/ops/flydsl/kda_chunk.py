# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KDA chunk op (``chunk_kimi_delta_attn``) with the FlyDSL chunk backward.

``chunk_kda_flydsl`` takes the arguments of the Triton
``aiter.ops.triton.kimi_delta_attn.chunk_kimi_delta_attn`` that a training
step uses and returns the same ``(o, final_state)``. When an input requires
grad, the forward is the Triton ``chunk_delta_attn_fwd`` and the backward is
``chunk_kda_bwd_flydsl_full`` (every stage on FlyDSL) for the calls
``kda_bwd_flydsl_supported`` accepts (gfx950, bf16, ``K = V = 128``, chunk 64,
no GVA, dense or varlen), and the Triton ``chunk_delta_attn_bwd`` otherwise.
Without grad, the call is the Triton ``chunk_kimi_delta_attn``, or the FlyDSL
chunk forward with ``fwd_backend="flydsl"``.
"""

from __future__ import annotations

import torch

from aiter.ops.triton._triton_kernels.kimi_delta_attn import (
    chunk_delta_attn_bwd,
    chunk_delta_attn_fwd,
)
from aiter.ops.triton._triton_kernels.kimi_delta_attn.utils.index import (
    prepare_chunk_indices,
)
from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn

from .kda_chunk_bwd import chunk_kda_bwd_flydsl_full, kda_bwd_flydsl_supported

# The chunk size the backward recomputes with when the forward left it unset.
_BWD_DEFAULT_CHUNK_SIZE = 64


def chunk_kda_bwd(
    do,
    dht,
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state=None,
    cu_seqlens=None,
    chunk_size=_BWD_DEFAULT_CHUNK_SIZE,
    safe_gate=False,
    lower_bound=None,
    use_gate_in_kernel=False,
    A_log=None,
    dt_bias=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    state_v_first=False,
    fwd_intermediates=None,
    prepare=None,
):
    """``(dq, dk, dv, dg, dbeta, dA_log, ddt_bias, dh0)`` of the KDA chunk op.

    Arguments as the Triton ``chunk_delta_attn_bwd`` (contiguous inputs). The
    FlyDSL backward runs where ``kda_bwd_flydsl_supported`` accepts the call,
    the Triton backward otherwise. ``fwd_intermediates`` (the forward's
    prepare 10-tuple) and ``prepare`` (a registered forward-recompute
    backend, see ``register_fwd_prepare``) are used by the FlyDSL backward
    only; the Triton backward always recomputes.
    """
    if chunk_size not in (32, 64):
        raise ValueError(
            f"`chunk_size` must be either 32 or 64 for chunk_delta_attn, got {chunk_size}."
        )
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    is_varlen = cu_seqlens is not None
    chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size) if is_varlen else None
    kw = {
        "initial_state": initial_state,
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
        "chunk_size": chunk_size,
        "safe_gate": safe_gate,
        "lower_bound": lower_bound,
        "use_gate_in_kernel": use_gate_in_kernel,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
        "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel,
        "state_v_first": state_v_first,
    }
    if kda_bwd_flydsl_supported(
        H=H,
        HV=HV,
        K=K,
        V=V,
        chunk_size=chunk_size,
        is_varlen=is_varlen,
        dtype=q.dtype,
        B=B,
        cu_seqlens=cu_seqlens,
        T=T,
    ):
        return chunk_kda_bwd_flydsl_full(
            do,
            dht,
            q,
            k,
            v,
            g,
            beta,
            scale,
            prepare=prepare,
            fwd_intermediates=fwd_intermediates,
            **kw,
        )
    return chunk_delta_attn_bwd(do, dht, q, k, v, g, beta, scale, **kw)


class _ChunkKdaFlydslFunction(torch.autograd.Function):
    """Triton ``chunk_delta_attn_fwd`` forward, ``chunk_kda_bwd`` backward."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, A_log, dt_bias, initial_state, kwargs):
        kwargs = dict(kwargs)
        ctx.prepare = kwargs.pop("prepare")
        save_fwd = kwargs.pop("save_fwd")
        if save_fwd and kwargs["chunk_size"] is None:
            kwargs["chunk_size"] = _BWD_DEFAULT_CHUNK_SIZE
        o, final_state, *inter = chunk_delta_attn_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=initial_state,
            disable_recompute=save_fwd,
            **kwargs,
        )
        # chunk_delta_attn_fwd returns (g_cumsum, Aqk, Akk, w, u, qg, kg).
        saved = inter if save_fwd else []
        ctx.save_for_backward(
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            initial_state,
            kwargs["cu_seqlens"],
            *saved,
        )
        ctx.kwargs = {
            key: val
            for key, val in kwargs.items()
            if key not in ("cu_seqlens", "output_final_state")
        }
        return o, final_state

    @staticmethod
    def backward(ctx, do, dht):
        q, k, v, g, beta, A_log, dt_bias, initial_state, cu_seqlens, *inter = (
            ctx.saved_tensors
        )
        fwd_intermediates = None
        if inter:
            gc, Aqk, Akk, w, u, qg, kg = inter
            fwd_intermediates = (None, None, None, gc, w, u, qg, kg, Aqk, Akk)
        kwargs = dict(ctx.kwargs)
        if kwargs["chunk_size"] is None:
            kwargs["chunk_size"] = _BWD_DEFAULT_CHUNK_SIZE
        grads = chunk_kda_bwd(
            do=do,
            dht=dht,
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            fwd_intermediates=fwd_intermediates,
            prepare=ctx.prepare,
            **kwargs,
        )
        return (*grads, None)


def _check_args(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    initial_state,
    cu_seqlens,
    safe_gate,
    lower_bound,
    use_gate_in_kernel,
    scale,
):
    """The argument checks of the Triton ``chunk_kimi_delta_attn``; returns ``scale``."""
    B, T, H, K = q.shape
    HV = v.shape[2]
    if q.shape != k.shape:
        raise ValueError(
            f"q and k must have the same shape, got {q.shape} vs {k.shape}."
        )
    if K > 256:
        raise ValueError(f"Only key head dim <= 256 is supported, got {K}.")
    if HV % H != 0:
        raise ValueError(
            f"For GVA, num_v_heads (HV={HV}) must be divisible by num_qk_heads (H={H})."
        )
    if tuple(g.shape) != (B, T, HV, K):
        raise ValueError(f"g must have shape {(B, T, HV, K)}, got {tuple(g.shape)}.")
    if tuple(beta.shape) != (B, T, HV):
        raise ValueError(f"beta must have shape {(B, T, HV)}, got {tuple(beta.shape)}.")
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {B} when using "
                "`cu_seqlens`. Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                "The number of initial states is expected to be equal to the number "
                f"of input sequences, i.e., {len(cu_seqlens) - 1} rather than "
                f"{initial_state.shape[0]}."
            )
    if initial_state is not None and not initial_state.is_floating_point():
        raise ValueError(
            f"`initial_state` must be a float tensor, got {initial_state.dtype}."
        )
    if use_gate_in_kernel and A_log is None:
        raise ValueError("`A_log` must be provided when `use_gate_in_kernel=True`.")
    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError(
                "`lower_bound` must be specified when `safe_gate=True` and "
                "`use_gate_in_kernel=True`."
            )
        if not -5 <= lower_bound < 0:
            raise ValueError(
                f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}."
            )
    if scale is None:
        return K**-0.5
    if scale <= 0:
        raise ValueError(f"`scale` must be positive, got {scale}.")
    return scale


def chunk_kda_flydsl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    chunk_size: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    save_fwd: bool = False,
    prepare: str | None = None,
    fwd_backend: str = "triton",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    r"""Chunked Kimi Delta Attention with the FlyDSL backward.

    Arguments, shapes and results as ``chunk_kimi_delta_attn`` (Triton), whose
    inference-only arguments (``out``, ``state_cache``, the fused output norm,
    checkpoints) are not taken here. Differentiable w.r.t. every float tensor
    input when any of them requires grad.

    Args:
        save_fwd (bool):
            The forward keeps its intermediates (``g_cumsum``, ``Aqk``,
            ``Akk``, ``w``, ``u``, ``qg``, ``kg``) for the FlyDSL backward,
            which then skips the recompute (memory for time; the analogue of
            Megatron's ``recompute_gdn``). The Triton fallback ignores it.
            Default: ``False`` (recompute).
        prepare (str, optional):
            Forward-recompute backend of the FlyDSL backward, a name given to
            ``register_fwd_prepare``. None reads ``AITER_KDA_BWD_PREPARE``,
            then the tuned config, default ``"triton"``.
        fwd_backend (str):
            Backend of the inference forward (no input requires grad):
            ``"triton"``, or ``"flydsl"`` for the FlyDSL chunk forward
            (``aiter.ops.flydsl.kda_chunk_fwd``): gfx950, bf16, ``K = V = 128``,
            chunk 64, no GVA, dense or varlen; other calls raise. Its final
            state is fp32. When an input requires grad the forward stays on
            Triton. Default: ``"triton"``.
    """
    if fwd_backend not in ("triton", "flydsl"):
        raise ValueError(
            f"`fwd_backend` must be 'triton' or 'flydsl', got {fwd_backend!r}."
        )
    scale = _check_args(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        initial_state,
        cu_seqlens,
        safe_gate,
        lower_bound,
        use_gate_in_kernel,
        scale,
    )
    A_log, dt_bias, initial_state, cu_seqlens = (
        None if t is None else t.contiguous()
        for t in (A_log, dt_bias, initial_state, cu_seqlens)
    )
    tensors = (q, k, v, g, beta, A_log, dt_bias, initial_state)
    if not (
        torch.is_grad_enabled()
        and any(t is not None and t.requires_grad for t in tensors)
    ):
        if fwd_backend == "flydsl":
            from .kda_chunk_fwd import chunk_kda_fwd_flydsl

            return chunk_kda_fwd_flydsl(
                q,
                k,
                v,
                g,
                beta,
                scale,
                chunk_size=chunk_size,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                lower_bound=lower_bound,
                initial_state=initial_state,
                output_final_state=output_final_state,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
            )
        return chunk_kimi_delta_attn(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            state_v_first=state_v_first,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
        )
    # The backward indexes the saved inputs with contiguous strides.
    q, k, v, g = (t.contiguous() for t in (q, k, v, g))
    o, final_state = _ChunkKdaFlydslFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        initial_state,
        {
            "scale": scale,
            "output_final_state": output_final_state,
            "cu_seqlens": cu_seqlens,
            "chunk_size": chunk_size,
            "safe_gate": safe_gate,
            "lower_bound": lower_bound,
            "use_gate_in_kernel": use_gate_in_kernel,
            "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
            "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel,
            "state_v_first": state_v_first,
            "save_fwd": save_fwd,
            "prepare": prepare,
        },
    )
    return o.to(q.dtype), final_state
