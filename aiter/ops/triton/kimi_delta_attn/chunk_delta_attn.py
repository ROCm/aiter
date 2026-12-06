# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from flash-linear-attention: Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li

"""
Kimi Delta Attention (KDA) chunked forward and backward pass.

This is the public entry point for the ``chunk_delta_attn`` Triton kernels. The
signature mirrors ``fla.ops.kda.chunk_kda`` so serving stacks can swap the two
backends without reshaping tensors or re-deriving the gate.

When any tensor input requires grad, the call runs under an autograd function
whose backward is ``chunk_delta_attn_bwd``. It saves only the inputs and
recomputes the default pipeline's intermediates, as fla does with
``disable_recompute=False``.

Notes on the fla-compatible surface:
    * ``state_v_first`` is spelled as fla spells it from 0.5.1 onward. fla's
      pre-0.5.1 name ``transpose_state_layout`` is deliberately not accepted, so
      a shared argument dict requires fla >= 0.5.1 on the other side.
    * ``disable_recompute`` is accepted for signature parity but has no effect.
      In fla, ``True`` keeps the forward's intermediates alive for the backward
      to reuse. Here the backward always recomputes them from the inputs, which
      also lets the forward take the FlashKDA path, which materializes none.
    * ``allow_neg_eigval`` / ``return_intermediate_states`` / ``cp_context`` /
      ``cu_seqlens_cpu`` have no counterpart yet and are rejected rather than
      silently ignored.
    * Tensor arguments are made contiguous, as fla's ``@input_guard`` does,
      because some kernels below assume contiguous strides. On gfx1250 the
      FlashKDA kernels read q, k, v and g at their own token stride instead.
    * ``out``, the paged ``state_cache``, the fused output norm (``out_gate``,
      ``norm_weight``) and the prefill checkpoints are inference-only and are
      rejected when an input requires grad.
"""

import itertools

import torch

from aiter.ops.triton._triton_kernels.kimi_delta_attn import (
    chunk_delta_attn_bwd,
    chunk_delta_attn_fwd,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

# What the backward recomputes with: the default pipeline's chunk size, which is
# what an unset `chunk_size` falls back to there.
_BWD_DEFAULT_CHUNK_SIZE = 64


class _ChunkKimiDeltaAttnFunction(torch.autograd.Function):
    """Runs ``chunk_delta_attn_fwd``, saving only its inputs, and ``chunk_delta_attn_bwd``."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, A_log, dt_bias, initial_state, kwargs):
        kwargs = dict(kwargs)
        ctx.bwd_backend = kwargs.pop("bwd_backend")
        # save_fwd keeps the forward's intermediates for the FlyDSL backward
        # (memory for time); the Triton backward always recomputes.
        save_fwd = kwargs.pop("save_fwd") and ctx.bwd_backend == "flydsl"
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
        grads = chunk_delta_attn_bwd(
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
            backend=ctx.bwd_backend,
            fwd_intermediates=fwd_intermediates,
            **kwargs,
        )
        return (*grads, None)


def chunk_kimi_delta_attn(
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
    disable_recompute: bool = False,
    chunk_size: int | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
    state_cache: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    out_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    checkpoint_state_indices: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    bwd_backend: str = "triton",
    save_fwd: bool = False,
    fwd_backend: str = "triton",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    r"""
    Chunked Kimi Delta Attention using Triton.

    Differentiable w.r.t. every float tensor input (`q`, `k`, `v`, `g`, `beta`,
    `A_log`, `dt_bias`, `initial_state`) when any of them requires grad. The
    backward recomputes the default pipeline's intermediates at chunk size 64
    unless `chunk_size` is given, whichever path ran the forward.

    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`. GVA is applied if `HV > H`, in which
            case `HV` must be divisible by `H`.
        g (torch.Tensor):
            (forget) gate of shape `[B, T, HV, K]`.
            When `use_gate_in_kernel=False` this is the pre-computed decay in log
            space; when `True` it is the raw pre-activation input and the kernel
            fuses the `A_log` / `dt_bias` activation plus the chunk cumsum.
        A_log (torch.Tensor, optional):
            per-head log-scale of shape `[HV]`. Required when
            `use_gate_in_kernel=True`.
        dt_bias (torch.Tensor, optional):
            per-K-channel bias of shape `[HV * K]`, added to `g` before the gate
            activation. Default: `None`.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`. Raw logits when
            `use_beta_sigmoid_in_kernel=True`, post-sigmoid otherwise. Pass this
            in fp32 to keep the delta-rule write strength from being rounded to
            the input dtype.
        scale (float, optional):
            Scale factor for the attention scores. Default: `1 / sqrt(K)`.
        initial_state (torch.Tensor, optional):
            Initial state of shape `[N, HV, K, V]` (`[N, HV, V, K]` when
            `state_v_first=True`), for `N` input sequences. Any float dtype; the
            recurrence accumulates in fp32 whatever the state is stored as. For
            equal-length inputs `N` equals the batch size `B`. Default: `None`.
        output_final_state (bool):
            Whether to return the final state, same shape as `initial_state`.
            Its dtype is `initial_state`'s on the FlashKDA path and fp32 on the
            default pipeline. Default: `False`.
        use_qk_l2norm_in_kernel (bool):
            Whether to L2-normalize `q` and `k` before the recurrence.
        use_gate_in_kernel (bool):
            Whether to compute the log-space decay from `g` internally.
        use_beta_sigmoid_in_kernel (bool):
            Whether to apply `sigmoid` to `beta` before the recurrence.
        safe_gate (bool):
            Whether to use the sub-chunk intra kernel, which keeps the gate
            bounded across sub-chunk boundaries. Requires `lower_bound`.
        lower_bound (float, optional):
            Lower bound of the forget gate in log space. When set, the gate
            activation becomes `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`
            instead of `-exp(A_log) * softplus(g + dt_bias)`. Kimi uses `-5.0`.
        state_v_first (bool):
            Store the recurrent state V-first (`[V, K]`) instead of `[K, V]`.
        disable_recompute (bool):
            Ignored. In fla this keeps the forward's intermediates alive for
            the backward pass; here the backward always recomputes them, so
            the flag is accepted for signature parity only.
        chunk_size (int, optional):
            Chunk size, either 32 or 64. Default: `None`, which lets the
            library choose. fla has no counterpart and pins 64 internally, so
            nothing on the shared surface sets this.

            The choice is really which kernel runs. 32 is the two-kernel
            FlashKDA path's entry ticket, and it is picked when the rest of the
            call also qualifies for it: the fused gate, in-kernel l2norm and
            beta sigmoid, `safe_gate`, and `K = V = 128` without GVA. Anything
            else gets 64, which is the faster of the two inside the default
            pipeline. Passing 32 or 64 explicitly is honoured as given.

            FlashKDA agrees with the default pipeline to bf16 rather than
            exactly, as does 32 against 64 within the default pipeline itself.
            Set `AITER_FDA_ENABLE=0` to pin the default pipeline.
        cu_seqlens (torch.LongTensor, optional):
            Cumulative sequence lengths of shape `[N+1]` for variable-length
            inputs, consistent with the FlashAttention API. Default: `None`.
        out (torch.Tensor, optional):
            Caller-owned output buffer, same shape as `v`, and contiguous.
            Written in place rather than allocated and copied. Required with
            `state_cache`. FlashKDA-only; the default pipeline rejects this
            argument rather than ignoring it, as does a call that needs grad.
        state_cache (torch.Tensor, optional):
            Paged fp32 V-first cache `[slots, H, V, K]`. Replaces
            `initial_state`: sequence `n` is row `state_indices[n]`. Each
            slot's `[H, V, K]` plane must be dense; `stride(0)` may be padded.
            FlashKDA-only; the default pipeline rejects this argument rather
            than ignoring it, as does a call that needs grad.
        state_indices (torch.Tensor, optional):
            Int32 `[N]` cache row per sequence, each in `[0, slots)`. Required
            with `state_cache`. Trusted as given, not range-checked.
        has_initial_state (torch.Tensor, optional):
            Bool `[N]`. False starts that sequence from zero. Required with
            `state_cache`.
        out_gate (torch.Tensor, optional):
            `[B, T, HV, V]` gate of the fused output norm
            `o = rmsnorm(o) * norm_weight * sigmoid(out_gate)` (RMS over V,
            fp32 math). May be a strided token slice of a wider projection
            (head stride V, element stride 1). Fused into the output pass on
            the FlashKDA path.
        norm_weight (torch.Tensor, optional):
            `[V]` weight of the fused norm. Required with `out_gate`.
        norm_eps (float):
            Epsilon of the fused norm. Default: 1e-5.
        checkpoint_state (torch.Tensor, optional):
            fp32 `[rows, HV, V, K]` destination of mid-prefill state snapshots,
            in the paged `state_cache` layout. It can be `state_cache` itself.
        checkpoint_offsets (torch.Tensor, optional):
            Integer `[N]`. Snapshot each sequence's state after this many of its
            tokens. `0` skips the sequence. An offset that is not a multiple of
            32 or not less than the sequence length writes nothing. Needs
            `cu_seqlens` or `B` sequences, and the gfx950 Gluon FlashKDA path.
        checkpoint_state_indices (torch.Tensor, optional):
            Integer `[N]` destination row per sequence; a negative row skips the
            sequence. Default: row `n` for sequence `n`.
        cu_seqlens_cpu (torch.Tensor, optional):
            A CPU copy of `cu_seqlens`. The FlashKDA path then plans from it and
            does not read `cu_seqlens` back from the device (no host sync).
        bwd_backend (str):
            Backend of the backward pass: `"triton"`, or `"flydsl"` to run
            every backward stage on FlyDSL (gfx950, bf16, `K = V = 128`,
            chunk 64, no GVA, dense or varlen; other calls stay on Triton). The
            forward intermediates are recomputed by the Triton forward
            prologue either way. Default: `"triton"`.
        save_fwd (bool):
            Opt-in with `bwd_backend="flydsl"`: the forward keeps its
            intermediates (`g_cumsum`, `Aqk`, `Akk`, `w`, `u`, `qg`, `kg`) for
            the backward, which then skips the recompute (memory for time;
            the analogue of Megatron's `recompute_gdn`, #8739's `save_fwd`).
            Ignored by the Triton backward. Default: `False` (recompute).
        fwd_backend (str):
            Backend of the inference forward: `"triton"`, or `"flydsl"` for
            the FlyDSL chunk forward (`aiter.ops.flydsl.kda_chunk_fwd`):
            gfx950, bf16, `K = V = 128`, chunk 64, no GVA, dense or varlen, no
            `out` / `state_cache`; other calls raise. Its final state is fp32.
            When an input requires grad the forward stays on Triton.
            Default: `"triton"`.

    Returns:
        tuple[torch.Tensor, torch.Tensor | None]:
            - o (torch.Tensor): Outputs of shape `[B, T, HV, V]`.
            - final_state (torch.Tensor | None): Final state if
              `output_final_state=True` else `None`. `None` when
              `state_cache` is given, because the cache already holds it.

    Examples:
        >>> import torch
        >>> from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn
        >>> B, T, H, K, V = 1, 2048, 8, 128, 128
        >>> q = torch.randn(B, T, H, K, device='cuda', dtype=torch.bfloat16)
        >>> k = torch.randn(B, T, H, K, device='cuda', dtype=torch.bfloat16)
        >>> v = torch.randn(B, T, H, V, device='cuda', dtype=torch.bfloat16)
        >>> g = torch.randn(B, T, H, K, device='cuda', dtype=torch.bfloat16)
        >>> beta = torch.randn(B, T, H, device='cuda', dtype=torch.float32)
        >>> A_log = torch.randn(H, device='cuda', dtype=torch.float32)
        >>> dt_bias = torch.randn(H * K, device='cuda', dtype=torch.float32)
        >>> h0 = torch.zeros(B, H, K, V, device='cuda', dtype=torch.float32)
        >>> o, ht = chunk_kimi_delta_attn(
        ...     q, k, v, g, beta, A_log=A_log, dt_bias=dt_bias,
        ...     use_qk_l2norm_in_kernel=True,
        ...     use_gate_in_kernel=True,
        ...     use_beta_sigmoid_in_kernel=True,
        ...     safe_gate=True, lower_bound=-5.0,
        ...     initial_state=h0, output_final_state=True,
        ... )
    """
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
        scale = K**-0.5
    elif scale <= 0:
        raise ValueError(f"`scale` must be positive, got {scale}.")

    _LOGGER.info(
        "CHUNK_KIMI_DELTA_ATTN: q=%s, v=%s, scale=%s, chunk_size=%s, safe_gate=%s, lower_bound=%s, state_v_first=%s, varlen=%s",
        tuple(q.shape),
        tuple(v.shape),
        scale,
        chunk_size or "auto",
        safe_gate,
        lower_bound,
        state_v_first,
        cu_seqlens is not None,
    )

    # Match fla's `@input_guard`: several kernels below index their operands
    # with contiguous strides, so a view would be read as garbage. q, k, v, g
    # and beta are left to `chunk_delta_attn_fwd`, which packs them where needed.
    if A_log is not None:
        A_log = A_log.contiguous()
    if dt_bias is not None:
        dt_bias = dt_bias.contiguous()
    if initial_state is not None:
        initial_state = initial_state.contiguous()
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.contiguous()
    if state_indices is not None:
        state_indices = state_indices.contiguous()
    if has_initial_state is not None:
        has_initial_state = has_initial_state.contiguous()
    # state_cache is not packed: stride(0) may be padded. Packing it would
    # copy the pool and write a clone.

    tensors = (q, k, v, g, beta, A_log, dt_bias, initial_state)
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in tensors
    ):
        inference_only = {
            "out": out,
            "state_cache": state_cache,
            "out_gate": out_gate,
            "norm_weight": norm_weight,
            "checkpoint_state": checkpoint_state,
            "checkpoint_offsets": checkpoint_offsets,
            "checkpoint_state_indices": checkpoint_state_indices,
        }
        given = [n for n, t in inference_only.items() if t is not None]
        if given:
            raise ValueError(
                "inference-only arguments are not supported when an input "
                f"requires grad: {', '.join(given)}."
            )
        # `chunk_delta_attn_bwd` indexes the saved q, k, v and g with
        # contiguous strides, so pack them here rather than in the forward.
        q, k, v, g = (t.contiguous() for t in (q, k, v, g))
        tensors = (q, k, v, g) + tensors[4:]
        o, final_state = _ChunkKimiDeltaAttnFunction.apply(
            *tensors,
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
                "bwd_backend": bwd_backend,
                "save_fwd": save_fwd,
            },
        )
        return o.to(q.dtype), final_state

    if fwd_backend not in ("triton", "flydsl"):
        raise ValueError(
            f"`fwd_backend` must be 'triton' or 'flydsl', got {fwd_backend!r}."
        )
    if fwd_backend == "flydsl":
        if out is not None or state_cache is not None:
            raise ValueError(
                "fwd_backend='flydsl' does not support out or state_cache."
            )
        from aiter.ops.flydsl.kda_chunk_fwd import chunk_kda_fwd_flydsl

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

    o, final_state, *_ = chunk_delta_attn_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
        # Pinned off: it would only materialize `qg` for a backward, which
        # recomputes it anyway, and the scratch is discarded below either way.
        disable_recompute=False,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        state_v_first=state_v_first,
        out=out,
        state_cache=state_cache,
        state_indices=state_indices,
        has_initial_state=has_initial_state,
        out_gate=out_gate,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
        checkpoint_state_indices=checkpoint_state_indices,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    return (o if o.dtype == q.dtype else o.to(q.dtype)), final_state


def warmup_chunk_kimi_delta_attn(
    num_heads: int = 12,
    norm: bool = True,
    checkpoints: bool = True,
    beta_token_stride: int | None = None,
    state_row_stride: int | None = None,
    device: str | torch.device = "cuda",
) -> None:
    """Compile the FlashKDA kernel variants that a serving run reaches.

    Runs ``chunk_kimi_delta_attn`` once per representative prefill step (short,
    copier-wave and segmented steps; few and many sequences), with and without
    the fused norm and checkpoints. ``beta_token_stride`` and
    ``state_row_stride`` must match the caller's ``beta`` and ``state_cache``
    layouts, because both select a kernel variant. Writes only scratch tensors.
    """
    H, D = num_heads, 128
    steps = (
        [64],
        [1112] * 7,
        [7680],
        [2136, 4608],
        [6272] + [128] * 15,
        [1024] * 16,
        [128] * 64,
    )
    rows = max(map(len, steps)) + 1
    stride = state_row_stride or H * D * D
    pool = torch.zeros(rows * stride, dtype=torch.float32, device=device)
    cache = torch.as_strided(pool, (rows, H, D, D), (stride, D * D, D, 1))

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device)

    for lens in steps:
        T, n = sum(lens), len(lens)
        bounds = torch.tensor(
            [0, *itertools.accumulate(lens)], dtype=torch.int32, device="cpu"
        )
        width = beta_token_stride or H
        kw = {
            "q": rand(1, T, H, D),
            "k": rand(1, T, H, D),
            "v": rand(1, T, H, D),
            "g": rand(1, T, H, D),
            "beta": rand(T, width)[:, :H].unsqueeze(0),
            "A_log": torch.zeros(H, dtype=torch.float32, device=device),
            "dt_bias": torch.zeros(H * D, dtype=torch.float32, device=device),
            "use_qk_l2norm_in_kernel": True,
            "use_gate_in_kernel": True,
            "use_beta_sigmoid_in_kernel": True,
            "safe_gate": True,
            "lower_bound": -5.0,
            "state_v_first": True,
            "cu_seqlens": bounds.to(device),
            "cu_seqlens_cpu": bounds,
            "out": rand(1, T, H, D),
            "state_cache": cache,
            "state_indices": torch.arange(1, n + 1, dtype=torch.int32, device=device),
            "has_initial_state": torch.zeros(n, dtype=torch.bool, device=device),
        }
        for use_norm in {False, norm}:
            for use_ckpt in {False, checkpoints}:
                extra = {}
                if use_norm:
                    extra.update(
                        out_gate=rand(1, T, H, D),
                        norm_weight=torch.ones(D, dtype=torch.float32, device=device),
                    )
                if use_ckpt:
                    offsets = [(L - 1) // 64 * 64 for L in lens]
                    extra.update(
                        checkpoint_state=cache,
                        checkpoint_offsets=torch.tensor(
                            offsets, dtype=torch.int32, device=device
                        ),
                        checkpoint_state_indices=torch.zeros(
                            n, dtype=torch.int64, device=device
                        ),
                    )
                try:
                    chunk_kimi_delta_attn(**kw, **extra)
                except NotImplementedError:
                    if not use_ckpt:
                        raise
    torch.cuda.synchronize(device)
