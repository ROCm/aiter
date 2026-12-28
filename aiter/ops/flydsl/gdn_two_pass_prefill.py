# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated DeltaNet chunked prefill on gfx950 in two launches (FlyDSL).

The first launch computes what does not depend on the recurrent state, for all
64-token chunks in parallel, into scratch memory; the second walks each sequence's
chunks in order with its state on chip. The state pool, fp32 or bf16, is updated in
place, and the state before one requested chunk per sequence can be written out,
also into other rows of the pool, which serving stacks use as a prefix-cache
snapshot.

``gdn_fused_prefill.py`` runs the same recurrence in one launch, for bf16 pools only.
The results of the two are not bit-identical.

Callers gate on :func:`gdn_two_pass_prefill_supported` and keep their
multi-kernel path wherever it returns False.
"""

from __future__ import annotations

import torch

from .gdn_fused_prefill import (
    _KD,
    _MAX_BYTES,
    _VD,
    _flat,
    _is_gfx950,
    _num_cus,
    _span,
    _token_major,
)
from .kernels.gdn.gdn_two_pass_prefill import (
    BT,
    FS_ELEMS,
    TP_ELEMS,
    compile_gdn_two_pass_prefill,
)
from .kernels.tensor_shim import _run_compiled, torch_stream

# A launch passes the length of a tensor as an int32.
_MAX_ELEMS = 2**31 - 1
_STATE_DTYPES = (torch.float32, torch.bfloat16)
# Value heads per q/k head: the first kernel needs 34 + 6 * H / Hg KiB of 160 KiB LDS.
_MAX_REP = 21


def _pick_walk(
    T: int, N: int, H: int, Hg: int, max_seqlen: int | None, device: torch.device
) -> tuple[int, bool]:
    """V slice per workgroup of the walk, and whether the workgroups are grouped by
    XCD: each takes neighbouring ones, which read the same K heads.

    LDS holds one workgroup per CU, so a call takes about the longer of two times:
    the longest sequence's chunks one after the other, and all chunks spread over
    the CUs. The slice of 32 walks a chunk faster than that of 64 but has twice as
    many chunks to spread; it is taken while the first time is the longer one.
    Without ``max_seqlen`` all sequences count as equally long.

    Grouping by XCD is faster for one sequence and, by measurement, for several
    with two V heads a K head. Past one workgroup per CU the longest sequence's
    would queue on one XCD while others are idle.
    """
    cus = _num_cus(device)
    # The batch's tokens, in sequences as long as the longest.
    n_long = N if max_seqlen is None else T / max_seqlen
    BV = 32 if (_VD // 32) * H * n_long <= cus else 64
    n_wg = (_VD // BV) * N * H
    grouped = N == 1 or (BV == 32 and H <= 2 * Hg and n_wg <= cus)
    return BV, grouped and n_wg % 8 == 0


def _slots(T: int, N: int) -> int:
    """Chunk slots of the scratch: sequence n owns those from cu[n] // BT + n on,
    and the last one is always empty."""
    return T // BT + N + 1


def _scratch_fits(T: int, N: int, H: int) -> bool:
    """Whether the bf16 scratch, 16 times the fp32 one, is under 4 GiB: a sequence
    reads it from its first slot to the last slot of the batch."""
    return _slots(T, N) * H * TP_ELEMS * 2 < _MAX_BYTES


def gdn_two_pass_prefill_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
) -> bool:
    """Whether :func:`gdn_two_pass_prefill_fwd` serves these operands.

    Supported: gfx950; bf16 q/k [1, T, Hg, 128] and v [1, T, H, 128] with
    contiguous heads (token stride free, e.g. views of a packed projection);
    fp32 g/beta [1, T, H] with unit head stride; a contiguous fp32 or bf16 state pool
    [slots, H, 128, 128] of less than 2^31 elements; H a multiple of Hg, up to 21
    times; q/k/v/g/beta/o spans and the scratch under 4 GiB (32-bit buffer byte
    offsets). The scratch grows with the number of sequences, counted here as one
    per pool slot.

    Unlike ``gdn_fused_prefill_supported``, it declines nothing for speed.
    """
    if not (_token_major(q, _KD) and _token_major(k, _KD) and _token_major(v, _VD)):
        return False
    T, Hg = q.shape[1], q.shape[2]
    H = v.shape[2]
    tensors = (q, k, v, g, beta, ssm_states)
    return (
        T > 0
        and k.shape == q.shape
        and v.shape[1] == T
        and H % Hg == 0
        and H <= _MAX_REP * Hg
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and v.dtype is torch.bfloat16
        and g.dtype is torch.float32
        and beta.dtype is torch.float32
        and ssm_states.dtype in _STATE_DTYPES
        and g.shape == (1, T, H)
        and beta.shape == (1, T, H)
        and g.stride(2) == 1
        and beta.stride(2) == 1
        and ssm_states.dim() == 4
        and tuple(ssm_states.shape[1:]) == (H, _VD, _KD)
        and ssm_states.is_contiguous()
        and ssm_states.numel() <= _MAX_ELEMS
        and all(t.is_cuda and t.device == q.device for t in tensors)
        and all(
            _span(t, d) * t.element_size() < _MAX_BYTES
            for t, d in ((q, _KD), (k, _KD), (v, _VD), (g, 1), (beta, 1))
        )
        # o. The walk stores it in rounds of up to 3 chunks: rows past the end are
        # dropped, unless their offsets wrap at 4 GiB into the first rows.
        and (T + 3 * BT) * H * _VD * 2 < _MAX_BYTES
        and _scratch_fits(T, ssm_states.shape[0], H)
        and _is_gfx950()
    )


def gdn_two_pass_prefill_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int | None = None,
    track_state: torch.Tensor | None = None,
    track_chunk_idx: torch.Tensor | None = None,
    track_state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    stream=None,
) -> torch.Tensor:
    """Varlen GDN chunked prefill (BT=64) with in-kernel q/k l2norm.

    Args:
        q, k: [1, T, Hg, 128] bf16, un-normalized.
        v: [1, T, H, 128] bf16. A NaN or Inf in a sequence's k or v can spread to the
            last outputs and the final states of the sequences before it.
        g: [1, T, H] fp32 per-token log decay (natural log).
        beta: [1, T, H] fp32, post-sigmoid.
        ssm_states: [slots, H, V, K] fp32 or bf16 state pool, read and updated in place.
            Each sequence starts from its slot's current contents unless
            ``has_initial_state`` says otherwise, so without that flag the
            slot of a new sequence must be zeroed beforehand.
        cache_indices: [N] pool slot per sequence. Non-negative entries must
            be unique within the batch: sequences sharing a slot race on its
            read-modify-write. Negative entries (padding) are skipped: no pool
            slot or track row is touched and that sequence's rows of ``o``
            are left uninitialized.
        cu_seqlens: [N + 1] token offsets of the packed sequences, from 0.
        max_seqlen: tokens of the longest sequence, an int. Only the speed depends
            on it (``_pick_walk``). Without it, with up to 8 value heads, a batch
            of more than 64 / H sequences can be slower than on the multi-kernel
            path when one of them holds most tokens: 1.2 times as long at H = 8.
        track_state: optional [>= N, H, V, K], fp32 or of the pool's dtype. Row n
            receives the state before chunk ``track_chunk_idx[n]`` of sequence n, so
            after 64 times as many tokens. Rows with a negative or out-of-range chunk
            index are left untouched.
        track_chunk_idx: [N] int chunk index per sequence, required with
            ``track_state``.
        track_state_indices: optional [N] row of ``track_state`` per sequence, in
            place of row n; a negative one stores nothing. ``track_state`` then has
            any number of rows and may be ``ssm_states``. The rows of the tracked
            sequences must be distinct, and in ``ssm_states`` none of them in
            ``cache_indices``: another sequence could start from the snapshot.
        has_initial_state: optional [N] bool (or int) per sequence. False
            rows start from a zero state and ignore their slot's contents; the
            final state is still written to the slot. None loads every slot.
        scale: attention scale, defaults to 128 ** -0.5.
        stream: launch stream; defaults to the current stream. Another one must
            already wait for whatever writes the operands, which must stay allocated
            until the launch has run. The output is from that stream's memory pool.

    Returns:
        o: [1, T, H, 128] bf16, freshly allocated. Only the tokens of
        non-padded sequences are written; the rows of padded sequences are left
        uninitialized.
    """
    if not gdn_two_pass_prefill_supported(q, k, v, g, beta, ssm_states):
        raise ValueError(
            "gdn_two_pass_prefill_fwd: unsupported operands "
            f"q={tuple(q.shape)} {q.dtype}, v={tuple(v.shape)} {v.dtype}, "
            f"g={g.dtype}, beta={beta.dtype}, ssm_states={tuple(ssm_states.shape)} "
            f"{ssm_states.dtype}; gate on gdn_two_pass_prefill_supported."
        )
    T, Hg = q.shape[1], q.shape[2]
    H = v.shape[2]
    N = cu_seqlens.numel() - 1
    # With padding there can be more sequences than pool slots.
    if not _scratch_fits(T, N, H):
        raise ValueError(f"the scratch of {N} sequences does not fit in 4 GiB")
    # An int alone: comparing a GPU tensor would wait for the GPU.
    if max_seqlen is not None and not (isinstance(max_seqlen, int) and max_seqlen > 0):
        raise ValueError("max_seqlen must be a positive int")
    has_track = track_state is not None
    has_rows = track_state_indices is not None
    has_init_flag = has_initial_state is not None
    if has_track:
        if track_chunk_idx is None:
            raise ValueError("track_state needs track_chunk_idx")
        if (
            track_state.dtype not in (torch.float32, ssm_states.dtype)
            or not track_state.is_contiguous()
            or track_state.numel() > _MAX_ELEMS
            or (track_state.shape[0] < N and not has_rows)
            or tuple(track_state.shape[1:]) != (H, _VD, _KD)
        ):
            raise ValueError(
                "track_state must be contiguous [>= N, H, 128, 128], fp32 or of the "
                f"pool's dtype, of less than 2^31 elements, got {tuple(track_state.shape)} "
                f"{track_state.dtype}"
            )
    elif has_rows:
        raise ValueError("track_state_indices needs track_state")
    per_sequence = {
        "cache_indices": cache_indices,
        "track_chunk_idx": track_chunk_idx if has_track else None,
        "track_state_indices": track_state_indices,
        "has_initial_state": has_initial_state,
    }
    for name, tensor in per_sequence.items():
        if tensor is not None and (tensor.dim() != 1 or tensor.numel() < N):
            raise ValueError(f"{name} must be 1-D with at least {N} entries")
    others = {"cu_seqlens": cu_seqlens, "track_state": track_state, **per_sequence}
    for name, tensor in others.items():
        if tensor is not None and tensor.device != q.device:
            raise ValueError(f"{name} must be on {q.device}, got {tensor.device}")

    if stream is None:
        stream = torch.cuda.current_stream(q.device)
    # The launch must come after the conversions, and the memory allocated here is
    # freed on return, maybe before the launch has run: both need the launch's stream.
    with torch.cuda.stream(torch_stream(stream)):
        o = q.new_empty(1, T, H, _VD)
        if N < 1:
            return o
        cu = cu_seqlens.to(torch.int32).contiguous()
        # The kernels do not use what stands in for an argument left out.
        idx, trk, rows, init = (
            cu if tensor is None else tensor[:N].to(torch.int32).contiguous()
            for tensor in per_sequence.values()
        )
        n_slots = _slots(T, N)
        tp = torch.empty(n_slots * H * TP_ELEMS, dtype=torch.bfloat16, device=q.device)
        fs = torch.empty(n_slots * H * FS_ELEMS, dtype=torch.float32, device=q.device)
        BV, remap = _pick_walk(T, N, H, Hg, max_seqlen, q.device)
        exe = compile_gdn_two_pass_prefill.lazy(
            H=H,
            Hg=Hg,
            BV=BV,
            RING=3 if BV == 32 else 2,
            REMAP=remap,
            HAS_INIT_FLAG=has_init_flag,
            HAS_TRACK=has_track,
            POOL_BF16=ssm_states.dtype is torch.bfloat16,
            TRACK_BF16=has_track and track_state.dtype is torch.bfloat16,
            # At least 8, so that batches of 2 to 256 sequences share one binary.
            SEQ_BITS=0 if N == 1 else max(8, (N - 1).bit_length()),
            scale=_KD**-0.5 if scale is None else float(scale),
        )
        _run_compiled(
            exe,
            _flat(q, _KD),
            _flat(k, _KD),
            _flat(v, _VD),
            _flat(g, 1),
            _flat(beta, 1),
            cu,
            idx,
            ssm_states.view(-1),
            o.view(-1),
            init,
            tp,
            fs,
            q.stride(1),
            k.stride(1),
            v.stride(1),
            g.stride(1),
            beta.stride(1),
            T,
            N,
            n_slots,
            (_VD // BV) * N * H,
            trk,
            (track_state if has_track else ssm_states).view(-1),
            rows,
            int(has_rows),
            stream,
            specialization_key=q.device,
        )
    return o


__all__ = ["gdn_two_pass_prefill_fwd", "gdn_two_pass_prefill_supported"]
