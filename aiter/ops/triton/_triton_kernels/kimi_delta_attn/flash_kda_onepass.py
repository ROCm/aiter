# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-pass FlashKDA on gfx1250: which calls take it, the plan and the scratch.

Three HIP launches replace K1, pass A, the scan and pass C of ``flash_kda.py``:

  1. ``onepass_chain`` walks each segment once, from state 0 and from the
     identity at the same time, and stores the raw outputs of both walks.
  2. ``onepass_scan`` chains the segments and writes the states.
  3. ``onepass_output`` adds both outputs and applies the fused norm.

A prompt that no bin cuts needs less: launch 1 walks it once, from its real start
state, and writes its states. If that holds for all prompts, launch 2 does not run,
and with short bins launch 1 applies the norm and launch 3 does not run either.
The kernels take up to 32 prompts. A step with up to 64 prompts runs in two calls.

``flash_kda_fwd`` calls this module after its argument checks.
Opt-in: the comma-separated list in ``VLLM_K31_HIP_KERNELS`` has to hold ``kda_prefill``.
``AITER_FDA_ONEPASS=0`` turns it off again. All other calls run as before.
"""

import bisect
import ctypes
import functools
import itertools
import logging
import math
import os

import torch

from aiter.ops.triton._triton_kernels.kimi_delta_attn import chunk_fwd, flash_kda
from aiter.ops.triton._triton_kernels.kimi_delta_attn.flash_kda import _workspace
from aiter.ops.triton.utils.device_info import get_num_sms
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()
_K = 128
_HEADS = (24, 12)  # the library has one build for each: 96 heads on 4 or 8 ranks
_MAX_TOKENS = 8192  # largest prefill step of the server


@functools.cache
def _hip():
    try:
        from aiter.ops.triton._hip_kernels.gfx1250.kimi_delta_attn import flash_kda_hip

        flash_kda_hip.load()
    except (ImportError, OSError, AttributeError) as exc:
        _LOGGER.info("FlashKDA could not import the one-pass kernels %s", exc)
        return None
    return flash_kda_hip


def _on(name, default):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def onepass_covers(
    q,
    k,
    g,
    v,
    beta,
    out,
    out_gate,
    *,
    norm_weight,
    state_cache,
    state_indices,
    has_initial_state,
    A_log,
    dt_bias,
    checkpoint_offsets,
    checkpoint_state,
    checkpoint_state_indices,
    lower_bound,
    chunks_per_seg,
) -> bool:
    """Whether the tensors have the layout of the paged model prefill."""
    pick = os.getenv("VLLM_K31_HIP_KERNELS", "")
    if (
        "kda_prefill" not in {name.strip() for name in pick.split(",")}
        or not _on("AITER_FDA_ONEPASS", "1")
        or chunks_per_seg is not None
        or os.getenv("CHUNK_DELTA_ATTN_FLASH_KDA_SEG", "").strip()
        or q.shape[0] != 1
        or q.shape[1] > _MAX_TOKENS
        or q.shape[2] not in _HEADS
        or q.shape[3] != _K
        or lower_bound != -5.0
        or not q.is_cuda
        or torch.cuda.current_device() != q.device.index
        or get_num_sms() != 256
        or state_cache is None
        or out is None
        or dt_bias is None
    ):
        return False
    H, pitch = q.shape[2], beta.stride(1)
    dense = (q, k, g, v, out)
    flat = (norm_weight, A_log, dt_bias, state_indices, has_initial_state)
    if (
        any(t.dtype != torch.bfloat16 for t in (*dense, beta, out_gate, norm_weight))
        or any(t.shape != q.shape for t in (*dense, out_gate))
        or not all(t.is_contiguous() for t in (*dense, *flat))
        or beta.shape != q.shape[:-1]
        or beta.stride(2) != 1
        or out_gate.stride()[1:] != (pitch, _K, 1)
        or pitch % 8
        or 2 * ((q.shape[1] - 1) * pitch + H * _K) > 2**32  # 32-bit row offsets
        or any(t.dtype != torch.float32 for t in (A_log, dt_bias, state_cache))
        or A_log.numel() != H
        or dt_bias.numel() != H * _K
        or state_indices.dtype != torch.int32
        or has_initial_state.dtype != torch.bool
        or state_cache.stride(0) % 16
        or state_cache.shape[0] < 1
    ):
        return False
    tensors = (*dense, *flat, out_gate, state_cache)
    if checkpoint_offsets is not None:
        if (
            checkpoint_state is None
            or checkpoint_state_indices is None
            or checkpoint_offsets.dtype != torch.int32
            or checkpoint_state_indices.dtype not in (torch.int32, torch.int64)
            or checkpoint_state.stride(0) % 16
            or checkpoint_state.stride(0) < H * _K * _K  # rows that overlap
            or not checkpoint_offsets.is_contiguous()
            or not checkpoint_state_indices.is_contiguous()
        ):
            return False
        tensors += (checkpoint_offsets, checkpoint_state_indices, checkpoint_state)
    return (
        beta.device == q.device
        and all(t.device == q.device and t.data_ptr() % 16 == 0 for t in tensors)
        and _hip() is not None
    )


def _faster(chunks, H):
    """Whether these kernels beat the others for prompts of ``chunks``: one prompt from
    65 tokens on. The others run several prompts side by side and need the time of the
    longest one. Here all chunks share the CUs, and every other prompt adds a segment.
    """
    longest, others = max(chunks), len(chunks) - 1
    if not others:
        return longest >= 3
    return longest >= 8 + H * (others + (sum(chunks) - longest) / 60) / 10


def _fit(chunks, most, least):
    """First chunk of up to ``most`` bins for whole prompts, then the number of chunks.
    The bins are as short as possible, but not below ``least``. A prompt that is longer
    gets several bins of its own."""

    def fill(size):
        cuts, end = [0], 0
        for n in chunks:
            if n > size:
                cuts += [end] * (end > cuts[-1])
                cuts += [end + cut for cut in _cuts(n, -(-n // size))[1:]]
            elif end + n - cuts[-1] > size:
                cuts.append(end)
            end += n
        return cuts + [end] * (end > cuts[-1])

    def fits(size):
        return len(fill(size)) <= most + 1

    sizes = range(sum(chunks) + 1)
    return fill(bisect.bisect_left(sizes, True, lo=least, key=fits))


def _longest(cuts):
    return max(b - a for a, b in itertools.pairwise(cuts))


@functools.lru_cache(maxsize=4)
def _whole_cuts(chunks, H):
    """Bins that cut no prompt, one for each prompt if there are enough, and the
    longest one."""
    cuts = [0, *itertools.accumulate(chunks)]
    if len(chunks) > 256 // H:
        cuts = _fit(chunks, 256 // H, max(chunks))
    return cuts, _longest(cuts)


@functools.lru_cache(maxsize=4)
def _mixed_cuts(chunks, H):
    """Bins that cut only the long prompts, and the longest one. By the rule of
    ``_bins`` they are not too short."""
    even = -(-sum(chunks) * H // 256)
    cuts = _fit(chunks, 256 // H, max(even, round(math.sqrt(max(chunks) / 1.5))))
    return cuts, _longest(cuts)


def _whole(chunks, H):
    """Whether no bin shall cut a prompt. The longest bin sets the time, and a cut makes
    it shorter. But then the scan has to run: that costs as much as 6 chunks of a bin,
    2 more for every prompt that is cut, and more with longer bins."""
    size = _mixed_cuts(chunks, H)[1]
    cut = sum(n > size for n in chunks)
    return _whole_cuts(chunks, H)[1] <= 6 + 2 * cut + 1.5 * size


def _mixed(chunks, H):
    """Whether only the long prompts shall be cut: always, if a prompt fits in a bin."""
    return min(chunks) <= _mixed_cuts(chunks, H)[1]


def _cuts(chunks, bins):
    """First chunk of ``bins`` equal bins, then ``chunks``. The last bin is never
    the longest one: it may hold a checkpoint close to the end."""
    return [-(-b * chunks // bins) for b in range(bins + 1)]


def _bins(chunks, longest, H):
    """Number of bins, at most one workgroup per CU. A chunk of a bin costs the chain
    launch 1.5 times as much as a bin of the longest prompt costs the scan. The chain
    takes 4 chunks at a time: one more bin if that saves a round."""
    most = min(256 // H, chunks)
    bins = min(most, max(1, round(chunks * math.sqrt(1.5 / longest))))
    rounds = -(-chunks // (4 * bins))
    return bins + (bins < most and chunks <= 4 * (rounds - 1) * (bins + 1))


def _halves(seqs):
    """The first 32 prompts and the others: their numbers, their rows and their bounds
    in these rows."""
    for i in (0, _hip().MAX_SEQS):
        half = seqs[i : i + _hip().MAX_SEQS]
        bos, eos = half[0][0], half[-1][1]
        own = tuple((a - bos, b - bos) for a, b in half)
        yield slice(i, i + len(half)), slice(bos, eos), own


def _faster_twice(chunks, H):
    """Whether two calls beat the others for 33 to 64 prompts: always for 24 heads. The
    others need half the time for 12 heads, but the second call costs the same. So it
    takes a prompt that the others wait for, or many chunks."""
    return H >= 24 or max(chunks) >= 24 or sum(chunks) >= 200


@functools.lru_cache(maxsize=256)
def onepass_plan(seqs, T, H):
    """The plans of launch 1 and of launch 3 for prompts ``(bos, eos)``, and their kind.
    None: not for these kernels. For more than 32 prompts such plans for each half."""
    hip = _hip()
    lens = [eos - bos for bos, eos in seqs]
    ends = [0, *itertools.accumulate(lens)]
    if (
        min(lens, default=0) < 1  # the kernels know no empty prompts
        or len(lens) > 2 * hip.MAX_SEQS
        or ends[-1] != T
        or any(bos != end for (bos, _), end in zip(seqs, ends))
    ):
        return None
    chunks = tuple(-(-n // hip.CHUNK) for n in lens)
    if len(lens) > hip.MAX_SEQS:
        halves = [onepass_plan(own, own[-1][1], H) for _, _, own in _halves(seqs)]
        return halves if all(halves) and _faster_twice(chunks, H) else None
    total = sum(chunks)
    if _whole(chunks, H):
        cuts, longest = _whole_cuts(chunks, H)
        plan = hip.make_plan(lens, cuts)
        if longest <= 4:  # launch 1 has a wave for every 16 rows of a bin
            return plan, plan, "short"
        return plan, hip.make_plan(lens, _cuts(total, min(total, 256 // H))), "whole"
    if _mixed(chunks, H):
        cuts, kind = _mixed_cuts(chunks, H)[0], "mixed"
    elif _faster(chunks, H):
        cuts, kind = _cuts(total, _bins(total, max(chunks), H)), ""
    else:
        return None
    plan = hip.make_plan(lens, cuts)
    return plan, plan, kind


def _parts(plan, H):
    """Parts of a bin in the output launch, as a shift: two workgroups per CU. Long bins
    get twice as many, so that a CU whose loads come late does fewer of them."""
    chunks = plan.seq[plan.seqs] & 0xFFFF
    groups = 1024 if chunks > 20 * plan.bins else 512
    most = min(groups // (plan.bins * H), chunks // plan.bins)
    return max(most, 1).bit_length() - 1


def _scratch_sizes(plan, H, kind, ckpt):
    """Bytes for raw outputs, maps of the segments and checkpoints, and start states."""
    hip = _hip()
    segs = 0 if kind in ("whole", "short") else plan.bins + plan.seqs - 1
    sizes = (
        (plan.seq[plan.seqs] & 0xFFFF) * hip.CHUNK_BYTES,
        (segs + (plan.seqs * ckpt if segs else 0)) * hip.RECORD_BYTES,
        segs * hip.START_BYTES,
    )
    return [n * H for n in sizes]


def _scratch(sizes, device, scope):
    return _workspace("onepass", (sum(sizes),), torch.uint8, device, scope)


def onepass_fwd(*, seqs, **args):
    """``flash_kda_fwd`` for a call that ``onepass_covers`` and ``onepass_plan`` take."""
    if len(seqs) <= _hip().MAX_SEQS:
        _fwd(seqs=seqs, **args)
    else:
        for prompts, rows, own in _halves(seqs):
            half = dict(args)
            for name in ("q", "k", "g", "v", "beta", "out", "out_gate"):
                half[name] = args[name][:, rows]
            for name in ("state_indices", "has_initial_state"):
                half[name] = args[name].view(-1)[prompts]
            if args["checkpoint_offsets"] is not None:
                for name in ("checkpoint_offsets", "checkpoint_state_indices"):
                    half[name] = args[name].view(-1)[prompts]
            _fwd(seqs=own, **half)
    return args["out"], None


def _fwd(
    *,
    q,
    k,
    g,
    v,
    beta,
    A_log,
    dt_bias,
    scale,
    lower_bound,
    seqs,
    out,
    state_cache,
    state_indices,
    has_initial_state,
    out_gate,
    norm_weight,
    norm_eps,
    checkpoint_state,
    checkpoint_offsets,
    checkpoint_state_indices,
    scope,
):
    """The launches for up to 32 prompts."""
    hip, H = _hip(), q.shape[2]
    plan, out_plan, kind = onepass_plan(seqs, q.shape[1], H)
    ckpt = checkpoint_offsets is not None
    sizes = _scratch_sizes(plan, H, kind, ckpt)
    raw, maps, start = _scratch(sizes, q.device, scope).split(sizes)
    shared = dict(
        maps=maps,
        state_cache=state_cache,
        state_indices=state_indices,
        has_initial_state=has_initial_state,
        ckpt_state=checkpoint_state if ckpt else None,
        ckpt_offsets=checkpoint_offsets,
        ckpt_rows=checkpoint_state_indices if ckpt else None,
        plan=plan,
        heads=H,
        kind=kind,
    )
    norm = dict(out=out, out_gate=out_gate, norm_weight=norm_weight, norm_eps=norm_eps)
    chain = hip.onepass_chain(
        q=q,
        k=k,
        g=g,
        v=v,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        raw=raw,
        scale=scale,
        lower_bound=lower_bound,
        **shared,
        **(norm if kind == "short" else {}),
    )
    launches = [chain]
    if kind in ("", "mixed"):
        launches.append(hip.onepass_scan(start=start, **shared))
    if kind != "short":
        output = hip.onepass_output(
            raw=raw,
            start=start,
            plan=out_plan,
            heads=H,
            split=_parts(out_plan, H),
            kind=kind,
            **norm,
        )
        launches.append(output)
    _latest[:] = seqs, sizes, launches


_latest = []  # prompts, sizes of the scratch and launches of the latest call
_SETTINGS = ("VLLM_K31_HIP_KERNELS", "AITER_FDA_ONEPASS")
_SETTINGS += ("CHUNK_DELTA_ATTN_FLASH_KDA_SEG",)
_ANY_ADDRESS = ("beta", "cu_seqlens", "cu_seqlens_cpu")


def _call_key(args, host):
    """All that the way to the launches reads, but for the addresses."""
    key = [
        *args,
        ctypes.string_at(host.data_ptr(), host.nbytes),  # the prompts
        *map(os.getenv, _SETTINGS),
        chunk_fwd.AITER_FDA_ENABLE,
        flash_kda.AITER_FDA_USE_GLUON_K1,
        flash_kda.AITER_FDA_USE_GLUON_K2,
        get_num_sms(),
        torch.cuda.current_device(),
    ]
    for x in args.values():
        if isinstance(x, torch.Tensor):
            key += (x.shape, x.stride(), x.dtype, x.device)
        else:
            key.append(x)
    return tuple(key)


def _scope(device):
    stream = torch._C._cuda_getCurrentRawStream(device.index)
    capturing = torch.cuda.is_current_stream_capturing()
    return stream, flash_kda._capture_id(stream) if capturing else None


def _with_scratch(address, sizes, device, scope):
    raw = _scratch(sizes, device, scope).data_ptr()
    parts = zip(
        ("raw", "maps", "start"), itertools.accumulate(sizes, initial=raw), sizes
    )
    return address | {name: part if size else 0 for name, part, size in parts}


def onepass_repeats(fn):
    """Decorator of ``chunk_kimi_delta_attn``. All layers of a prefill step make the same
    call with other tensors. The way to the launches depends only on ``_call_key`` and on
    whether the tensors are aligned. So if a call came here, with its own tensors and not
    with copies, the next one like it repeats the launches with its own addresses."""
    if flash_kda.DEVICE_ARCH != "gfx1250":
        return fn
    kept = {}

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        bounds, host = kw.get("cu_seqlens"), kw.get("cu_seqlens_cpu")
        if (
            args
            or bounds is None
            or host is None
            or host.device.type != "cpu"
            or not (host.is_contiguous() and bounds.is_contiguous())
            or _LOGGER.get_logger().isEnabledFor(logging.INFO)  # fn logs every call
        ):
            return fn(*args, **kw)
        address = {
            n: x.data_ptr() for n, x in kw.items() if isinstance(x, torch.Tensor)
        }
        if any(a % 16 for n, a in address.items() if n not in _ANY_ADDRESS):
            return fn(**kw)
        key = _call_key(kw, host)
        if key not in kept:
            _latest.clear()
            result = fn(**kw)
            if _latest:
                (seqs, sizes, launches), device = _latest, kw["q"].device
                address = _with_scratch(address, sizes, device, _scope(device))
                if steps := _hip().repeatable(launches, address):
                    if len(kept) >= 256:
                        kept.clear()
                    kept[key] = seqs, sizes, steps
            return result
        (seqs, sizes, steps), device = kept[key], kw["q"].device
        scope = _scope(device)
        # flash_kda_fwd uploads these tables for new prompts
        flash_kda._host_tiles(
            seqs, flash_kda.FLASH_KDA_CHUNK, bounds.dtype, device, scope
        )
        _hip().repeat(steps, _with_scratch(address, sizes, device, scope))
        return kw["out"], None

    return wrapper
