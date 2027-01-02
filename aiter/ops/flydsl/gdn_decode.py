# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused Gated DeltaNet decode and MTP verify on gfx942 with an fp32 SSM state.

One launch per layer starts from the in_proj outputs in the flat layout of
Qwen3.5 / Qwen3.8 (``qkvz`` = [q | k | v | z], ``ba`` = [b | a]) and replaces the unpack, the causal conv1d update and the
gating + q/k L2 norm + delta-rule recurrence. The Gluon ``fused_gdn_decode_qkvz`` does
the same fusion but is gfx950-only; on gfx942, ``flydsl_gdr_decode`` and
``flydsl_gdr_mtp_sglang`` run only the recurrence and need a separate conv launch.
Callers gate on :func:`gdn_fused_decode_supported`. The interleaved Qwen3-Next layout
(``qkvz_layout="interleaved"``) has the same shapes and is rejected.

fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl
    One token per request. Updates the conv and SSM state pools in place and writes
    o [B, 1, HV, V] and, if given, a contiguous z [B, HV, V] for the gated norm.
fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl
    Chain MTP target verify (T draft tokens per request, topk 1). Writes each step's
    output, conv window and state to the intermediate caches that the rollback reads,
    and only reads the SSM state. Given ``replay_records`` instead of an intermediate
    state cache, it serves a ReplaySSM state, a checkpoint plus rank-1 records: it
    appends a record per step and sometimes rewrites the checkpoint.
"""

from __future__ import annotations

import itertools

import torch

from ...jit.utils.chip_info import get_gfx_runtime, get_lds_capacity_bytes
from ...utility.graph_alloc import (
    ROUTES_INSIDE_CAPTURE,
    capture_scoped_cache,
    persistent_alloc,
)
from .kernels.gdn.decode_fused import create_gdn_fused_kernel, replay_lds_bytes
from .kernels.tensor_shim import _run_compiled, span_bytes

__all__ = [
    "fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl",
    "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl",
    "gdn_fused_decode_supported",
]

_WARP_THREADS_K = 8
_HEAD_DIM = 128
_CONV_WIDTH = 4
_QKVZ_LAYOUT = "flat"
# Per-rank (k heads, v heads) of Qwen3.8 GDN (16/48 heads) at TP1/2/4: the only
# head counts these kernels are tuned and tested for.
_QWEN38_HEADS = ((16, 48), (8, 24), (4, 12))
# Verify keeps every step's conv output in LDS (2 KiB per draft token); 8 tokens,
# 16 KiB, is the most it is tested for.
_MAX_DRAFT_TOKENS = 8


@capture_scoped_cache
def _arrival_counter_keyed(
    device: torch.device, stream_id: int, in_capture: bool, size: int
) -> torch.Tensor:
    with persistent_alloc(device):
        return torch.zeros(size, dtype=torch.int32, device=device)


def _arrival_counter(device: torch.device, stream_id: int, n: int) -> torch.Tensor:
    """Zero-initialised per-(request, k-head) counters; the kernel resets what it uses.

    Eager launches get one buffer per (device, stream, power-of-two size). Each graph
    capture gets its own buffer, zeroed by a node of that graph, also after an eager
    warmup on the capture stream: two graphs captured on one stream may replay at the
    same time on other streams. Call it with ``device`` current. Before torch 2.10 a
    capture cannot allocate outside its graph pool, so it uses the stream's eager
    buffer, and graphs captured on one stream must not replay at the same time.
    """
    size = 1 << 16
    while size < n:
        size *= 2
    # in_capture is part of the key: a capture never matches the eager buffer, and
    # capture_scoped_cache then keys it on that capture
    in_capture = ROUTES_INSIDE_CAPTURE and torch.cuda.is_current_stream_capturing()
    return _arrival_counter_keyed(device, stream_id, in_capture, size)


def _check(ok: bool, msg: str):
    # Raised, not asserted: python -O strips an assert, and these checks keep the
    # kernels from reading or writing out of bounds.
    if not ok:
        raise ValueError(f"FlyDSL GDN decode/verify: {msg}")


def _dt(t: torch.Tensor) -> str:
    # _unsupported_reason has limited dt_bias to bf16 or fp32
    return "bf16" if t.dtype == torch.bfloat16 else "f32"


def _check_index(t: torch.Tensor, name: str):
    _check(
        t.dtype == torch.int32 and t.dim() == 1 and t.stride(0) == 1,
        f"{name} must be a dense 1-D int32 tensor, got {t.dtype} {tuple(t.shape)}",
    )


def _layout_key(*tensors) -> tuple:
    """Unit-stride axes of the tensor arguments whose layout the probe leaves free
    (in_proj views, conv state, SSM state pool and conv window). FlyDSL compiles a tensor argument
    for its layout, so each layout gets its own compiled handle."""
    return tuple(tuple(st == 1 for st in t.stride()) for t in tensors)


# the arrival counters are kernel argument 4, after qkvz, ba, conv weights and states
_COUNTER_ARG = 4

# the factory's default, spelled out where a later positional argument follows it
_SOFTPLUS_THRESHOLD = 20.0


def _launch(factory, config, device, layout_key, num_counters, *args):
    # the factory is per_device_cache'd: one launcher per GPU, since a compiled
    # handle built on one device does not launch on another. config is one flat
    # positional tuple: keywords would cost a dict per call in the cache lookup.
    stream = torch.cuda.current_stream(device)
    with torch.cuda.device(device):
        exe = factory(*config)
        counters = _arrival_counter(device, stream.cuda_stream, num_counters)
        _run_compiled(
            exe,
            *args[:_COUNTER_ARG],
            counters,
            *args[_COUNTER_ARG:],
            stream,
            specialization_key=layout_key,
        )


def _extent(dims, inner: int = 1) -> int | None:
    """Elements spanned by ``dims`` ((size, stride) pairs) over a dense block of
    ``inner`` elements, or None when two indices reach the same element: taken by
    increasing stride, each stride must clear what the smaller ones span."""
    extent = inner
    for size, stride in sorted(((n, s) for n, s in dims if n > 1), key=lambda d: d[1]):
        if stride < extent:
            return None
        extent += (size - 1) * stride
    return extent


def _conv_window_row_extent(window: torch.Tensor, T: int) -> int | None:
    """Elements one row of the [rows, step, C, 3] conv window spans over T steps,
    or None when two writes of the row collide. Step t holds the taps t..t+2 of
    each channel: either each step has its own storage, or the steps slide over
    one T + 2 tap history per channel (step stride == tap stride), as SGLang's
    MambaPool allocates it."""
    _, s_step, s_ch, s_tap = window.stride()
    C, W = window.shape[2], window.shape[3]
    own = _extent(((T, s_step), (C, s_ch), (W, s_tap)))
    if own is not None:
        return own
    if s_step == s_tap:
        return _extent(((C, s_ch), (T + W - 1, s_tap)))
    return None


def _conv_slots_disjoint(conv_states: torch.Tensor) -> bool:
    """Every (slot, channel, tap) of a [slots, C, 3] conv pool is its own element:
    the kernels write each channel's history back, and each request its slot."""
    slots, C, W = conv_states.shape
    s0, s1, s2 = conv_states.stride()
    in_slot = (s2 == 1 and s1 >= W) or (s1 == 1 and s2 >= C)
    return in_slot and (slots <= 1 or s0 >= (C - 1) * s1 + (W - 1) * s2 + 1)


def _rows_fit_i32(t: torch.Tensor) -> bool:
    """The kernels address in_proj rows with 32-bit buffer offsets: the whole span,
    the last row included, must stay below 2 GiB."""
    return span_bytes(t) < 2**31


def _check_outputs_fit(name: str, **tensors):
    # o and z are addressed with 32-bit buffer offsets too; their span is not bounded
    # by the in_proj rows (those may be broadcast, with a row stride of 0).
    for arg, t in tensors.items():
        if span_bytes(t) >= 2**31:
            raise ValueError(f"{name}: {arg} spans 2 GiB or more")


def _check_devices(name: str, device: torch.device, **tensors):
    # Raised, not asserted: a tensor on another device would be read through a
    # pointer that is not valid on this one.
    for arg, t in tensors.items():
        if t.device != device:
            raise ValueError(f"{name}: {arg} is on {t.device}, expected {device}")


def _replay_unsupported_reason(
    records, ssm_states: torch.Tensor, num_draft_tokens: int
) -> str | None:
    """Why verify cannot replay ``records``, or None when it can. ``ssm_states`` has
    passed :func:`_unsupported_reason`, and ``num_draft_tokens`` its range check."""
    T = num_draft_tokens
    if len(records) != 4:
        return "replay_records must be (k, u, g, lengths)"
    k, u, g, lengths = records
    bf16, D = torch.bfloat16, _HEAD_DIM
    cap = g.shape[-1] if g.dim() else 0
    slots_hv_cap = (*ssm_states.shape[:2], cap)
    for name, t, dtype, shape in (
        ("k", k, bf16, (*slots_hv_cap, D)),
        ("u", u, bf16, (*slots_hv_cap, D)),
        ("g", g, torch.float32, slots_hv_cap),
        ("lengths", lengths, torch.int32, ssm_states.shape[:1]),
    ):
        if t.device != ssm_states.device:
            return f"replay_records {name} is on {t.device}, not {ssm_states.device}"
        if t.dtype != dtype or t.shape != shape or not t.is_contiguous():
            return (
                f"replay_records {name} must be contiguous {dtype} {tuple(shape)}, "
                f"got {t.dtype} {tuple(t.shape)} with strides {t.stride()}"
            )
    # each is written on its own: a shared byte would hold two different values
    spans = sorted(
        (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size(), name)
        for name, t in (("k", k), ("u", u), ("g", g), ("lengths", lengths))
        if t.numel()
    )
    for (_, end, a), (start, _, b) in itertools.pairwise(spans):
        if start < end:
            return f"replay_records {a} and {b} overlap"
    # k is written as 4 x bf16
    if k.data_ptr() % 8:
        return "replay_records k must be 8-byte aligned"
    if cap < 2 * T:
        return f"replaying needs a capacity >= {2 * T} for {T} draft tokens, got {cap}"
    # one workgroup per CU is slower than the unfused verify
    if 2 * replay_lds_bytes(T, cap) > get_lds_capacity_bytes(get_gfx_runtime()):
        return (
            f"a capacity of {cap} at {T} draft tokens leaves no LDS for a second "
            "workgroup"
        )
    return None


def _require_supported(name: str, *probe_args, qkvz_layout: str):
    # The ops run the probe's checks, so nothing reaches the kernels off gfx942 or
    # off the Qwen3.8 shapes even when a caller skips gdn_fused_decode_supported().
    reason = _unsupported_reason(*probe_args, qkvz_layout=qkvz_layout)
    if reason is not None:
        raise ValueError(f"{name}: {reason}; gate on gdn_fused_decode_supported()")


def gdn_fused_decode_supported(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    num_k_heads: int,
    *,
    qkvz_layout: str,
    replay_records: tuple[torch.Tensor, ...] | None = None,
    num_draft_tokens: int | None = None,
) -> bool:
    """True when the fused decode / verify kernels can serve these tensors.

    Requires gfx942, the Qwen3.8 per-rank head counts (``num_k_heads``, ``HV``) in
    ``(16, 48), (8, 24), (4, 12)`` (TP1/2/4), the flat ``[q|k|v|z]`` in_proj
    layout (``qkvz_layout="flat"``, required: the gfx950 ``fused_gdn_decode_qkvz``
    defaults to "interleaved", so neither side may be left to a default; the
    interleaved Qwen3-Next layout returns False),
    bf16 activations and conv cache, width-4 conv weights, fp32 ``A_log``, an fp32 SSM
    pool ``[slots, HV, 128, 128]`` with contiguous heads and 128-wide heads, a conv
    state pool with at least ``conv_dim`` channels, as many ``ba`` rows as ``qkvz``
    rows, non-empty pools when there are rows, base addresses aligned to their load width, all on
    one GPU. Verify takes at most 8 draft tokens. Callers keep their unfused path when this returns False.

    A verify caller may pass its ``num_draft_tokens`` to have it checked: the rows must
    then be whole windows of that many tokens (zero rows pass, for a caller that asks
    before it has any). A ReplaySSM caller must, together with the ``replay_records`` it
    will give verify.
    """
    if replay_records is not None and num_draft_tokens is None:
        raise ValueError("replay_records need num_draft_tokens")
    if num_draft_tokens is not None and not 1 <= num_draft_tokens <= _MAX_DRAFT_TOKENS:
        return False
    reason = _unsupported_reason(
        projected_qkvz,
        projected_ba,
        conv_states,
        conv_weights,
        A_log,
        dt_bias,
        ssm_states,
        num_k_heads,
        qkvz_layout=qkvz_layout,
    )
    if reason is not None:
        return False
    if num_draft_tokens is not None and projected_qkvz.shape[0] % num_draft_tokens:
        return False
    if replay_records is not None:
        reason = _replay_unsupported_reason(
            replay_records, ssm_states, num_draft_tokens
        )
    return reason is None


def _unsupported_reason(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    num_k_heads: int,
    *,
    qkvz_layout: str,
) -> str | None:
    """Why :func:`gdn_fused_decode_supported` says no, or None when it says yes.

    The checks run in order, so a later one may rely on an earlier one (a rank
    before a stride, a device before the arch query).
    """
    D, H = _HEAD_DIM, num_k_heads
    if qkvz_layout != _QKVZ_LAYOUT:
        return (
            "the kernels read the flat [q|k|v|z] layout (Qwen3.5/3.8), "
            f"got qkvz_layout={qkvz_layout!r}"
        )
    if not projected_qkvz.is_cuda:
        return "projected_qkvz is not on a GPU"
    arch = get_gfx_runtime()
    if arch != "gfx942":
        return f"the kernels run on gfx942 only, got {arch}"
    if ssm_states.dim() != 4 or ssm_states.shape[-2:] != (D, D):
        return f"the SSM state pool must be [slots, HV, {D}, {D}]"
    HV = ssm_states.shape[1]
    if (H, HV) not in _QWEN38_HEADS:
        return (
            f"the kernels serve the Qwen3.8 head counts {_QWEN38_HEADS}, "
            f"got (num_k_heads, num_v_heads) = ({H}, {HV})"
        )
    C = 2 * H * D + HV * D
    tensors = (projected_ba, conv_states, conv_weights, A_log, dt_bias, ssm_states)
    checks = (
        (
            lambda: all(t.device == projected_qkvz.device for t in tensors),
            "all tensors on one GPU",
        ),
        (
            lambda: projected_qkvz.dim() == projected_ba.dim() == 2,
            "projected_qkvz.dim() == projected_ba.dim() == 2",
        ),
        (
            lambda: projected_qkvz.dtype == projected_ba.dtype == torch.bfloat16,
            "bf16 projected_qkvz and projected_ba",
        ),
        (
            lambda: projected_qkvz.stride(-1) == projected_ba.stride(-1) == 1,
            "unit-stride projected_qkvz and projected_ba rows",
        ),
        (
            lambda: projected_ba.shape[0] == projected_qkvz.shape[0],
            "as many projected_ba rows as projected_qkvz rows",
        ),
        (
            lambda: _rows_fit_i32(projected_qkvz) and _rows_fit_i32(projected_ba),
            "projected_qkvz and projected_ba span less than 2 GiB",
        ),
        (
            lambda: projected_qkvz.shape[-1] >= C + HV * D,
            f"projected_qkvz.shape[-1] >= {C + HV * D}",
        ),
        (
            lambda: projected_ba.shape[-1] >= 2 * HV,
            f"projected_ba.shape[-1] >= {2 * HV}",
        ),
        (
            lambda: conv_states.dtype == conv_weights.dtype == torch.bfloat16,
            "bf16 conv_states and conv_weights",
        ),
        (
            lambda: conv_states.dim() == 3 and conv_states.shape[-1] == _CONV_WIDTH - 1,
            f"conv_states must be [slots, >= {C}, {_CONV_WIDTH - 1}]",
        ),
        # the kernels read a slot of each pool for every request; with no rows
        # nothing is read, so an empty shard may come with empty pools
        (
            lambda: projected_qkvz.shape[0] == 0
            or (conv_states.shape[0] > 0 and ssm_states.shape[0] > 0),
            "non-empty conv and SSM state pools when there are rows",
        ),
        (lambda: conv_states.shape[1] >= C, f"conv_states.shape[1] >= {C}"),
        # FlyDSL compiles a tensor argument for its unit-stride axis
        (lambda: 1 in conv_states.stride()[1:], "a unit-stride conv_states axis"),
        (
            lambda: _conv_slots_disjoint(conv_states),
            "conv_states whose slots, channels and taps do not overlap",
        ),
        # a slot is addressed from its 64-bit base with 32-bit offsets
        (
            lambda: span_bytes(conv_states[:1], (1, 2)) < 2**31,
            "a conv_states slot spans less than 2 GiB",
        ),
        (
            lambda: conv_weights.is_contiguous()
            and tuple(conv_weights.shape) == (C, _CONV_WIDTH),
            f"contiguous conv_weights [{C}, {_CONV_WIDTH}]",
        ),
        (
            lambda: A_log.dtype == torch.float32 and A_log.is_contiguous(),
            "contiguous fp32 A_log",
        ),
        (
            lambda: dt_bias.dtype in (torch.bfloat16, torch.float32)
            and dt_bias.is_contiguous(),
            "contiguous bf16 or fp32 dt_bias",
        ),
        (
            lambda: A_log.numel() == dt_bias.numel() == HV,
            f"{HV} A_log and dt_bias entries",
        ),
        (
            lambda: ssm_states.dtype == torch.float32
            and ssm_states.stride()[1:] == (D * D, D, 1),
            "an fp32 SSM state pool with contiguous heads",
        ),
        # decode updates each slot in place
        (
            lambda: ssm_states.shape[0] <= 1 or ssm_states.stride(0) >= HV * D * D,
            "SSM state slots that do not overlap",
        ),
        # base alignment of each load width: ba, dt_bias and A_log are read as
        # aligned dwords (a bf16 is picked by its index parity), the conv weights
        # as 4 x bf16, the state as dwordx4. An even ba row pitch keeps the dword
        # of a row's last element inside the tensor.
        (
            lambda: projected_ba.data_ptr() % 4 == 0
            and projected_ba.stride(0) % 2 == 0,
            "a dword-aligned projected_ba with an even row pitch",
        ),
        (
            lambda: dt_bias.data_ptr() % 4 == 0 and A_log.data_ptr() % 4 == 0,
            "dword-aligned dt_bias and A_log",
        ),
        (lambda: conv_weights.data_ptr() % 8 == 0, "8-byte aligned conv_weights"),
        (lambda: ssm_states.data_ptr() % 16 == 0, "16-byte aligned SSM state pool"),
    )
    for ok, need in checks:
        if not ok():
            return f"needs {need}"
    return None


def fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_k_heads: int,
    z_out: torch.Tensor | None = None,
    *,
    qkvz_layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``ssm_state_indices`` indexes both the SSM and the conv state pools (-1 = pad).

    q and k are always L2-normalised in the kernel and q is scaled by 128 ** -0.5,
    so neither is a parameter."""
    _require_supported(
        "fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl",
        projected_qkvz,
        projected_ba,
        conv_states,
        conv_weights,
        A_log,
        dt_bias,
        initial_state,
        num_k_heads,
        qkvz_layout=qkvz_layout,
    )
    H, HV, V, K = num_k_heads, initial_state.shape[1], _HEAD_DIM, _HEAD_DIM
    _check(out.dtype == torch.bfloat16, "out.dtype == torch.bfloat16")
    B = projected_qkvz.shape[0]
    _check_index(ssm_state_indices, "ssm_state_indices")
    _check(ssm_state_indices.numel() >= B, "ssm_state_indices.numel() >= B")
    write_z = z_out is not None
    _check(
        out.is_contiguous() and out.numel() == B * HV * V,
        "out.is_contiguous() and out.numel() == B * HV * V",
    )
    if write_z:
        _check(
            z_out.is_contiguous() and z_out.numel() == B * HV * V,
            "z_out.is_contiguous() and z_out.numel() == B * HV * V",
        )
        _check(z_out.dtype == torch.bfloat16, "z_out.dtype == torch.bfloat16")
    device = projected_qkvz.device
    _check_devices(
        "fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl",
        device,
        out=out,
        ssm_state_indices=ssm_state_indices,
        **({"z_out": z_out} if write_z else {}),
    )
    _check_outputs_fit(
        "fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl",
        out=out,
        **({"z_out": z_out} if write_z else {}),
    )
    if B == 0:
        return out, initial_state
    _launch(
        create_gdn_fused_kernel,
        # num_k_heads, num_v_heads, num_steps, verify, head_dim, dt_bias_dtype,
        # warp_threads_k, write_z
        (H, HV, 1, False, K, _dt(dt_bias), _WARP_THREADS_K, write_z),
        device,
        _layout_key(projected_qkvz, projected_ba, conv_states, initial_state),
        B * H,
        projected_qkvz,
        projected_ba,
        conv_weights,
        conv_states,
        A_log.view(-1),
        dt_bias.view(-1),
        initial_state,
        ssm_state_indices,
        out.view(-1),
        (z_out if write_z else out).view(-1),
        # verify-only caches: not read in decode
        conv_states,
        initial_state,
        ssm_state_indices,
        projected_qkvz.stride(0),
        projected_ba.stride(0),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        initial_state.stride(0),
        HV * V,
        0,
        0,
        0,
        0,
        0,
        0,
        # verify-only record addresses: not read in decode
        0,
        0,
        0,
        0,
        B,
    )
    return out, initial_state


def _check_intermediate_states(
    name: str, states: torch.Tensor, B: int, T: int, HV: int
):
    """The per-step state cache of a verify that does not replay."""
    V = K = _HEAD_DIM
    _check(states.dtype == torch.float32, "intermediate_states.dtype == torch.float32")
    _check(
        states.dim() == 5 and states.shape[1] >= T,
        "intermediate_states.dim() == 5 and intermediate_states.shape[1] >= T",
    )
    _check(
        states.shape[2:] == (HV, V, K), "intermediate_states.shape[2:] == (HV, V, K)"
    )
    _check(
        states.stride()[2:] == (V * K, K, 1),
        "intermediate_states.stride()[2:] == (V * K, K, 1)",
    )
    # read and written as dwordx4 from each row's base
    _check(states.data_ptr() % 16 == 0, "intermediate_states.data_ptr() % 16 == 0")
    _check(
        states.stride(0) % 4 == 0 and states.stride(1) % 4 == 0,
        "intermediate_states.stride(0) % 4 == 0 and intermediate_states.stride(1) % 4 == 0",
    )
    if B > 0 and states.shape[0] == 0:
        raise ValueError(f"{name}: empty intermediate caches for {B} requests")
    # one request's T steps are addressed from its row with 32-bit offsets
    if span_bytes(states[:, :T], range(1, 5)) >= 2**31:
        raise ValueError(
            f"{name}: the T steps of an intermediate_states row span 2 GiB"
        )
    # each (row, step) gets its own state snapshot
    dims = ((states.shape[0], states.stride(0)), (T, states.stride(1)))
    if _extent(dims, HV * V * K) is None:
        raise ValueError(f"{name}: intermediate_states rows or steps overlap")


def fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    intermediate_states: torch.Tensor | None,
    intermediate_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    num_k_heads: int,
    num_draft_tokens: int,
    z_out: torch.Tensor,
    *,
    qkvz_layout: str,
    replay_records: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Chain target verify, rows ordered [request, draft token]. ``ssm_state_indices``
    indexes the SSM and conv state pools (-1 = pad); ``intermediate_state_indices``
    indexes the rows of ``intermediate_states`` [row, step, HV, V, K] and
    ``intermediate_conv_window`` [row, step, conv_dim, 3]. The SSM state is read only,
    unless ``replay_records`` flush.

    Pass exactly one of ``intermediate_states`` and ``replay_records``. The latter
    serves a ReplaySSM state, where ``initial_state`` holds a checkpoint S_0 per slot
    and ``replay_records`` = (k, u, g, lengths) what came after it: k [slot, HV,
    capacity, K] and u [slot, HV, capacity, V] in bf16, g [slot, HV, capacity] in fp32
    and int32 lengths [slot], the committed records (negative counts as 0). With
    n = lengths[slot], the state verify starts from is
    ``exp(C) S_0 + sum_{j < n} exp(C - C_j) u_j k_j^T``, C_j = g_0 + .. + g_j and
    C = C_{n-1}. Each token appends the record of its update instead of a full state:
    k after the L2 norm, u = beta * (v - exp(g) S k), g = log(decay), with S the state
    before the token.

    - When n + 2 * num_draft_tokens > capacity, the step flushes: ``initial_state`` is
      overwritten by the state above and the records go to rows 0 .. T-1. Otherwise
      they go to rows n .. n+T-1 and ``initial_state`` is only read.
    - ``lengths`` is never written. Once it knows how many tokens a request keeps, the
      caller sets it to that count plus 0 after a flush or n otherwise, so it must
      evaluate the same flush condition.
    - The kernel folds rows below capacity - num_draft_tokens, the most a step can leave
      behind, so ``lengths`` must not exceed that: keep num_draft_tokens the same for as
      long as the records live.
    - A longer capacity flushes less often but replays more. It is tuned at 16, and
      rejected once two workgroups no longer fit in the LDS of a CU (over 27 with 4 draft
      tokens), where one launch is slower than separate conv, gating and recurrence.
    """
    if (intermediate_states is None) == (replay_records is None):
        raise ValueError(
            "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl: pass exactly one of "
            "intermediate_states and replay_records"
        )
    T = num_draft_tokens
    if not 1 <= T <= _MAX_DRAFT_TOKENS:
        raise ValueError(
            "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl: num_draft_tokens "
            f"must be in [1, {_MAX_DRAFT_TOKENS}], got {T}"
        )
    _require_supported(
        "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl",
        projected_qkvz,
        projected_ba,
        conv_states,
        conv_weights,
        A_log,
        dt_bias,
        initial_state,
        num_k_heads,
        qkvz_layout=qkvz_layout,
    )
    H, HV, V, K = num_k_heads, initial_state.shape[1], _HEAD_DIM, _HEAD_DIM
    _check(out.dtype == torch.bfloat16, "out.dtype == torch.bfloat16")
    _check(projected_qkvz.shape[0] % T == 0, "projected_qkvz.shape[0] % T == 0")
    B = projected_qkvz.shape[0] // T
    _check(
        intermediate_conv_window.dim() == 4 and intermediate_conv_window.shape[-1] == 3,
        "intermediate_conv_window.dim() == 4 and intermediate_conv_window.shape[-1] == 3",
    )
    _check(
        intermediate_conv_window.dtype == torch.bfloat16,
        "intermediate_conv_window.dtype == torch.bfloat16",
    )
    _check(
        intermediate_conv_window.shape[1] >= T, "intermediate_conv_window.shape[1] >= T"
    )
    _check(
        intermediate_conv_window.shape[2] >= 2 * H * K + HV * V,
        "intermediate_conv_window.shape[2] >= 2 * H * K + HV * V",
    )
    _check(
        1 in intermediate_conv_window.stride()[1:],
        "1 in intermediate_conv_window.stride()[1:]",
    )
    name = "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl"
    if replay_records is not None:
        reason = _replay_unsupported_reason(replay_records, initial_state, T)
        if reason is not None:
            raise ValueError(f"{name}: {reason}")
    else:
        _check_intermediate_states(name, intermediate_states, B, T, HV)
    if B > 0 and intermediate_conv_window.shape[0] == 0:
        raise ValueError(f"{name}: empty intermediate caches for {B} requests")
    # one request's T steps are addressed from its row with 32-bit offsets
    if span_bytes(intermediate_conv_window[:, :T], range(1, 4)) >= 2**31:
        raise ValueError(f"{name}: the T steps of a conv window row span 2 GiB")
    # each row gets its own windows
    row = _conv_window_row_extent(intermediate_conv_window, T)
    if row is None or (
        intermediate_conv_window.shape[0] > 1
        and intermediate_conv_window.stride(0) < row
    ):
        raise ValueError(
            f"{name}: intermediate_conv_window rows, channels or steps overlap"
        )
    _check_index(ssm_state_indices, "ssm_state_indices")
    _check_index(intermediate_state_indices, "intermediate_state_indices")
    _check(
        ssm_state_indices.numel() >= B and intermediate_state_indices.numel() >= B,
        "ssm_state_indices.numel() >= B and intermediate_state_indices.numel() >= B",
    )
    _check(
        out.is_contiguous() and out.numel() == B * T * HV * V,
        "out.is_contiguous() and out.numel() == B * T * HV * V",
    )
    _check(
        z_out.is_contiguous() and z_out.numel() == B * T * HV * V,
        "z_out.is_contiguous() and z_out.numel() == B * T * HV * V",
    )
    _check(z_out.dtype == torch.bfloat16, "z_out.dtype == torch.bfloat16")
    device = projected_qkvz.device
    _check_devices(
        "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl",
        device,
        out=out,
        z_out=z_out,
        ssm_state_indices=ssm_state_indices,
        intermediate_state_indices=intermediate_state_indices,
        intermediate_conv_window=intermediate_conv_window,
        **(
            {"intermediate_states": intermediate_states}
            if replay_records is None
            else {}
        ),
    )
    _check_outputs_fit(
        "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl", out=out, z_out=z_out
    )
    if B == 0:
        return out
    w = intermediate_conv_window
    config = (H, HV, T, True, K, _dt(dt_bias), _WARP_THREADS_K, True)
    if replay_records is not None:
        config += (_SOFTPLUS_THRESHOLD, replay_records[2].shape[2])
        records = tuple(t.data_ptr() for t in replay_records)
        # not written: the records stand in for the per-step states
        inter, inter_strides = initial_state, (0, 0)
    else:
        records = (0, 0, 0, 0)
        inter, inter_strides = intermediate_states, intermediate_states.stride()[:2]
    _launch(
        create_gdn_fused_kernel,
        # num_k_heads, num_v_heads, num_steps, verify, head_dim, dt_bias_dtype,
        # warp_threads_k, write_z, and softplus_threshold, record_cap when it replays
        config,
        device,
        _layout_key(
            projected_qkvz,
            projected_ba,
            conv_states,
            initial_state,
            intermediate_conv_window,
        ),
        B * H,
        projected_qkvz,
        projected_ba,
        conv_weights,
        conv_states,
        A_log.view(-1),
        dt_bias.view(-1),
        initial_state,
        ssm_state_indices,
        out.view(-1),
        z_out.view(-1),
        w,
        inter,
        intermediate_state_indices,
        projected_qkvz.stride(0),
        projected_ba.stride(0),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        initial_state.stride(0),
        HV * V,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        w.stride(3),
        *inter_strides,
        *records,
        B,
    )
    return out
