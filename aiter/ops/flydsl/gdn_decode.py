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
    output, conv window and state to the intermediate caches that the rollback reads.
    The SSM state is only read.
"""

from __future__ import annotations

import functools

import torch

from ...utility.graph_alloc import capture_scoped_cache, persistent_alloc
from .kernels.gdn_decode_fused import create_gdn_decode_fused_kernel
from .kernels.gdn_verify_fused import create_gdn_verify_fused_kernel
from .kernels.tensor_shim import _run_compiled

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
    device: torch.device, stream_id: int, size: int
) -> torch.Tensor:
    with persistent_alloc(device):
        return torch.zeros(size, dtype=torch.int32, device=device)


def _arrival_counter(device: torch.device, n: int) -> torch.Tensor:
    """Zero-initialised per-(request, k-head) counters; the kernel resets what it uses.

    One buffer per (device, stream, graph capture, power-of-two size), as the other
    aiter semaphores (``capture_scoped_cache``): launches on two streams do not share
    counters, and a buffer first built inside a capture is that graph's own.
    """
    size = 1 << 16
    while size < n:
        size *= 2
    stream = torch.cuda.current_stream(device)
    return _arrival_counter_keyed(device, stream.cuda_stream, size)


def _check(ok: bool, msg: str):
    # Raised, not asserted: python -O strips an assert, and these checks keep the
    # kernels from reading or writing out of bounds.
    if not ok:
        raise ValueError(f"FlyDSL GDN decode/verify: {msg}")


def _dt(t: torch.Tensor) -> str:
    _check(t.dtype in (torch.bfloat16, torch.float32), f"dt_bias dtype {t.dtype}")
    return "bf16" if t.dtype == torch.bfloat16 else "f32"


def _check_index(t: torch.Tensor, name: str):
    _check(
        t.dtype == torch.int32 and t.dim() == 1 and t.stride(0) == 1,
        f"{name} must be a dense 1-D int32 tensor, got {t.dtype} {tuple(t.shape)}",
    )


@functools.cache
def _launcher(factory, device_index: int, config: tuple, kwargs: tuple):
    """One launcher per GPU: a compiled handle built on one device does not launch
    on another, and ``_run_compiled`` caches the first handle it builds."""
    return factory.__wrapped__(*config, **dict(kwargs))


def _layout_key(*tensors) -> tuple:
    """Unit-stride axes of the tensors whose layout the probe leaves free (the conv
    state and conv window views). FlyDSL compiles a tensor argument for its layout,
    so each layout gets its own compiled handle; the other layouts are fixed."""
    return tuple(tuple(st == 1 for st in t.stride()) for t in tensors)


def _launch(factory, config, kwargs, device, layout_key, *args):
    with torch.cuda.device(device):
        exe = _launcher(factory, torch.cuda.current_device(), config, kwargs)
        _run_compiled(
            exe, *args, torch.cuda.current_stream(), specialization_key=layout_key
        )


def _check_layout(qkvz_layout: str):
    # Raised, not asserted: python -O strips an assert, and an interleaved qkvz has the
    # same shapes as the flat one, so nothing else would stop it.
    if qkvz_layout != _QKVZ_LAYOUT:
        raise ValueError(
            "the FlyDSL kernels read the flat [q|k|v|z] layout (Qwen3.5/3.8), "
            f"got qkvz_layout={qkvz_layout!r}"
        )


def _check_heads(H: int, HV: int):
    # Raised, not asserted: python -O strips an assert.
    if (H, HV) not in _QWEN38_HEADS:
        raise ValueError(
            f"the FlyDSL GDN kernels serve the Qwen3.8 head counts {_QWEN38_HEADS}, "
            f"got (num_k_heads, num_v_heads) = ({H}, {HV})"
        )


def _span_bytes(t: torch.Tensor, dims) -> int:
    """Bytes from element 0 to the last element reached along ``dims``."""
    if t.numel() == 0:
        return 0
    return (sum((t.shape[d] - 1) * t.stride(d) for d in dims) + 1) * t.element_size()


def _rows_fit_i32(t: torch.Tensor) -> bool:
    """The kernels address in_proj rows with 32-bit buffer offsets: the whole span,
    the last row included, must stay below 2 GiB."""
    return _span_bytes(t, range(t.dim())) < 2**31


def _check_outputs_fit(name: str, **tensors):
    # o and z are addressed with 32-bit buffer offsets too; their span is not bounded
    # by the in_proj rows (those may be broadcast, with a row stride of 0).
    for arg, t in tensors.items():
        if _span_bytes(t, range(t.dim())) >= 2**31:
            raise ValueError(f"{name}: {arg} spans 2 GiB or more")


def _check_devices(name: str, device: torch.device, **tensors):
    # Raised, not asserted: a tensor on another device would be read through a
    # pointer that is not valid on this one.
    for arg, t in tensors.items():
        if t.device != device:
            raise ValueError(f"{name}: {arg} is on {t.device}, expected {device}")


def _require_supported(name: str, *probe_args, qkvz_layout: str):
    # The ops re-run the probe, so nothing reaches the kernels off gfx942 or off the
    # Qwen3.8 shapes even when a caller skips gdn_fused_decode_supported().
    if not gdn_fused_decode_supported(*probe_args, qkvz_layout=qkvz_layout):
        raise ValueError(
            f"{name}: unsupported arch or tensors (gfx942 and the Qwen3.8 shapes "
            "only); gate on gdn_fused_decode_supported()"
        )


def _check_params(A_log: torch.Tensor, dt_bias: torch.Tensor, H: int, HV: int):
    _check(
        A_log.dtype == torch.float32 and A_log.is_contiguous(),
        "A_log.dtype == torch.float32 and A_log.is_contiguous()",
    )
    _check(
        dt_bias.is_contiguous() and A_log.numel() == dt_bias.numel() == HV,
        "dt_bias.is_contiguous() and A_log.numel() == dt_bias.numel() == HV",
    )
    _check(H > 0 and HV % H == 0, "H > 0 and HV % H == 0")


def _check_state(initial_state: torch.Tensor, scale: float):
    _check(initial_state.dim() == 4, "SSM state pool must be [slots, HV, V, K]")
    HV, V, K = initial_state.shape[-3:]
    _check(
        K == V == 128 and abs(scale - K**-0.5) < 1e-12,
        "K == V == 128 and abs(scale - K**-0.5) < 1e-12",
    )
    _check(
        initial_state.dtype == torch.float32 and initial_state.stride(-1) == 1,
        "initial_state.dtype == torch.float32 and initial_state.stride(-1) == 1",
    )
    _check(
        initial_state.stride(-2) == K and initial_state.stride(-3) == V * K,
        "initial_state.stride(-2) == K and initial_state.stride(-3) == V * K",
    )
    return HV, V, K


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
    rows, non-empty pools, base addresses aligned to their load width, all on
    one GPU. Verify takes at most 8 draft tokens. Callers keep their unfused path when this returns False.
    """
    if qkvz_layout != _QKVZ_LAYOUT:
        return False
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        if get_gfx_runtime() != "gfx942":
            return False
    except Exception:  # noqa: BLE001 - no device or unknown arch
        return False
    D, H = _HEAD_DIM, num_k_heads
    if ssm_states.dim() != 4 or ssm_states.shape[-2:] != (D, D) or H <= 0:
        return False
    HV = ssm_states.shape[1]
    C = 2 * H * D + HV * D
    tensors = (projected_ba, conv_states, conv_weights, A_log, dt_bias, ssm_states)
    return (
        (H, HV) in _QWEN38_HEADS
        and projected_qkvz.is_cuda
        and all(t.device == projected_qkvz.device for t in tensors)
        and projected_qkvz.dim() == projected_ba.dim() == 2
        and projected_qkvz.dtype == projected_ba.dtype == torch.bfloat16
        and projected_qkvz.stride(-1) == projected_ba.stride(-1) == 1
        and projected_ba.shape[0] == projected_qkvz.shape[0]
        and _rows_fit_i32(projected_qkvz)
        and _rows_fit_i32(projected_ba)
        and projected_qkvz.shape[-1] >= C + HV * D
        and projected_ba.shape[-1] >= 2 * HV
        and conv_states.dtype == conv_weights.dtype == torch.bfloat16
        and conv_states.dim() == 3
        # the kernels read a slot of each pool for every request
        and conv_states.shape[0] > 0
        and ssm_states.shape[0] > 0
        and conv_states.shape[1] >= C
        # FlyDSL compiles a tensor argument for its unit-stride axis
        and 1 in conv_states.stride()[1:]
        # a slot is addressed from its 64-bit base with 32-bit offsets
        and _span_bytes(conv_states[:1], (1, 2)) < 2**31
        and conv_states.shape[-1] == _CONV_WIDTH - 1
        and conv_weights.is_contiguous()
        and tuple(conv_weights.shape) == (C, _CONV_WIDTH)
        and A_log.dtype == torch.float32
        and A_log.is_contiguous()
        and dt_bias.dtype in (torch.bfloat16, torch.float32)
        and dt_bias.is_contiguous()
        and A_log.numel() == dt_bias.numel() == HV
        and ssm_states.dtype == torch.float32
        and ssm_states.stride()[1:] == (D * D, D, 1)
        # base alignment of each load width: ba, dt_bias and A_log are read as
        # aligned dwords (a bf16 is picked by its index parity), the conv weights
        # as 4 x bf16, the state as dwordx4
        and projected_ba.data_ptr() % 4 == 0
        and dt_bias.data_ptr() % 4 == 0
        and A_log.data_ptr() % 4 == 0
        and conv_weights.data_ptr() % 8 == 0
        and ssm_states.data_ptr() % 16 == 0
    )


def fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_k_heads: int,
    z_out: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    *,
    qkvz_layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``ssm_state_indices`` indexes both the SSM and the conv state pools (-1 = pad)."""
    _check(use_qk_l2norm_in_kernel, "the FlyDSL kernel always L2-normalises q and k")
    _check_layout(qkvz_layout)
    B = projected_qkvz.shape[0]
    HV, V, K = _check_state(initial_state, scale)
    H = num_k_heads
    _check(
        projected_qkvz.dim() == projected_ba.dim() == 2,
        "projected_qkvz.dim() == projected_ba.dim() == 2",
    )
    _check(
        projected_qkvz.stride(-1) == 1 and projected_ba.stride(-1) == 1,
        "projected_qkvz.stride(-1) == 1 and projected_ba.stride(-1) == 1",
    )
    _check(
        projected_qkvz.shape[1] >= 2 * H * K + 2 * HV * V,
        "projected_qkvz.shape[1] >= 2 * H * K + 2 * HV * V",
    )
    _check(projected_ba.shape[1] >= 2 * HV, "projected_ba.shape[1] >= 2 * HV")
    _check(
        projected_qkvz.dtype == projected_ba.dtype == out.dtype == torch.bfloat16,
        "projected_qkvz.dtype == projected_ba.dtype == out.dtype == torch.bfloat16",
    )
    _check_heads(H, HV)
    _require_supported(
        "fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl",
        projected_qkvz,
        projected_ba,
        conv_states,
        conv_weights,
        A_log,
        dt_bias,
        initial_state,
        H,
        qkvz_layout=qkvz_layout,
    )
    _check_params(A_log, dt_bias, H, HV)
    _check(
        conv_weights.is_contiguous() and conv_weights.shape[-1] == 4,
        "conv_weights.is_contiguous() and conv_weights.shape[-1] == 4",
    )
    _check(conv_weights.dtype == torch.bfloat16, "conv_weights.dtype == torch.bfloat16")
    _check(
        conv_states.dim() == 3 and conv_states.shape[-1] == 3,
        "conv_states.dim() == 3 and conv_states.shape[-1] == 3",
    )
    _check(conv_states.dtype == torch.bfloat16, "conv_states.dtype == torch.bfloat16")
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
        create_gdn_decode_fused_kernel,
        (H, HV, K, _dt(dt_bias), _WARP_THREADS_K),
        (("write_z", write_z),),
        device,
        _layout_key(conv_states),
        projected_qkvz,
        projected_ba,
        conv_weights,
        conv_states,
        _arrival_counter(device, B * H),
        A_log.view(-1),
        dt_bias.view(-1),
        initial_state,
        ssm_state_indices,
        out.view(-1),
        (z_out if write_z else out).view(-1),
        projected_qkvz.stride(0),
        projected_ba.stride(0),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        initial_state.stride(0),
        HV * V,
        B,
    )
    return out, initial_state


def fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    intermediate_states: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    num_k_heads: int,
    num_draft_tokens: int,
    z_out: torch.Tensor,
    *,
    qkvz_layout: str,
) -> torch.Tensor:
    """Chain target verify, rows ordered [request, draft token]. ``ssm_state_indices``
    indexes the SSM and conv state pools (-1 = pad); ``intermediate_state_indices``
    indexes the rows of ``intermediate_states`` [row, step, HV, V, K] and
    ``intermediate_conv_window`` [row, step, conv_dim, 3]. The SSM state is read only.
    """
    _check_layout(qkvz_layout)
    T = num_draft_tokens
    if not 1 <= T <= _MAX_DRAFT_TOKENS:
        raise ValueError(
            "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl: num_draft_tokens "
            f"must be in [1, {_MAX_DRAFT_TOKENS}], got {T}"
        )
    _check(
        projected_qkvz.dim() == projected_ba.dim() == 2,
        "projected_qkvz.dim() == projected_ba.dim() == 2",
    )
    _check(projected_qkvz.shape[0] % T == 0, "projected_qkvz.shape[0] % T == 0")
    B = projected_qkvz.shape[0] // T
    HV, V, K = _check_state(initial_state, scale)
    H = num_k_heads
    _check(
        projected_qkvz.stride(-1) == 1 and projected_ba.stride(-1) == 1,
        "projected_qkvz.stride(-1) == 1 and projected_ba.stride(-1) == 1",
    )
    _check(
        projected_qkvz.shape[1] >= 2 * H * K + 2 * HV * V,
        "projected_qkvz.shape[1] >= 2 * H * K + 2 * HV * V",
    )
    _check(projected_ba.shape[1] >= 2 * HV, "projected_ba.shape[1] >= 2 * HV")
    _check(
        projected_qkvz.dtype == projected_ba.dtype == out.dtype == torch.bfloat16,
        "projected_qkvz.dtype == projected_ba.dtype == out.dtype == torch.bfloat16",
    )
    _check_heads(H, HV)
    _require_supported(
        "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl",
        projected_qkvz,
        projected_ba,
        conv_states,
        conv_weights,
        A_log,
        dt_bias,
        initial_state,
        H,
        qkvz_layout=qkvz_layout,
    )
    _check_params(A_log, dt_bias, H, HV)
    _check(
        conv_weights.is_contiguous() and conv_weights.shape[-1] == 4,
        "conv_weights.is_contiguous() and conv_weights.shape[-1] == 4",
    )
    _check(
        conv_weights.dtype == conv_states.dtype == torch.bfloat16,
        "conv_weights.dtype == conv_states.dtype == torch.bfloat16",
    )
    _check(
        conv_states.dim() == 3 and conv_states.shape[-1] == 3,
        "conv_states.dim() == 3 and conv_states.shape[-1] == 3",
    )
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
    _check(
        intermediate_states.dtype == torch.float32,
        "intermediate_states.dtype == torch.float32",
    )
    _check(
        intermediate_states.dim() == 5 and intermediate_states.shape[1] >= T,
        "intermediate_states.dim() == 5 and intermediate_states.shape[1] >= T",
    )
    _check(
        intermediate_states.shape[2:] == (HV, V, K),
        "intermediate_states.shape[2:] == (HV, V, K)",
    )
    _check(
        intermediate_states.stride()[2:] == (V * K, K, 1),
        "intermediate_states.stride()[2:] == (V * K, K, 1)",
    )
    # read and written as dwordx4 from each row's base
    _check(
        intermediate_states.data_ptr() % 16 == 0,
        "intermediate_states.data_ptr() % 16 == 0",
    )
    _check(
        intermediate_states.stride(0) % 4 == 0
        and intermediate_states.stride(1) % 4 == 0,
        "intermediate_states.stride(0) % 4 == 0 and intermediate_states.stride(1) % 4 == 0",
    )
    # one request's T steps of state and of conv window are addressed from its row
    # with 32-bit offsets
    name = "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl"
    if (
        B > 0
        and min(intermediate_states.shape[0], intermediate_conv_window.shape[0]) == 0
    ):
        raise ValueError(f"{name}: empty intermediate caches for {B} requests")
    if _span_bytes(intermediate_states[:, :T], range(1, 5)) >= 2**31:
        raise ValueError(
            f"{name}: the T steps of an intermediate_states row span 2 GiB"
        )
    if _span_bytes(intermediate_conv_window[:, :T], range(1, 4)) >= 2**31:
        raise ValueError(f"{name}: the T steps of a conv window row span 2 GiB")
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
        intermediate_states=intermediate_states,
        intermediate_state_indices=intermediate_state_indices,
        intermediate_conv_window=intermediate_conv_window,
    )
    _check_outputs_fit(
        "fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl", out=out, z_out=z_out
    )
    if B == 0:
        return out
    w = intermediate_conv_window
    _launch(
        create_gdn_verify_fused_kernel,
        (H, HV, T, K, _dt(dt_bias), _WARP_THREADS_K),
        (),
        device,
        _layout_key(conv_states, intermediate_conv_window),
        projected_qkvz,
        projected_ba,
        conv_weights,
        conv_states,
        w,
        _arrival_counter(device, B * H),
        A_log.view(-1),
        dt_bias.view(-1),
        initial_state,
        intermediate_states,
        ssm_state_indices,
        intermediate_state_indices,
        out.view(-1),
        z_out.view(-1),
        projected_qkvz.stride(0),
        projected_ba.stride(0),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        w.stride(3),
        initial_state.stride(0),
        intermediate_states.stride(0),
        intermediate_states.stride(1),
        B,
    )
    return out
