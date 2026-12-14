# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Weight-binding and forward-input contracts shared by MegaMoEV2 and its small- and large-input runtimes."""

import torch

from aiter.utility import dtypes

WEIGHT_NAMES = ("w1", "w1_scale", "w2", "w2_scale")


def contiguous_weights(weights):
    """Construction weights as the kernels read them; the caller keeps these alive."""
    return tuple(t if t.is_contiguous() else t.contiguous() for t in weights)


# Packed FP4 values and E8M0 scales: the kernels read the bytes, so these views are interchangeable.
_RAW_BYTE_DTYPES = (torch.uint8, dtypes.fp4x2, dtypes.fp8_e8m0)


def _spec(tensor):
    dtype = torch.uint8 if tensor.dtype in _RAW_BYTE_DTYPES else tensor.dtype
    return tuple(tensor.shape), dtype, tensor.device


def weight_spec(weights):
    """(shape, dtype, device) of each weight tensor, with byte-view dtypes as uint8."""
    return tuple(_spec(t) for t in weights)


def check_bindable(weights, spec):
    """Raise unless ``weights`` can be bound to an instance built for ``spec``.

    Launches keep the bound pointers and read their bytes in the construction layout, so a
    weight must be contiguous (a copy made here would die while a captured graph still uses
    it) and match the construction shape, dtype and device.
    """
    for name, tensor, expected in zip(WEIGHT_NAMES, weights, spec):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_contiguous():
            raise ValueError(f"bind_weights: {name} must be a contiguous tensor")
        got = _spec(tensor)
        if got != expected:
            raise ValueError(
                f"bind_weights: {name} is {got[0]} {got[1]} on {got[2]}; "
                f"the instance was built for {expected[0]} {expected[1]} on {expected[2]}"
            )


def check_forward_inputs(x_bf16, wts, topk_ids, *, max_rows, model_dim, topk, device):
    """Return the row count of one rank's forward inputs; raise unless they are
    contiguous bf16 [rows, model_dim] and float32 / int32 [rows, topk] on ``device``
    with rows <= ``max_rows``."""
    rows = int(x_bf16.shape[0])
    if rows > max_rows:
        raise ValueError(f"run_tokens={rows} > max_tok_per_rank={max_rows}")
    for name, tensor, dtype, shape in (
        ("x_bf16", x_bf16, torch.bfloat16, (rows, model_dim)),
        ("wts", wts, torch.float32, (rows, topk)),
        ("topk_ids", topk_ids, torch.int32, (rows, topk)),
    ):
        if tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous {str(dtype).removeprefix('torch.')}"
            )
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if tensor.device != device:
            # A rank that faults on a foreign pointer would leave its peers waiting.
            raise ValueError(f"x_bf16, wts and topk_ids must be on {device}")
    return rows


# The shared expert MegaMoEV2.forward(shared_in=) computes in the fused kernels (shared_in_limit_violation), on a
# layout within the routed kernels' limits (mega_moe_config.fused_limit_violation): one expert of the routed
# experts' inter_dim, no bias, the clamped SiLU-mul (act "silu", swiglu_limit > 0), E4M3 weights in the (16, 16)
# preshuffle with 32x32-block E8M0 scales, and the group-32 MXFP8 pair of the call's rows.
_SHARED_WEIGHT_NAMES = ("gate_up", "gate_up_scale", "down", "down_scale")


def _bytes_violation(tensors, device):
    """The first of ``tensors`` ((name, tensor, bytes, what)) the kernels cannot read as ``what`` (one-byte
    elements, contiguous, 16-byte aligned, on ``device`` when given), as a message naming it; None if none.
    """
    for name, t, n, what in tensors:
        if not isinstance(t, torch.Tensor):
            return f"{name} is not a tensor"
        if device is not None and t.device != device:
            return f"{name} is on {t.device}, not {device}"
        if t.element_size() != 1 or t.numel() != n:
            return f"{name} holds {t.numel()} x {t.element_size()} B; the kernels read {what} ({n} B)"
        if not t.is_contiguous() or t.data_ptr() % 16:
            return f"{name} must be contiguous and 16-byte aligned"
    return None


def shared_in_limit_violation(
    *, model_dim, inter_dim, act, swiglu_limit, weights=None, device=None
) -> str | None:
    """The in-kernel shared expert's limit (MegaMoEV2.forward(shared_in=)) a layout breaks, and with ``weights``
    (gate_up, gate_up_scale, down, down_scale) one its weights break, as a message naming it; None when the fused
    kernels compute it. Metadata only."""
    if act != "silu" or swiglu_limit <= 0:
        return (
            f"act={act!r} swiglu_limit={swiglu_limit}: the shared expert's tiles run the clamped SiLU-mul only "
            "(act 'silu', swiglu_limit > 0)"
        )
    if weights is None:
        return None
    sizes = (
        (
            2 * inter_dim * model_dim,
            f"E4M3 [2 x {inter_dim}, {model_dim}] (the routed inter_dim)",
        ),
        (
            (2 * inter_dim // 32) * (model_dim // 32),
            f"32x32-block E8M0 scales [{2 * inter_dim // 32}, {model_dim // 32}]",
        ),
        (model_dim * inter_dim, f"E4M3 [{model_dim}, {inter_dim}]"),
        (
            (model_dim // 32) * (inter_dim // 32),
            f"32x32-block E8M0 scales [{model_dim // 32}, {inter_dim // 32}]",
        ),
    )
    return _bytes_violation(
        [
            (name, t, *size)
            for name, t, size in zip(_SHARED_WEIGHT_NAMES, weights, sizes)
        ],
        device,
    )


class SharedExpertInput:
    """The model's shared expert for one MegaMoEV2 call (``forward(shared_in=)``).

    ``x_fp8`` / ``x_scale``: the group-32 MXFP8 pair of the call's rows (E4M3 ``[rows, model_dim]``, row-major
    E8M0 ``[rows, model_dim / 32]``); ``gate_up`` / ``gate_up_scale``: the ``[gate | up]`` E4M3 weight
    ``[2 inter, model_dim]`` in the (16, 16) preshuffle and its 32x32-block E8M0 scales ``[2 inter / 32,
    model_dim / 32]``; ``down`` / ``down_scale``: the same for ``[model_dim, inter]``.
    """

    def __init__(self, x_fp8, x_scale, gate_up, gate_up_scale, down, down_scale):
        self.x_fp8, self.x_scale = x_fp8, x_scale
        self.gate_up, self.gate_up_scale = gate_up, gate_up_scale
        self.down, self.down_scale = down, down_scale

    def violation(self, rows, *, model_dim, inter_dim, act, swiglu_limit, device=None):
        """shared_in_limit_violation of this shared expert, else the one the pair of a ``rows``-row call breaks."""
        return shared_in_limit_violation(
            model_dim=model_dim,
            inter_dim=inter_dim,
            act=act,
            swiglu_limit=swiglu_limit,
            weights=(self.gate_up, self.gate_up_scale, self.down, self.down_scale),
            device=device,
        ) or _bytes_violation(
            (
                ("x_fp8", self.x_fp8, rows * model_dim, f"E4M3 [{rows}, {model_dim}]"),
                (
                    "x_scale",
                    self.x_scale,
                    rows * (model_dim // 32),
                    f"E8M0 [{rows}, {model_dim // 32}]",
                ),
            ),
            device,
        )
