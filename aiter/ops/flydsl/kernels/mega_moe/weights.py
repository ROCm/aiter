# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Weight-binding and forward-input contracts shared by MegaMoEV2 and its small- and large-input runtimes."""

import torch

from aiter.utility import dtypes

from .shared_expert import shared_layout_violation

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
# experts' inter_dim, no bias, the clamped SiLU-mul (act "silu") or SwiGLU-OAI (act "swigluoai", the small-input
# kernel), swiglu_limit > 0, E4M3 weights in the (16, 16) preshuffle with E8M0 scales (shared_scale_rows: 32x32
# blocks, SwiGLU-OAI's 1x32 in block_major_shared_scales' order), and the group-32 MXFP8 pair of the call's rows.
_SHARED_WEIGHT_NAMES = ("gate_up", "gate_up_scale", "down", "down_scale")


def shared_scale_rows(act) -> int:
    """Weight rows a shared-expert E8M0 scale covers (with 32 K): 32 (32x32 blocks); act "swigluoai" 1 (1x32, the
    SwiGLU-OAI tiles', block_major_shared_scales)."""
    return 1 if act == "swigluoai" else 32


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
    *,
    model_dim,
    inter_dim,
    act,
    swiglu_limit,
    large_input=False,
    fp4_rows=False,
    weights=None,
    device=None,
) -> str | None:
    """The in-kernel shared expert's limit (MegaMoEV2.forward(shared_in=)) a layout breaks, and with ``weights``
    (gate_up, gate_up_scale, down, down_scale) one its weights break, as a message naming it; None when the fused
    kernel computes it. ``large_input``: the large-input kernel's limits (MegaMoEV2's large-input route), else the
    small-input kernel's; ``fp4_rows``: a small-input kernel with MXFP4 payload rows (quant "a4w4" without
    m31_full_a4w4). Metadata only."""
    if swiglu_limit <= 0 or act not in ("silu", "swigluoai"):
        return (
            f"act={act!r} swiglu_limit={swiglu_limit}: the shared expert's tiles run the clamped SiLU-mul (act "
            "'silu') or SwiGLU-OAI (act 'swigluoai'), swiglu_limit > 0"
        )
    if act == "swigluoai" and large_input:
        return (
            "act='swigluoai': the large-input kernel's shared tiles run the clamped SiLU-mul only (SwiGLU-OAI: "
            "the small-input route)"
        )
    if act == "swigluoai" and fp4_rows:
        return (
            "act='swigluoai': the SwiGLU-OAI shared tiles run beside MXFP8 payload rows (quant 'a8w4') or the "
            "m31_full_a4w4 protocol only"
        )
    layout = shared_layout_violation(model_dim, inter_dim)
    if layout is not None:
        return layout
    if weights is None:
        return None
    rows = shared_scale_rows(act)
    what = "32x32-block" if rows == 32 else "1x32 (block-major)"
    sizes = (
        (
            2 * inter_dim * model_dim,
            f"E4M3 [2 x {inter_dim}, {model_dim}] (the routed inter_dim)",
        ),
        (
            (2 * inter_dim // rows) * (model_dim // 32),
            f"{what} E8M0 scales [{2 * inter_dim // rows}, {model_dim // 32}]",
        ),
        (model_dim * inter_dim, f"E4M3 [{model_dim}, {inter_dim}]"),
        (
            (model_dim // rows) * (inter_dim // 32),
            f"{what} E8M0 scales [{model_dim // rows}, {inter_dim // 32}]",
        ),
    )
    return _bytes_violation(
        [
            (name, t, *size)
            for name, t, size in zip(_SHARED_WEIGHT_NAMES, weights, sizes)
        ],
        device,
    )


def pack_m31_routed_fp4(x_bf16: torch.Tensor) -> torch.Tensor:
    """Pack each M3.1 input row as 3072 E2M1 bytes then 192 E8M0 bytes.

    Keep this tensor and the independent MXFP8 shared input live and update
    both in place when replaying a captured graph with new inputs.
    """
    from .quant import per_1x32_mx_quant

    if (
        not isinstance(x_bf16, torch.Tensor)
        or x_bf16.ndim != 2
        or not x_bf16.shape[0]
        or x_bf16.shape[1] != 6144
        or x_bf16.dtype != torch.bfloat16
        or not x_bf16.is_cuda
    ):
        raise ValueError("expected nonempty BF16 GPU input [rows, 6144]")
    with torch.cuda.device(x_bf16.device):
        q, scales = per_1x32_mx_quant(x_bf16, quant_mode="fp4")
        return torch.cat((q.view(torch.uint8), scales.view(torch.uint8)), dim=1)


def m31_ep8_expert_order(rank_xor: tuple[int, int]) -> tuple[int, ...]:
    """Logical expert IDs in physical storage order, for both routed weights and scales.

    Each local slot has a 3-bit rank XOR stored in a nibble. Only the rank
    changes, so the same permutation maps logical router IDs to physical IDs.
    """
    if len(rank_xor) != 2 or any(
        type(w) is not int or not 0 <= w < 2**32 or w & 0x88888888 for w in rank_xor
    ):
        raise ValueError("m31_rank_xor must be two words of eight 3-bit rank offsets")
    return tuple(
        e ^ (((rank_xor[(e // 8) % 2] >> (4 * (e % 8))) & 7) << 4) for e in range(128)
    )


def block_major_shared_scales(scale: torch.Tensor) -> torch.Tensor:
    """A shared expert's 1x32 weight scales (row-major E8M0 ``[N, K / 32]``) in the order the MegaMoE kernels'
    SwiGLU-OAI tiles read them (act "swigluoai", shared_scale_rows): block-major, the four K-group bytes of weight
    row ``16 b + r`` and 128-K step ``k`` at dword ``(b * K / 128 + k) * 16 + r``, so a 16-row block's step is one
    64-byte line. Same shape and dtype; a new tensor (convert once when the weights load).
    """
    n, kb = scale.shape
    assert n % 16 == 0 and kb % 4 == 0, scale.shape
    raw = scale.contiguous().view(torch.uint8).view(n // 16, 16, kb // 4, 4)
    return raw.permute(0, 2, 1, 3).contiguous().view(n, kb).view(scale.dtype)


class SharedExpertInput:
    """The model's shared expert for one MegaMoEV2 call (``forward(shared_in=)``).

    ``x_fp8`` / ``x_scale``: the group-32 MXFP8 pair of the call's rows (E4M3 ``[rows, model_dim]``, row-major
    E8M0 ``[rows, model_dim / 32]``); ``gate_up`` / ``gate_up_scale``: the ``[gate | up]`` E4M3 weight
    ``[2 inter, model_dim]`` in the (16, 16) preshuffle and its E8M0 scales (shared_scale_rows: 32x32 blocks
    ``[2 inter / 32, model_dim / 32]``; act "swigluoai" 1x32 ``[2 inter, model_dim / 32]`` in
    block_major_shared_scales' order); ``down`` / ``down_scale``: the same for ``[model_dim, inter]``.
    ``routed_fp4`` (optional, MiniMax-M3.1 EP8 m31_full_a4w4): pack_m31_routed_fp4 of the same BF16 rows, which the
    routed experts then read; it never replaces the shared expert's MXFP8 input.
    """

    def __init__(
        self,
        x_fp8,
        x_scale,
        gate_up,
        gate_up_scale,
        down,
        down_scale,
        *,
        routed_fp4=None,
    ):
        self.x_fp8, self.x_scale = x_fp8, x_scale
        self.gate_up, self.gate_up_scale = gate_up, gate_up_scale
        self.down, self.down_scale = down, down_scale
        self.routed_fp4 = routed_fp4

    def violation(
        self,
        rows,
        *,
        model_dim,
        inter_dim,
        act,
        swiglu_limit,
        large_input=False,
        fp4_rows=False,
        device=None,
    ):
        """shared_in_limit_violation of this shared expert, else the one the pair of a ``rows``-row call breaks."""
        return shared_in_limit_violation(
            model_dim=model_dim,
            inter_dim=inter_dim,
            act=act,
            swiglu_limit=swiglu_limit,
            large_input=large_input,
            fp4_rows=fp4_rows,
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
