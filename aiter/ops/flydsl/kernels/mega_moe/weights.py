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
_FP8_WEIGHT_DTYPES = (torch.float8_e4m3fn, torch.uint8)
_FP8_SCALE_DTYPES = (torch.uint8, dtypes.fp8_e8m0)


def _spec(tensor, name="", *, w_dtype="fp4"):
    if w_dtype == "fp8":
        if name in ("w1", "w2") and tensor.dtype in _FP8_WEIGHT_DTYPES:
            dtype = torch.float8_e4m3fn
        elif name in ("w1_scale", "w2_scale") and tensor.dtype in _FP8_SCALE_DTYPES:
            dtype = torch.uint8
        else:
            dtype = tensor.dtype
    else:
        dtype = torch.uint8 if tensor.dtype in _RAW_BYTE_DTYPES else tensor.dtype
    return tuple(tensor.shape), dtype, tensor.device


def validate_weight_tensor(
    name, tensor, *, w_dtype="fp4", epr, model_dim, inter_dim, device
):
    """Validate one weight or scale tensor for ``w_dtype`` (used by __init__ and direct setters)."""
    if w_dtype != "fp8":
        return
    rules = {
        "w1": (_FP8_WEIGHT_DTYPES, epr * 2 * inter_dim * model_dim, True),
        "w1_scale": (_FP8_SCALE_DTYPES, epr * 2 * inter_dim * (model_dim // 32), False),
        "w2": (_FP8_WEIGHT_DTYPES, epr * model_dim * inter_dim, True),
        "w2_scale": (_FP8_SCALE_DTYPES, epr * model_dim * (inter_dim // 32), False),
    }
    allowed, need, exact = rules[name]
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"quant='a8w8': {name} must be a torch.Tensor")
    if not tensor.is_contiguous():
        raise ValueError(f"quant='a8w8': {name} must be contiguous")
    if tensor.dtype not in allowed:
        raise ValueError(
            f"quant='a8w8': {name} must have dtype in {allowed}, got {tensor.dtype}"
        )
    if tensor.device != device:
        raise ValueError(
            f"quant='a8w8': {name} is on {tensor.device}; expected {device}"
        )
    got = tensor.numel() * tensor.element_size()
    if got != need if exact else got < need:
        raise ValueError(
            f"quant='a8w8': {name} has {got} bytes, expected "
            f"{'' if exact else 'at least '}{need} (MXFP8)"
        )
    if tensor.data_ptr() % 16 != 0:
        raise ValueError(
            f"quant='a8w8': {name} must be 16-byte aligned (data_ptr={tensor.data_ptr():#x})"
        )


def validate_weights(weights, *, w_dtype="fp4", epr, model_dim, inter_dim, device):
    """Validate construction weights for ``w_dtype`` before symmetric-memory setup.

    For ``w_dtype == "fp8"`` (``quant="a8w8"``), validates tensor type, contiguity, OCP FP8 / E8M0
    dtype, device placement, byte extents (exact for weights, minimum for possibly padded
    scales), and 16-byte pointer alignment required by 128-bit weight loaders.
    """
    if w_dtype != "fp8":
        return
    for name, tensor in zip(WEIGHT_NAMES, weights):
        validate_weight_tensor(
            name,
            tensor,
            w_dtype=w_dtype,
            epr=epr,
            model_dim=model_dim,
            inter_dim=inter_dim,
            device=device,
        )


def weight_spec(weights, *, w_dtype="fp4"):
    """(shape, dtype, device) of each weight tensor, with compatible byte-view dtypes normalized."""
    return tuple(
        _spec(t, name, w_dtype=w_dtype) for name, t in zip(WEIGHT_NAMES, weights)
    )


def check_bindable(weights, spec, *, w_dtype="fp4"):
    """Raise unless ``weights`` can be bound to an instance built for ``spec``.

    Launches keep the bound pointers and read their bytes in the construction layout, so a
    weight must be contiguous (a copy made here would die while a captured graph still uses
    it), 16-byte aligned for ``w_dtype == "fp8"``, and match the construction shape, dtype
    and device.
    """
    for name, tensor, expected in zip(WEIGHT_NAMES, weights, spec):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_contiguous():
            raise ValueError(f"bind_weights: {name} must be a contiguous tensor")
        if w_dtype == "fp8" and tensor.data_ptr() % 16 != 0:
            raise ValueError(
                f"bind_weights: {name} must be 16-byte aligned (data_ptr={tensor.data_ptr():#x})"
            )
        got = _spec(tensor, name, w_dtype=w_dtype)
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
    """A shared expert's 1x32 weight scales (row-major E8M0 ``[N, K / 32]``) in the order the MegaMoE kernels' SwiGLU-OAI
    tiles read them (SharedExpertInput ``w_scale_1x32``): block-major, the four K-group bytes of weight row ``16 b + r`` and
    128-K step ``k`` at dword ``(b * K / 128 + k) * 16 + r``, so a 16-row block's step is one 64-byte line. Same shape
    and dtype; a new tensor (convert once when the weights load)."""
    n, kb = scale.shape
    assert n % 16 == 0 and kb % 4 == 0, scale.shape
    raw = scale.contiguous().view(torch.uint8).view(n // 16, 16, kb // 4, 4)
    return raw.permute(0, 2, 1, 3).contiguous().view(n, kb).view(scale.dtype)


class SharedExpertInput:
    """The model's shared expert for one MegaMoEV2 call (``forward(shared_in=)``), and the way back to its
    dense launches.

    ``x_fp8`` / ``x_scale``: the group-32 MXFP8 pair of the call's rows (E4M3 ``[rows, model_dim]``, row-major
    E8M0 ``[rows, model_dim / 32]``); ``gate_up`` / ``gate_up_scale``: the ``[gate | up]`` E4M3 weight
    ``[2 inter, model_dim]`` in the (16, 16) preshuffle and its 32x32-block E8M0 scales ``[2 inter / 32,
    model_dim / 32]`` (``w_scale_1x32``, the SwiGLU-OAI tiles': 1x32 ``[2 inter, model_dim / 32]`` in
    block_major_shared_scales' order); ``down`` / ``down_scale``: the same for ``[model_dim, inter]``. ``dense()``
    returns the shared expert's BF16 rows the usual way; a call that does not compute it in a MegaMoE kernel runs it
    (``used_dense`` then tells the caller). For M3.1 EP8 full A4W4, optional ``routed_fp4`` is
    ``pack_m31_routed_fp4`` of the same BF16 rows. It never replaces the shared expert's MXFP8 input.
    """

    def __init__(
        self,
        x_fp8,
        x_scale,
        gate_up,
        gate_up_scale,
        down,
        down_scale,
        dense,
        w_scale_1x32=False,
        *,
        routed_fp4=None,
    ):
        self.x_fp8, self.x_scale = x_fp8, x_scale
        self.gate_up, self.gate_up_scale = gate_up, gate_up_scale
        self.down, self.down_scale = down, down_scale
        self.w_scale_1x32 = bool(w_scale_1x32)
        self.routed_fp4 = routed_fp4
        self._dense = dense
        self.used_dense = False

    def dense(self):
        self.used_dense = True
        return self._dense()

    @staticmethod
    def _readable(sizes, device) -> bool:
        return all(
            isinstance(t, torch.Tensor)
            and (device is None or t.device == device)
            and t.numel() == n
            and t.element_size() == 1
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
            for t, n in sizes
        )

    def weights_fit(self, model_dim: int, inter_dim: int, device=None) -> bool:
        """Sizes, layout, alignment and (given ``device``) device of the weights a kernel reads (metadata only)."""
        rows = 1 if self.w_scale_1x32 else 32
        return self._readable(
            (
                (self.gate_up, 2 * inter_dim * model_dim),
                (self.gate_up_scale, (2 * inter_dim // rows) * (model_dim // 32)),
                (self.down, model_dim * inter_dim),
                (self.down_scale, (model_dim // rows) * (inter_dim // 32)),
            ),
            device,
        )

    def fits(self, rows: int, model_dim: int, inter_dim: int, device=None) -> bool:
        """``weights_fit`` and the same for the pair of a ``rows``-row call (metadata only)."""
        return (
            rows > 0
            and self.weights_fit(model_dim, inter_dim, device)
            and self._readable(
                (
                    (self.x_fp8, rows * model_dim),
                    (self.x_scale, rows * (model_dim // 32)),
                ),
                device,
            )
        )
