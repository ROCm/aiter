# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Weight-binding and forward-input contracts shared by MegaMoEV2 and its small- and large-input runtimes."""

import math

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


def _tensor_span(tensor: torch.Tensor, live_bytes: int) -> tuple[int, int]:
    ptr = int(tensor.data_ptr())
    return ptr, ptr + live_bytes


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def check_post_combine_norm_inputs(
    *,
    enabled: bool,
    add_residual: bool,
    quant_fp8: bool,
    weight,
    eps,
    residual,
    residual_out,
    out_fp8,
    out_scale,
    run_tokens: int,
    capacity: int,
    model_dim: int,
    device: torch.device,
    slice_output: bool = True,
    inp=None,
    out_bf16=None,
):
    """Validate post-combine RMSNorm inputs/outputs and check buffer aliasing before launch."""
    if not enabled:
        if weight is not None:
            raise ValueError("post_combine_rms_weight needs post_combine_rmsnorm=True")
        if residual is not None:
            raise ValueError(
                "residual needs post_combine_rmsnorm=True and post_combine_add_residual=True"
            )
        if residual_out is not None:
            raise ValueError(
                "residual_out needs post_combine_rmsnorm=True and post_combine_add_residual=True"
            )
        if out_fp8 is not None or out_scale is not None:
            raise ValueError(
                "out_fp8 and out_scale need post_combine_rmsnorm=True and post_combine_quant_fp8=True"
            )
        return None

    if weight is None:
        raise ValueError(
            "post_combine_rms_weight is required: post_combine_rmsnorm=True"
        )
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError("post_combine_rms_weight must be a contiguous bfloat16 tensor")
    if tuple(weight.shape) != (model_dim,) or weight.device != device:
        raise ValueError(
            f"post_combine_rms_weight must have shape ({model_dim},) on {device}"
        )
    if int(weight.data_ptr()) % 16 != 0:
        raise ValueError("post_combine_rms_weight must be 16-byte aligned")

    eps_val = float(eps)
    if not (math.isfinite(eps_val) and eps_val > 0.0):
        raise ValueError("post_combine_rms_eps must be finite and positive")

    if not add_residual:
        if residual is not None:
            raise ValueError("residual requires post_combine_add_residual=True")
        if residual_out is not None:
            raise ValueError("residual_out requires post_combine_add_residual=True")
    else:
        if residual is None:
            raise ValueError("residual is required: post_combine_add_residual=True")
        if (
            not isinstance(residual, torch.Tensor)
            or residual.dtype != torch.bfloat16
            or not residual.is_contiguous()
        ):
            raise ValueError("residual must be a contiguous bfloat16 tensor")
        if (
            tuple(residual.shape) != (run_tokens, model_dim)
            or residual.device != device
        ):
            raise ValueError(
                f"residual must have shape ({run_tokens}, {model_dim}) on {device}"
            )
        if residual.numel() > 0 and int(residual.data_ptr()) % 16 != 0:
            raise ValueError("residual must be 16-byte aligned")
        if residual_out is not None:
            if (
                not isinstance(residual_out, torch.Tensor)
                or residual_out.dtype != torch.bfloat16
                or not residual_out.is_contiguous()
            ):
                raise ValueError("residual_out must be a contiguous bfloat16 tensor")
            if (
                tuple(residual_out.shape) != (run_tokens, model_dim)
                or residual_out.device != device
            ):
                raise ValueError(
                    f"residual_out must have shape ({run_tokens}, {model_dim}) on {device}"
                )
            if residual_out.numel() > 0 and int(residual_out.data_ptr()) % 16 != 0:
                raise ValueError("residual_out must be 16-byte aligned")

    if not quant_fp8:
        if out_fp8 is not None or out_scale is not None:
            raise ValueError(
                "out_fp8 and out_scale require post_combine_quant_fp8=True"
            )
    else:
        if (out_fp8 is None) != (out_scale is None):
            raise ValueError(
                "out_fp8 and out_scale must both be provided or both omitted"
            )
        if out_fp8 is not None:
            expected_rows = run_tokens if slice_output else capacity
            if (
                not isinstance(out_fp8, torch.Tensor)
                or out_fp8.dtype != torch.float8_e4m3fn
                or not out_fp8.is_contiguous()
            ):
                raise ValueError("out_fp8 must be a contiguous float8_e4m3fn tensor")
            if (
                tuple(out_fp8.shape) != (expected_rows, model_dim)
                or out_fp8.device != device
            ):
                raise ValueError(
                    f"out_fp8 must have shape ({expected_rows}, {model_dim}) on {device}"
                )
            if out_fp8.numel() > 0 and int(out_fp8.data_ptr()) % 16 != 0:
                raise ValueError("out_fp8 must be 16-byte aligned")
            if (
                not isinstance(out_scale, torch.Tensor)
                or out_scale.dtype not in (torch.uint8, dtypes.fp8_e8m0)
                or not out_scale.is_contiguous()
            ):
                raise ValueError(
                    f"out_scale must be contiguous uint8 or {dtypes.fp8_e8m0}"
                )
            if (
                tuple(out_scale.shape) != (expected_rows, model_dim // 32)
                or out_scale.device != device
            ):
                raise ValueError(
                    f"out_scale must have shape ({expected_rows}, {model_dim // 32}) on {device}"
                )

    if run_tokens > 0:
        live_bf16_bytes = run_tokens * model_dim * 2
        if (
            inp is not None
            and isinstance(inp, torch.Tensor)
            and inp.dtype == torch.bfloat16
            and residual is not None
            and residual_out is not None
            and out_bf16 is not None
        ):
            from ...comm_collectives_host_shared import check_fused_aliasing

            check_fused_aliasing(inp, residual, out_bf16, residual_out, live_bf16_bytes)

        reads: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
            (
                "post_combine_rms_weight",
                weight,
                _tensor_span(weight, model_dim * 2),
            )
        ]
        if inp is not None and isinstance(inp, torch.Tensor):
            reads.append(
                (
                    "inp",
                    inp,
                    _tensor_span(inp, int(inp.numel()) * int(inp.element_size())),
                )
            )
        if residual is not None:
            reads.append(
                ("residual", residual, _tensor_span(residual, live_bf16_bytes))
            )

        writes: list[tuple[str, torch.Tensor, tuple[int, int]]] = []
        if out_bf16 is not None:
            writes.append(("out", out_bf16, _tensor_span(out_bf16, live_bf16_bytes)))
        if residual_out is not None:
            writes.append(
                (
                    "residual_out",
                    residual_out,
                    _tensor_span(residual_out, live_bf16_bytes),
                )
            )
        if out_fp8 is not None:
            writes.append(
                ("out_fp8", out_fp8, _tensor_span(out_fp8, run_tokens * model_dim))
            )
            writes.append(
                (
                    "out_scale",
                    out_scale,
                    _tensor_span(out_scale, run_tokens * (model_dim // 32)),
                )
            )

        in_place_res = (
            residual is not None
            and residual_out is not None
            and int(residual_out.data_ptr()) == int(residual.data_ptr())
        )
        for wname, _wt, wspan in writes:
            for rname, _rt, rspan in reads:
                if in_place_res and wname == "residual_out" and rname == "residual":
                    continue
                if _spans_overlap(wspan, rspan):
                    raise ValueError(
                        f"{wname} overlaps {rname}; only residual_out aliasing "
                        "residual exactly is allowed"
                    )
        for i, (w1_name, _w1_t, w1_span) in enumerate(writes):
            for w2_name, _w2_t, w2_span in writes[i + 1 :]:
                if _spans_overlap(w1_span, w2_span):
                    raise ValueError(f"{w1_name} and {w2_name} overlap")

    return weight, eps_val, residual, residual_out, out_fp8, out_scale
