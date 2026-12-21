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


_F32_TINY = float(torch.finfo(torch.float32).tiny)
_F32_MAX = float(torch.finfo(torch.float32).max)
_SH_ATTRS = (
    "x_fp8",
    "x_scale",
    "gate_up",
    "gate_up_scale",
    "down",
    "down_scale",
    "routed_fp4",
)
_WT_ATTRS = (
    ("w1", "_s1_w1"),
    ("w1_scale", "_s1_w1_scale"),
    ("w2", "w2"),
    ("w2_scale", "w2_scale"),
)


class _ValidatedPostCombineNorm(tuple):
    """Pre-validated 6-tuple returned by ``resolve_post_combine_norm``."""


def validate_post_combine_flags(
    enabled, zc, add_res, quant_fp8, *, model_dim, post_gemm2_rmsnorm=False
):
    f = (bool(enabled), bool(zc), bool(add_res), bool(quant_fp8))
    if not f[0] and any(f[1:]):
        raise ValueError(
            "secondary post_combine flags require post_combine_rmsnorm=True"
        )
    if post_gemm2_rmsnorm and f[0]:
        raise ValueError(
            "post_combine_rmsnorm cannot be combined with post_gemm2_rmsnorm"
        )
    if f[0] and int(model_dim) % 512:
        raise ValueError(
            f"post_combine_rmsnorm requires model_dim % 512 == 0, got {model_dim}"
        )
    return f


def shared_read_tensors(shared_in):
    if shared_in is None:
        return ()
    return tuple((f"shared_in.{a}", getattr(shared_in, a, None)) for a in _SH_ATTRS)


def weight_read_tensors(obj):
    return tuple((nm, getattr(obj, attr, None)) for nm, attr in _WT_ATTRS)


def _check_tensor(name, t, dtypes_ok, shape, device, align16=True):
    ok = isinstance(t, torch.Tensor) and t.dtype in dtypes_ok and t.is_contiguous()
    if not ok:
        fmt = " or ".join(str(d).removeprefix("torch.") for d in dtypes_ok)
        raise ValueError(f"{name} must be a contiguous {fmt} tensor")
    if tuple(t.shape) != shape or t.device != device:
        raise ValueError(f"{name} must have shape {shape} on {device}")
    if align16 and t.numel() > 0 and int(t.data_ptr()) % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def resolve_post_combine_norm(
    flags,
    post_combine_norm=None,
    *,
    weight=None,
    eps=1e-6,
    residual=None,
    residual_out=None,
    out_fp8=None,
    out_scale=None,
    default_buffers=None,
    run_tokens,
    capacity,
    model_dim,
    device,
    slice_output=True,
    inp=None,
    out_bf16=None,
    read_tensors=(),
):
    """Unpack/default ``out_fp8``/``out_scale`` and validate post-combine norm once."""
    enabled, add_res, q_fp8 = flags
    if enabled and isinstance(post_combine_norm, _ValidatedPostCombineNorm):
        return post_combine_norm
    if post_combine_norm is not None:
        weight, eps, residual, residual_out, out_fp8, out_scale = post_combine_norm
    if not enabled:
        if weight is not None:
            raise ValueError("post_combine_rms_weight needs post_combine_rmsnorm=True")
        if residual is not None or residual_out is not None:
            raise ValueError("residual needs post_combine_rmsnorm=True")
        if out_fp8 is not None or out_scale is not None:
            raise ValueError("out_fp8 and out_scale need post_combine_rmsnorm=True")
        return None
    if q_fp8 and out_fp8 is None and out_scale is None and default_buffers is not None:
        r = run_tokens if slice_output else capacity
        out_fp8, out_scale = default_buffers[0][:r], default_buffers[1][:r]
    bf16, rshape = (torch.bfloat16,), (run_tokens, model_dim)
    if weight is None:
        raise ValueError(
            "post_combine_rms_weight is required: post_combine_rmsnorm=True"
        )
    _check_tensor("post_combine_rms_weight", weight, bf16, (model_dim,), device)
    eps_v = float("nan") if isinstance(eps, bool) else float(eps)
    if not (math.isfinite(eps_v) and _F32_TINY <= eps_v <= _F32_MAX):
        raise ValueError("post_combine_rms_eps must be finite and positive in float32")
    if not add_res:
        if residual is not None or residual_out is not None:
            raise ValueError("residual requires post_combine_add_residual=True")
    else:
        if residual is None:
            raise ValueError("residual is required: post_combine_add_residual=True")
        _check_tensor("residual", residual, bf16, rshape, device)
        if residual_out is not None:
            _check_tensor("residual_out", residual_out, bf16, rshape, device)
    if not q_fp8:
        if out_fp8 is not None or out_scale is not None:
            raise ValueError(
                "out_fp8 and out_scale require post_combine_quant_fp8=True"
            )
    else:
        if (out_fp8 is None) != (out_scale is None):
            raise ValueError("out_fp8 and out_scale must both be provided or omitted")
        if out_fp8 is None:
            raise ValueError("out_fp8 and out_scale are required for quant_fp8=True")
        er = run_tokens if slice_output else capacity
        _check_tensor(
            "out_fp8", out_fp8, (torch.float8_e4m3fn,), (er, model_dim), device
        )
        sc_dt = (torch.uint8, dtypes.fp8_e8m0)
        _check_tensor(
            "out_scale", out_scale, sc_dt, (er, model_dim // 32), device, False
        )
    if run_tokens > 0:
        lb = run_tokens * model_dim * 2
        reads = [("post_combine_rms_weight", int(weight.data_ptr()), model_dim * 2)]
        for nm, t in (("residual", residual), ("inp", inp), *read_tensors):
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                reads.append((nm, int(t.data_ptr()), int(t.numel() * t.element_size())))
        wspecs = (
            ("out", out_bf16, lb),
            ("residual_out", residual_out, lb),
            ("out_fp8", out_fp8, run_tokens * model_dim),
            ("out_scale", out_scale, run_tokens * (model_dim // 32)),
        )
        writes = [(n, int(t.data_ptr()), nb) for n, t, nb in wspecs if t is not None]
        ip = residual is not None and residual_out is not None
        ip = ip and int(residual_out.data_ptr()) == int(residual.data_ptr())
        for wn, wp, wnb in writes:
            for rn, rp, rnb in reads:
                if ip and wn == "residual_out" and rn == "residual":
                    continue
                if max(wp, rp) < min(wp + wnb, rp + rnb):
                    raise ValueError(f"{wn} overlaps {rn}")
        for i, (w1, p1, n1) in enumerate(writes):
            for w2, p2, n2 in writes[i + 1 :]:
                if max(p1, p2) < min(p1 + n1, p2 + n2):
                    raise ValueError(f"{w1} and {w2} overlap")
    return _ValidatedPostCombineNorm(
        (weight, eps_v, residual, residual_out, out_fp8, out_scale)
    )
