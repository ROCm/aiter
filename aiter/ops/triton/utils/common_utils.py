# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.


import json

import torch
import triton


def prev_power_of_2(x: int) -> int:
    out = triton.next_power_of_2(x)
    return out // 2 if out > x else out


STATIC_MAX_SEQ_LENS: list[int] = []
USE_RUNTIME_MAX_SEQ_LEN: bool = False


def autotune_max_seq_len(runtime_max_seq_len: int) -> int:

    if USE_RUNTIME_MAX_SEQ_LEN:
        return prev_power_of_2(runtime_max_seq_len)
    else:
        if STATIC_MAX_SEQ_LENS == []:
            return 1
        for max_len in STATIC_MAX_SEQ_LENS:
            if max_len >= runtime_max_seq_len:
                return max_len
        return STATIC_MAX_SEQ_LENS[-1]


def switch_to_contiguous_if_needed(x: torch.Tensor) -> torch.Tensor:
    if x.stride(-1) == 1:
        return x
    return x.contiguous()


def get_smoothquant_xscale_stride(
    xscale: torch.Tensor, n_cols: int, name: str = "xscale"
) -> int:
    """Check a SmoothQuant per-channel scale and return its element stride.

    The SmoothQuant kernels load the scale at `cols * stride`, so `xscale` is
    used in place. A one-element scale returns stride 0, so every column reads
    the same value. A scale with `n_cols` elements, such as `(N,)`, `(1, N)` or
    a strided view like `buf[:, 0]`, returns the stride between its elements.
    Any other element count, or a shape with more than one dimension larger
    than 1, raises `ValueError` instead of letting the kernel read past the tensor.
    """
    numel = xscale.numel()
    if numel == 1:
        return 0
    if numel != n_cols:
        raise ValueError(
            f"{name} must have 1 or {n_cols} elements, got shape "
            f"{tuple(xscale.shape)} ({numel} elements)."
        )
    strides = [st for sz, st in zip(xscale.shape, xscale.stride()) if sz != 1]
    if len(strides) != 1:
        raise ValueError(
            f"{name} must be a vector with {n_cols} elements along one dimension, "
            f"got shape {tuple(xscale.shape)}."
        )
    return strides[0]


def get_row_scale_stride(
    yscale: torch.Tensor, n_rows: int, name: str = "yscale"
) -> int:
    """Check an output per-row scale and return the stride between its rows.

    `yscale` is `(n_rows,)` or `(n_rows, 1)`. A strided view such as `buf[:, 0]`
    is fine because the kernels store at `row * stride`. Any other shape raises
    `ValueError` instead of letting the kernel write outside the tensor. A zero
    row stride with more than one row, such as an expanded view, also raises
    `ValueError` because all rows would write to the same address.
    """
    if yscale.ndim not in (1, 2) or (yscale.ndim == 2 and yscale.shape[1] != 1):
        raise ValueError(
            f"{name} must have shape ({n_rows},) or ({n_rows}, 1), got "
            f"{tuple(yscale.shape)}."
        )
    if yscale.shape[0] != n_rows:
        raise ValueError(
            f"{name} must have {n_rows} rows, got shape {tuple(yscale.shape)}."
        )
    if yscale.stride(0) == 0 and n_rows > 1:
        raise ValueError(
            f"{name} must not have a zero row stride, got stride "
            f"{tuple(yscale.stride())}."
        )
    return yscale.stride(0)


def max_addressable_bytes(t: torch.Tensor) -> int:
    span = 1
    for size, stride in zip(t.shape, t.stride()):
        if size > 1:
            span += (size - 1) * stride
    return span * t.element_size()


def needs_int64_offsets(*tensors: torch.Tensor | None) -> bool:
    """Buffer ops take a 32-bit byte offset, so a tensor that spans more than
    2**31 - 1 bytes needs 64-bit offsets. A tensor that is None is skipped."""
    return any(max_addressable_bytes(t) > 2**31 - 1 for t in tensors if t is not None)


def serialize_dict(d: dict) -> str:
    return json.dumps(d)


def deserialize_str(s: str) -> dict:
    return json.loads(s)


def strip_annotate(cls):
    """
    Neutralize '__annotate__' so Triton's aggregate hash walker skips it.

    Triton's '@aggregate' builds 'hash_attrs' from 'inspect.getmembers'.
    On Python 3.14 (PEP 649) that yields the compiler-generated annotate
    function, and the JIT's 'record_reference' rejects it with
    "Unsupported function referenced".

    'strip_annotate' can be used like below to remove the problematic attribute:

        @aggregate
        @strip_annotate
        class MyLoader:
            field: gl.constexpr

    No-op on Python < 3.14.

    Fixed upstream in triton-lang/triton main (PR #9529), but NOT in any 3.7.x release.
    """
    _ = cls.__annotations__
    cls.__annotate__ = None
    return cls
