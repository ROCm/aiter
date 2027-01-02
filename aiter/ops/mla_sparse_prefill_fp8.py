# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Canonical FP8 sparse MLA prefill & single-launch dual-bank public API."""

import math

import torch

try:
    from torch.fx.experimental.symbolic_shapes import statically_known_true
except ImportError:
    statically_known_true = None

from aiter.jit.utils.chip_info import get_gfx_runtime
from csrc.cpp_itfs.torch_utils import direct_register_custom_op

__all__ = ["mla_prefill_sparse_fp8"]

_SUPPORTED_KV_FORMATS = ("fp8_e4m3fn",)
_NOPE_DIM = 512
_ROPE_DIM = 64
_KV_DIM = _NOPE_DIM + _ROPE_DIM
_HEADS_PER_GROUP = 16
_MAX_GRID_Y = 65535
_MAX_Q_HEADS = _MAX_GRID_Y * _HEADS_PER_GROUP
_MAX_I32 = (1 << 31) - 1
_MAX_U32 = 0xFFFFFFFF
_MAX_TOPK = (1 << 29) - 64
_LOG2E = math.log2(math.e)
_MAX_FP32 = 3.4028234663852886e38
_Q_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
_KV_DTYPES = (torch.float8_e4m3fn,)
_IDX_DTYPES = (torch.int32, torch.int64)
_VALID_ROWS_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _safe_get_gfx_runtime(getter=None) -> str:
    fn = get_gfx_runtime if getter is None else getter
    try:
        return str(fn() or "").split(":", 1)[0]
    except (RuntimeError, KeyError):
        return ""


def _max_head_stride(elem_bytes: int, row_dim: int) -> int:
    """Maximum head stride (in elements) keeping 16-head-group 32-bit byte offsets safe."""
    row_bytes = row_dim * elem_bytes
    return (_MAX_U32 - row_bytes) // ((_HEADS_PER_GROUP - 1) * elem_bytes)


def _is_valid_softmax_scale(scale: object) -> bool:
    if not isinstance(scale, (int, float)) or isinstance(scale, bool):
        return False
    try:
        return (
            math.isfinite(scale)
            and scale >= 0.0
            and abs(float(scale)) * _LOG2E <= _MAX_FP32
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _validate_softmax_scale(name: str, scale: object) -> float:
    if torch.compiler.is_compiling():
        # Dynamo with specialize_float=False can pass float/SymFloat for which
        # math.isfinite raises Unsupported; concrete runtime validates in
        # _mla_prefill_sparse_fp8_out.
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float, torch.SymFloat, torch.SymInt))
            or type(scale).__name__ == "SymFloat"
        ):
            raise ValueError(
                f"{name}: expected finite non-negative int/float with "
                f"|scale| * log2(e) <= {_MAX_FP32!r}, got {scale!r}"
            )
        return float(scale) if isinstance(scale, int) else scale
    if not _is_valid_softmax_scale(scale):
        raise ValueError(
            f"{name}: expected finite non-negative int/float with "
            f"|scale| * log2(e) <= {_MAX_FP32!r}, got {scale!r}"
        )
    return float(scale)


def _is_fake_tensor(t: torch.Tensor) -> bool:
    return type(t).__name__ == "FakeTensor" or "fake_tensor" in type(t).__module__


def _is_empty_concrete(t: torch.Tensor) -> bool:
    return any(isinstance(s, int) and s == 0 for s in t.shape)


def _can_inspect_ptr(t: torch.Tensor) -> bool:
    return (
        not _is_empty_concrete(t)
        and not torch.compiler.is_compiling()
        and not _is_fake_tensor(t)
    )


def _is_plain_tensor(t: object) -> bool:
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided:
        return False
    # Dynamo cannot trace is_neg()/is_conj() into FX graphs; eager calls check
    # here and compiled runtime checks inside _mla_prefill_sparse_fp8_out.
    return torch.compiler.is_compiling() or not (t.is_neg() or t.is_conj())


def _require_plain_tensor(name: str, t: torch.Tensor) -> None:
    if not _is_plain_tensor(t):
        raise ValueError(
            f"{name}: expected plain strided tensor without lazy negation or conjugation"
        )


def _require_aligned_ptr(name: str, t: torch.Tensor, align: int) -> None:
    if _can_inspect_ptr(t) and (t.data_ptr() % align) != 0:
        raise ValueError(
            f"{name}: data_ptr must be {align}-byte aligned, got {hex(t.data_ptr())}"
        )


def _same_storage(t1: torch.Tensor, t2: torch.Tensor) -> bool:
    s1 = t1.untyped_storage()
    s2 = t2.untyped_storage()
    if s1 is s2:
        return True
    if not torch.compiler.is_compiling() or _is_fake_tensor(t1) or _is_fake_tensor(t2):
        c1 = getattr(s1, "_cdata", None)
        c2 = getattr(s2, "_cdata", None)
        if c1 is not None and c2 is not None:
            return c1 == c2
    return False


def _storage_byte_range(t: torch.Tensor) -> tuple[int, int] | None:
    """Return concrete [start, end) byte range in untyped_storage, or None if symbolic."""
    off = t.storage_offset()
    dims = t.shape
    strides = t.stride()
    if not (
        isinstance(off, int)
        and all(isinstance(s, int) for s in dims)
        and all(isinstance(st, int) for st in strides)
    ):
        return None
    elem_bytes = t.element_size()
    lo = off
    hi = off
    for s, st in zip(dims, strides):
        if s <= 1:
            continue
        delta = (s - 1) * st
        if delta < 0:
            lo += delta
        else:
            hi += delta
    return (lo * elem_bytes, (hi + 1) * elem_bytes)


def _tensor_byte_range(t: torch.Tensor | None) -> tuple[int, int] | None:
    if t is None or not _can_inspect_ptr(t):
        return None
    start = t.data_ptr()
    lo = 0
    hi = 0
    for s, st in zip(t.shape, t.stride()):
        if s <= 1:
            continue
        delta = (s - 1) * st
        if delta < 0:
            lo += delta
        else:
            hi += delta
    elem_bytes = t.element_size()
    return (start + lo * elem_bytes, start + (hi + 1) * elem_bytes)


def _symbolic_storage_byte_range(t: torch.Tensor) -> tuple[object, object] | None:
    """Return [lo, hi) byte interval (concrete or SymInt), or None if unprovable."""
    off = t.storage_offset()
    dims = t.shape
    strides = t.stride()
    elem_bytes = t.element_size()
    lo = off
    hi = off
    for s, st in zip(dims, strides):
        if isinstance(s, int) and s <= 1:
            continue
        if isinstance(st, int):
            if st < 0:
                if isinstance(s, int):
                    lo = lo + (s - 1) * st
                    continue
                return None
            hi = hi + (s - 1) * st
        else:
            if statically_known_true is None or not statically_known_true(st >= 0):
                return None
            hi = hi + (s - 1) * st
    return (lo * elem_bytes, (hi + 1) * elem_bytes)


def _min_concrete_byte_range(t: torch.Tensor) -> tuple[int, int] | None:
    """Return concrete [lo, hi) byte sub-interval guaranteed occupied if non-empty."""
    off = t.storage_offset()
    if not isinstance(off, int):
        return None
    elem_bytes = t.element_size()
    lo = off
    hi = off
    for s, st in zip(t.shape, t.stride()):
        if not (isinstance(s, int) and isinstance(st, int)) or s <= 1:
            continue
        delta = (s - 1) * st
        if delta < 0:
            lo += delta
        else:
            hi += delta
    return (lo * elem_bytes, (hi + 1) * elem_bytes)


def _tensors_overlap(t1: torch.Tensor, t2: torch.Tensor) -> bool:
    if t1.device != t2.device:
        return False
    if _is_empty_concrete(t1) or _is_empty_concrete(t2):
        return False
    if torch.compiler.is_compiling() or _is_fake_tensor(t1) or _is_fake_tensor(t2):
        if not _same_storage(t1, t2):
            return False
        if t1 is t2:
            return True
        r1 = _storage_byte_range(t1)
        r2 = _storage_byte_range(t2)
        if r1 is not None and r2 is not None:
            return r1[0] < r2[1] and r2[0] < r1[1]
        if statically_known_true is not None:
            sr1 = _symbolic_storage_byte_range(t1)
            sr2 = _symbolic_storage_byte_range(t2)
            if sr1 is not None and sr2 is not None:
                lo1, hi1 = sr1
                lo2, hi2 = sr2
                if statically_known_true(hi1 <= lo2) or statically_known_true(
                    hi2 <= lo1
                ):
                    return False
                if statically_known_true(lo1 < hi2) and statically_known_true(
                    lo2 < hi1
                ):
                    return True
        # Under symbolic shapes, only reject overlap provable from concrete
        # metadata (no Dynamo specialization guards); exact pointer overlap is
        # always enforced at runtime in _check_runtime_guards.
        m1 = _min_concrete_byte_range(t1)
        m2 = _min_concrete_byte_range(t2)
        if m1 is not None and m2 is not None:
            return m1[0] < m2[1] and m2[0] < m1[1]
        return False
    r1 = _tensor_byte_range(t1)
    r2 = _tensor_byte_range(t2)
    if r1 is None or r2 is None:
        return False
    return r1[0] < r2[1] and r2[0] < r1[1]


def _check_no_storage_overlap(
    out_entries: list[tuple[str, torch.Tensor | None]],
    in_entries: list[tuple[str, torch.Tensor | None]],
) -> None:
    outs = [(name, t) for name, t in out_entries if t is not None]
    for i in range(len(outs)):
        n1, t1 = outs[i]
        for j in range(i + 1, len(outs)):
            n2, t2 = outs[j]
            if _tensors_overlap(t1, t2):
                raise ValueError(f"{n1} and {n2} must not alias or overlap in memory")
    for in_name, t_in in in_entries:
        if t_in is None:
            continue
        for out_name, t_out in outs:
            if _tensors_overlap(t_out, t_in):
                raise ValueError(
                    f"{out_name} must not alias or overlap input {in_name} in memory"
                )


def _try_flatten_kv_2d(kv: torch.Tensor) -> torch.Tensor | None:
    if kv.ndim == 2:
        return kv
    if kv.ndim == 3 and kv.shape[1] == 1:
        return kv.squeeze(1)
    if kv.ndim == 4 and kv.shape[1:3] == (1, 1):
        return kv.squeeze(2).squeeze(1)
    if kv.ndim >= 3:
        try:
            return kv.view(-1, kv.shape[-1])
        except RuntimeError:
            return None
    return None


def _as_kv_2d(
    name: str,
    kv: torch.Tensor,
    device: torch.device | None = None,
    *,
    allow_empty: bool = False,
) -> torch.Tensor:
    _require_plain_tensor(name, kv)
    if device is not None and kv.device != device:
        raise ValueError(f"{name}: expected device {device}, got {kv.device}")
    if kv.ndim < 2:
        raise ValueError(f"{name}: expected >=2D KV tensor, got {list(kv.shape)}")
    kv_2d = _try_flatten_kv_2d(kv)
    if kv_2d is None:
        raise ValueError(
            f"{name}: shape {list(kv.shape)} with strides {tuple(kv.stride())} "
            "is not view-flattenable to 2D without copying"
        )
    if (
        (not allow_empty and kv_2d.shape[0] <= 0)
        or kv_2d.shape[0] > _MAX_I32
        or kv_2d.shape[1] < _KV_DIM
    ):
        raise ValueError(
            f"{name}: expected non-empty shape [N<={_MAX_I32}, >={_KV_DIM}], "
            f"got {list(kv.shape)}"
        )
    if kv_2d.stride(1) != 1:
        raise ValueError(
            f"{name}: expected unit last stride, got {tuple(kv_2d.stride())}"
        )
    if not (_KV_DIM <= kv_2d.stride(0) <= _MAX_U32) or (kv_2d.stride(0) % 4) != 0:
        raise ValueError(
            f"{name}: expected 4-byte aligned row stride in [{_KV_DIM}, {_MAX_U32}], "
            f"got {kv_2d.stride(0)}"
        )
    if kv_2d.dtype not in _KV_DTYPES:
        raise ValueError(f"{name}: expected float8_e4m3fn, got {kv_2d.dtype}")
    _require_aligned_ptr(name, kv_2d, 4)
    return kv_2d


def _validate_q_pair(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    *,
    check_plain: bool = True,
) -> tuple[int, int, torch.device]:
    if check_plain:
        _require_plain_tensor("q_nope", q_nope)
        _require_plain_tensor("q_rope", q_rope)
    if q_nope.ndim != 3 or q_rope.ndim != 3:
        raise ValueError(
            f"expected 3D q_nope/q_rope, got {list(q_nope.shape)} and {list(q_rope.shape)}"
        )
    if not q_nope.is_cuda:
        raise ValueError(f"q_nope must be a CUDA/ROCm tensor, got {q_nope.device}")
    device = q_nope.device
    if q_rope.device != device:
        raise ValueError(f"q_rope: expected device {device}, got {q_rope.device}")
    M, H, d_nope = q_nope.shape
    if not (0 <= M <= _MAX_I32):
        raise ValueError(f"M: expected 0 <= M <= {_MAX_I32}, got {M}")
    if H <= 0 or (H % _HEADS_PER_GROUP) != 0 or H > _MAX_Q_HEADS:
        raise ValueError(
            f"expected H positive multiple of {_HEADS_PER_GROUP} and <= {_MAX_Q_HEADS}, "
            f"got {H}"
        )
    if d_nope != _NOPE_DIM:
        raise ValueError(f"expected D_nope={_NOPE_DIM}, got {d_nope}")
    if tuple(q_rope.shape) != (M, H, _ROPE_DIM):
        raise ValueError(
            f"expected q_rope=[{M}, {H}, {_ROPE_DIM}], got {list(q_rope.shape)}"
        )
    if q_nope.dtype not in _Q_DTYPES or q_rope.dtype != q_nope.dtype:
        raise ValueError(
            f"q_nope/q_rope must be matching bfloat16 or float8_e4m3fn, "
            f"got {q_nope.dtype}, {q_rope.dtype}"
        )
    if q_nope.stride(-1) != 1 or q_rope.stride(-1) != 1:
        raise ValueError("q_nope and q_rope must have unit last stride")
    q_elem = q_nope.element_size()
    max_nope_sh = _max_head_stride(q_elem, _NOPE_DIM)
    max_rope_sh = _max_head_stride(q_elem, _ROPE_DIM)
    if not (0 <= q_nope.stride(1) <= max_nope_sh):
        raise ValueError(
            f"q_nope head stride must be in [0, {max_nope_sh}], got {q_nope.stride(1)}"
        )
    if not (0 <= q_rope.stride(1) <= max_rope_sh):
        raise ValueError(
            f"q_rope head stride must be in [0, {max_rope_sh}], got {q_rope.stride(1)}"
        )
    if (
        (q_nope.stride(1) * q_elem) % 16 != 0
        or (q_rope.stride(1) * q_elem) % 16 != 0
        or (M > 1 and (q_nope.stride(0) * q_elem) % 16 != 0)
        or (M > 1 and (q_rope.stride(0) * q_elem) % 16 != 0)
    ):
        raise ValueError("q_nope and q_rope row/head strides must be 16-byte aligned")
    _require_aligned_ptr("q_nope", q_nope, 16)
    _require_aligned_ptr("q_rope", q_rope, 16)
    return M, H, device


def _require_copy_allowed(name: str, reason: str, allow_copies: bool) -> None:
    if not allow_copies:
        raise ValueError(
            f"{name}: {reason} requires a temporary PyTorch allocation/copy, "
            "which an opaque stream cannot order; pass a torch.cuda.Stream or "
            "pre-converted contiguous buffers"
        )


def _validate_scale(
    name: str,
    scale: torch.Tensor | None,
    device: torch.device,
    *,
    allow_copies: bool = True,
    materialize: bool = True,
) -> torch.Tensor | None:
    if scale is None:
        return None
    _require_plain_tensor(name, scale)
    if scale.numel() != 1 or scale.dtype != torch.float32 or scale.device != device:
        raise ValueError(
            f"{name}: expected 1-element float32 tensor on {device}, got "
            f"{type(scale).__name__} {getattr(scale, 'dtype', None)}"
        )
    if not materialize:
        return None
    if not scale.is_contiguous():
        _require_copy_allowed(name, "non-contiguous layout", allow_copies)
        out = scale.contiguous()
    else:
        out = scale
    _require_aligned_ptr(name, out, 4)
    return out


def _validate_i32_1d(
    name: str,
    tensor: torch.Tensor | None,
    min_len: int,
    device: torch.device,
    *,
    max_val: int | None = None,
    allow_copies: bool = True,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    _require_plain_tensor(name, tensor)
    if tensor.device != device:
        raise ValueError(f"{name}: expected device {device}, got {tensor.device}")
    if tensor.dtype not in _IDX_DTYPES:
        raise ValueError(f"{name}: expected int32 or int64, got {tensor.dtype}")
    try:
        t = tensor.view(-1)
    except RuntimeError:
        _require_copy_allowed(name, "contiguous flatten", allow_copies)
        t = tensor.reshape(-1)
    if t.numel() < min_len:
        raise ValueError(
            f"{name}: expected at least {min_len} elements, got {t.numel()}"
        )
    if t.dtype != torch.int32:
        _require_copy_allowed(name, f"dtype {t.dtype} -> int32 cast", allow_copies)
        if max_val is not None:
            t = t.clamp(min=0, max=max_val).to(torch.int32)
        else:
            t = t.to(torch.int32)
    if not t.is_contiguous():
        _require_copy_allowed(name, "non-contiguous layout", allow_copies)
        t = t.contiguous()
    _require_aligned_ptr(name, t, 4)
    return t


def _validate_indices(
    name: str,
    indices: torch.Tensor,
    is_csr: bool,
    M: int,
    kv_rows: int,
    device: torch.device,
    *,
    allow_copies: bool = True,
) -> torch.Tensor:
    _require_plain_tensor(name, indices)
    if indices.device != device:
        raise ValueError(f"{name}: expected device {device}, got {indices.device}")
    if indices.dtype not in _IDX_DTYPES:
        raise ValueError(f"{name}: expected int32 or int64, got {indices.dtype}")
    if is_csr:
        if indices.ndim != 1:
            raise ValueError(
                f"{name}: CSR mode requires 1D indices, got {list(indices.shape)}"
            )
        nnz = indices.numel()
        if isinstance(nnz, int) and nnz > _MAX_I32:
            raise ValueError(f"{name}: CSR nnz must be <= {_MAX_I32}, got {nnz}")
        idx = indices
        if idx.dtype != torch.int32:
            _require_copy_allowed(
                name, f"dtype {idx.dtype} -> int32 cast", allow_copies
            )
            valid = (idx >= 0) & (idx < kv_rows)
            idx = torch.where(valid, idx, -1).to(torch.int32)
        if not idx.is_contiguous():
            _require_copy_allowed(name, "non-contiguous layout", allow_copies)
            idx = idx.contiguous()
        _require_aligned_ptr(name, idx, 4)
        return idx

    idx = indices.squeeze(1) if indices.ndim == 3 and indices.shape[1] == 1 else indices
    if idx.ndim != 2 or idx.shape[0] != M or not (0 <= idx.shape[1] <= _MAX_TOPK):
        raise ValueError(
            f"{name}: expected shape [{M}, K<={_MAX_TOPK}] or [{M}, 1, K], "
            f"got {list(indices.shape)}"
        )
    if idx.dtype != torch.int32:
        _require_copy_allowed(name, f"dtype {idx.dtype} -> int32 cast", allow_copies)
        valid = (idx >= 0) & (idx < kv_rows)
        idx = torch.where(valid, idx, -1).to(torch.int32)
    if idx.stride(1) != 1:
        _require_copy_allowed(name, "non-unit last stride", allow_copies)
        idx = idx.contiguous()
    _require_aligned_ptr(name, idx, 4)
    return idx


def _validate_valid_rows(
    valid_rows: torch.Tensor | None,
    M: int,
    device: torch.device,
    *,
    allow_copies: bool = True,
) -> torch.Tensor | None:
    if valid_rows is None:
        return None
    _require_plain_tensor("valid_rows", valid_rows)
    if valid_rows.device != device:
        raise ValueError(
            f"valid_rows: expected device {device}, got {valid_rows.device}"
        )
    if valid_rows.dtype not in _VALID_ROWS_DTYPES:
        raise ValueError(
            f"valid_rows: expected bool or integer dtype, got {valid_rows.dtype}"
        )
    try:
        vr = valid_rows.view(-1)
    except RuntimeError:
        _require_copy_allowed("valid_rows", "contiguous flatten", allow_copies)
        vr = valid_rows.reshape(-1)
    if vr.numel() < M:
        raise ValueError(
            f"valid_rows: expected at least {M} elements, got {vr.numel()}"
        )
    if vr.dtype not in (torch.bool, torch.uint8, torch.int8):
        _require_copy_allowed(
            "valid_rows", f"dtype {vr.dtype} -> uint8 cast", allow_copies
        )
        vr = (vr != 0).to(torch.uint8)
    if not vr.is_contiguous():
        _require_copy_allowed("valid_rows", "non-contiguous layout", allow_copies)
        vr = vr.contiguous()
    return vr


def _validate_out(
    out: torch.Tensor | None, M: int, H: int, device: torch.device
) -> torch.Tensor:
    if out is None:
        return torch.empty((M, H, _NOPE_DIM), dtype=torch.bfloat16, device=device)
    _require_plain_tensor("out", out)
    max_out_stride_h = _max_head_stride(2, _NOPE_DIM)
    if (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (M, H, _NOPE_DIM)
        or out.stride(2) != 1
        or not (_NOPE_DIM <= out.stride(1) <= max_out_stride_h)
        or (M > 1 and out.stride(0) < H * out.stride(1))
        or (out.stride(1) * 2) % 16 != 0
        or (M > 1 and (out.stride(0) * 2) % 16 != 0)
        or out.device != device
    ):
        raise ValueError(
            f"out: expected non-overlapping 16B-aligned bf16 [{M}, {H}, {_NOPE_DIM}] "
            f"with unit last stride and head stride in [{_NOPE_DIM}, {max_out_stride_h}] "
            f"on {device}, got {out.dtype} {list(out.shape)} "
            f"stride={tuple(out.stride())} on {out.device}"
        )
    _require_aligned_ptr("out", out, 16)
    return out


def _validate_lse_out(
    lse_out: torch.Tensor | None, M: int, H: int, device: torch.device
) -> torch.Tensor:
    if lse_out is None:
        return torch.empty((M, H), dtype=torch.float32, device=device)
    _require_plain_tensor("lse_out", lse_out)
    if (
        lse_out.dtype != torch.float32
        or tuple(lse_out.shape) != (M, H)
        or lse_out.stride(1) != 1
        or (M > 1 and lse_out.stride(0) < H)
        or lse_out.device != device
    ):
        raise ValueError(
            f"lse_out: expected non-overlapping fp32 [{M}, {H}] with stride(1)==1 "
            f"on {device}, got {lse_out.dtype} {list(lse_out.shape)} "
            f"stride={tuple(lse_out.stride())} on {lse_out.device}"
        )
    _require_aligned_ptr("lse_out", lse_out, 4)
    return lse_out


def _check_runtime_guards(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    indptr: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    kv_scale: torch.Tensor | None,
    kv_b: torch.Tensor | None,
    indices_b: torch.Tensor | None,
    indptr_b: torch.Tensor | None,
    topk_length_b: torch.Tensor | None,
    kv_scale_b: torch.Tensor | None,
    valid_rows: torch.Tensor | None,
) -> None:
    for name, t, align in (
        ("q_nope", q_nope, 16),
        ("q_rope", q_rope, 16),
        ("kv", kv, 4),
        ("indices", indices, 4),
        ("out", out, 16),
        ("lse_out", lse, 4),
        ("indptr", indptr, 4),
        ("topk_length", topk_length, 4),
        ("q_scale", q_scale, 4),
        ("kv_scale", kv_scale, 4),
        ("kv_b", kv_b, 4),
        ("indices_b", indices_b, 4),
        ("indptr_b", indptr_b, 4),
        ("topk_length_b", topk_length_b, 4),
        ("kv_scale_b", kv_scale_b, 4),
        ("valid_rows", valid_rows, 1),
    ):
        if t is None:
            continue
        _require_plain_tensor(name, t)
        if align > 1:
            _require_aligned_ptr(name, t, align)
    _check_no_storage_overlap(
        [("out", out), ("lse_out", lse)],
        [
            ("q_nope", q_nope),
            ("q_rope", q_rope),
            ("kv", kv),
            ("indices", indices),
            ("indptr", indptr),
            ("topk_length", topk_length),
            ("q_scale", q_scale),
            ("kv_scale", kv_scale),
            ("kv_b", kv_b),
            ("indices_b", indices_b),
            ("indptr_b", indptr_b),
            ("topk_length_b", topk_length_b),
            ("kv_scale_b", kv_scale_b),
            ("valid_rows", valid_rows),
        ],
    )


def _mla_prefill_sparse_fp8_out(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    softmax_scale: float,
    indptr: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    kv_b: torch.Tensor | None = None,
    indices_b: torch.Tensor | None = None,
    indptr_b: torch.Tensor | None = None,
    topk_length_b: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
) -> None:
    # Runtime target discovery stays inside the opaque op, outside Dynamo.
    arch = _safe_get_gfx_runtime()
    if arch != "gfx1250":
        raise NotImplementedError(
            "mla_prefill_sparse_fp8 requires non-strict gfx1250 "
            f"(plain FP8 K128 WMMA), got {arch or 'unknown'}"
        )
    softmax_scale = _validate_softmax_scale("softmax_scale", softmax_scale)
    _check_runtime_guards(
        q_nope,
        q_rope,
        kv,
        indices,
        out,
        lse,
        indptr,
        topk_length,
        q_scale,
        kv_scale,
        kv_b,
        indices_b,
        indptr_b,
        topk_length_b,
        kv_scale_b,
        valid_rows,
    )
    if q_nope.shape[0] == 0:
        return
    from aiter.ops.flydsl.mla_kernels import flydsl_mla_prefill_sparse_fp8

    flydsl_mla_prefill_sparse_fp8(
        q_nope,
        q_rope,
        kv,
        indices,
        softmax_scale,
        indptr_a=indptr,
        topk_length_a=topk_length,
        q_scale=q_scale,
        kv_scale_a=kv_scale,
        kv_b=kv_b,
        indices_b=indices_b,
        indptr_b=indptr_b,
        topk_length_b=topk_length_b,
        kv_scale_b=kv_scale_b,
        valid_rows=valid_rows,
        return_lse=lse is not None,
        out=out,
        lse_out=lse,
    )


def _fake_mla_prefill_sparse_fp8_out(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    softmax_scale: float,
    indptr: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    kv_b: torch.Tensor | None = None,
    indices_b: torch.Tensor | None = None,
    indptr_b: torch.Tensor | None = None,
    topk_length_b: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
) -> None:
    # AOTAutograd / Dynamo invoke fake_impl on real FakeTensors, so enforce
    # storage-alias refusal here where untyped_storage()._cdata is concrete.
    _check_no_storage_overlap(
        [("out", out), ("lse_out", lse)],
        [
            ("q_nope", q_nope),
            ("q_rope", q_rope),
            ("kv", kv),
            ("indices", indices),
            ("indptr", indptr),
            ("topk_length", topk_length),
            ("q_scale", q_scale),
            ("kv_scale", kv_scale),
            ("kv_b", kv_b),
            ("indices_b", indices_b),
            ("indptr_b", indptr_b),
            ("topk_length_b", topk_length_b),
            ("kv_scale_b", kv_scale_b),
            ("valid_rows", valid_rows),
        ],
    )


direct_register_custom_op(
    "mla_prefill_sparse_fp8_out",
    _mla_prefill_sparse_fp8_out,
    ["out", "lse"],
    fake_impl=_fake_mla_prefill_sparse_fp8_out,
)


def mla_prefill_sparse_fp8(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    *,
    kv_format: str = "fp8_e4m3fn",
    q_rope: torch.Tensor | None = None,
    indptr: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    kv_b: torch.Tensor | None = None,
    indices_b: torch.Tensor | None = None,
    kv_format_b: str | None = None,
    indptr_b: torch.Tensor | None = None,
    topk_length_b: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    lse_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """FP8 sparse MLA prefill and optional single-launch dual-bank attention.

    Shapes and layouts:
    - ``q``: ``[M, H, 576]`` concatenated (zero-copy split into 512 NoPE + 64
      RoPE) when ``q_rope is None``, or split ``q`` ``[M, H, 512]`` with
      ``q_rope`` ``[M, H, 64]``. Supported dtypes: ``bfloat16`` or
      ``float8_e4m3fn``. ``H`` must be a positive multiple of 16 up to
      ``65535 * 16``. Head/row strides must be 16-byte aligned with unit last
      stride and head stride bounded so 16-head-group 32-bit byte offsets never
      wrap (``15 * stride_h * elem_bytes + row_bytes <= 0xFFFFFFFF``).
    - ``kv`` / ``kv_b``: raw 576-byte ``float8_e4m3fn`` KV pools (``[N, 576]``,
      ``[N, 1, 576]``, or view-flattenable ``[blocks, block_size, 576]``) with
      4-byte aligned ``data_ptr`` and 4-byte aligned row stride in
      ``[576, 0xFFFFFFFF]``.
    - ``indices`` / ``indices_b``: dense ``[M, K]`` (or ``[M, 1, K]``) with
      ``K <= (1 << 29) - 64``, or 1D CSR ``indices[nnz]`` paired with
      ``indptr[M + 1]``. ``int64`` indices are range-masked against ``[0, N)``
      in ``int64`` before narrowing to ``int32``; negative and out-of-range
      entries are masked out of softmax.
    - ``topk_length`` / ``topk_length_b``: optional 1D length vector of length
      at least ``M``. ``int64`` values are clamped to ``[0, max_k]`` before
      narrowing to ``int32``.
    - ``q_scale``: optional 1-element device FP32 tensor applied only when
      ``q.dtype == torch.float8_e4m3fn`` and ignored for ``bfloat16`` queries
      (which are dynamically quantized per head inside the kernel).
    - ``kv_scale`` / ``kv_scale_b``: optional per-bank 1-element device FP32
      decoding scales.
    - ``valid_rows``: optional 1D mask of length at least ``M`` (bool or integer
      dtype); ``False``/``0`` rows emit exact ``0.0`` and ``-inf``.
    - ``out``: optional pre-allocated ``bfloat16`` ``[M, H, 512]`` output
      (16-byte aligned, non-overlapping). ``lse_out``: optional ``float32``
      ``[M, H]`` natural-log LSE output (requires ``return_lse=True``).

    Host-validated vs device-side preconditions:
    - Host checks shapes, dtypes, alignment, head-stride byte spans, dense
      ``K <= (1 << 29) - 64``, ``|softmax_scale| * log2(e) <= fp32.max``,
      non-aliasing (including FakeTensor/AOT tracing), and ``gfx1250`` target.
    - CSR ``indptr`` contents are device-side and **not** synchronized to the
      host: callers must guarantee ``0 <= indptr[r] <= indptr[r + 1] <= nnz`` and
      ``indptr[r + 1] - indptr[r] <= (1 << 29) - 64`` for every row ``r``.

    HIPGraph note:
    - Warm up each shape/specialization eagerly before HIPGraph capture so JIT
      compilation does not execute during capture.

    Empty or invalid rows write exact ``0.0`` to ``out`` and ``-inf`` to the
    natural-log FP32 ``lse`` ``[M, H]``.
    """
    sm_scale = _validate_softmax_scale("softmax_scale", softmax_scale)
    if kv_format not in _SUPPORTED_KV_FORMATS:
        raise ValueError(
            f"unsupported kv_format={kv_format!r}, expected one of {_SUPPORTED_KV_FORMATS}"
        )
    if (kv_b is None) != (indices_b is None):
        raise ValueError("kv_b and indices_b must be provided together")
    if kv_b is None and (
        kv_format_b is not None
        or indptr_b is not None
        or topk_length_b is not None
        or kv_scale_b is not None
    ):
        raise ValueError("bank-B arguments require kv_b and indices_b")
    if kv_b is not None:
        fmt_b = kv_format if kv_format_b is None else kv_format_b
        if fmt_b not in _SUPPORTED_KV_FORMATS:
            raise ValueError(
                f"unsupported kv_format_b={fmt_b!r}, expected one of {_SUPPORTED_KV_FORMATS}"
            )

    _require_plain_tensor("q", q)
    if q.ndim != 3:
        raise ValueError(f"expected 3D q tensor, got {list(q.shape)}")
    if not q.is_cuda:
        raise ValueError(f"q must be a CUDA/ROCm tensor, got {q.device}")
    M, H, q_dim = q.shape
    if not (0 <= M <= _MAX_I32):
        raise ValueError(f"M: expected 0 <= M <= {_MAX_I32}, got {M}")
    if H <= 0 or (H % _HEADS_PER_GROUP) != 0 or H > _MAX_Q_HEADS:
        raise ValueError(
            f"expected H positive multiple of {_HEADS_PER_GROUP} and <= {_MAX_Q_HEADS}, "
            f"got {H}"
        )
    if q.dtype not in _Q_DTYPES:
        raise ValueError(f"q must be bfloat16 or float8_e4m3fn, got {q.dtype}")

    if q_rope is None:
        if q_dim != _KV_DIM:
            raise ValueError(
                f"expected concatenated q=[M, H, {_KV_DIM}] when q_rope is None, got {list(q.shape)}"
            )
        q_nope = q[..., :_NOPE_DIM]
        q_rope_view = q[..., _NOPE_DIM:]
    else:
        _require_plain_tensor("q_rope", q_rope)
        if q_dim != _NOPE_DIM:
            raise ValueError(
                f"expected split q=[M, H, {_NOPE_DIM}] when q_rope is given, got {list(q.shape)}"
            )
        if q_rope.ndim != 3 or tuple(q_rope.shape) != (M, H, _ROPE_DIM):
            raise ValueError(
                f"expected q_rope=[{M}, {H}, {_ROPE_DIM}], got {list(q_rope.shape)}"
            )
        if q_rope.dtype != q.dtype or q_rope.device != q.device:
            raise ValueError(
                f"q_rope dtype/device mismatch: {q_rope.dtype}/{q_rope.device} vs {q.dtype}/{q.device}"
            )
        q_nope = q
        q_rope_view = q_rope

    M, H, device = _validate_q_pair(q_nope, q_rope_view, check_plain=False)

    kv_2d = _as_kv_2d("kv", kv, device, allow_empty=(M == 0))
    kv_rows_a = kv_2d.shape[0]
    if indptr is not None:
        idx_a = _validate_indices("indices", indices, True, M, kv_rows_a, device)
        indptr_a = _validate_i32_1d(
            "indptr", indptr, M + 1, device, max_val=idx_a.numel()
        )
        max_tl_a = _MAX_TOPK
    else:
        indptr_a = None
        idx_a = _validate_indices("indices", indices, False, M, kv_rows_a, device)
        max_tl_a = idx_a.shape[1]
    tl_a = _validate_i32_1d("topk_length", topk_length, M, device, max_val=max_tl_a)

    q_is_fp8 = q.dtype == torch.float8_e4m3fn
    q_scale_v = _validate_scale("q_scale", q_scale, device, materialize=q_is_fp8)
    kv_scale_a = _validate_scale("kv_scale", kv_scale, device)

    if kv_b is not None:
        kv_b_2d = _as_kv_2d("kv_b", kv_b, device, allow_empty=(M == 0))
        kv_rows_b = kv_b_2d.shape[0]
        if indptr_b is not None:
            idx_b = _validate_indices(
                "indices_b", indices_b, True, M, kv_rows_b, device
            )
            indptr_b_v = _validate_i32_1d(
                "indptr_b", indptr_b, M + 1, device, max_val=idx_b.numel()
            )
            max_tl_b = _MAX_TOPK
        else:
            indptr_b_v = None
            idx_b = _validate_indices(
                "indices_b", indices_b, False, M, kv_rows_b, device
            )
            max_tl_b = idx_b.shape[1]
        tl_b = _validate_i32_1d(
            "topk_length_b", topk_length_b, M, device, max_val=max_tl_b
        )
        kv_scale_b_v = _validate_scale("kv_scale_b", kv_scale_b, device)
    else:
        kv_b_2d = None
        indptr_b_v = None
        idx_b = None
        tl_b = None
        kv_scale_b_v = None

    vr = _validate_valid_rows(valid_rows, M, device)
    out = _validate_out(out, M, H, device)

    if lse_out is not None and not return_lse:
        raise ValueError("supplying lse_out requires return_lse=True")
    lse_out = _validate_lse_out(lse_out, M, H, device) if return_lse else None

    if not torch.compiler.is_compiling():
        _check_no_storage_overlap(
            [("out", out), ("lse_out", lse_out)],
            [
                ("q", q),
                ("q_rope", q_rope),
                ("kv", kv),
                ("indices", indices),
                ("indptr", indptr),
                ("topk_length", topk_length),
                ("q_scale", q_scale),
                ("kv_scale", kv_scale),
                ("kv_b", kv_b),
                ("indices_b", indices_b),
                ("indptr_b", indptr_b),
                ("topk_length_b", topk_length_b),
                ("kv_scale_b", kv_scale_b),
                ("valid_rows", valid_rows),
            ],
        )

    if torch.compiler.is_compiling() or _is_fake_tensor(q):
        torch.ops.aiter.mla_prefill_sparse_fp8_out(
            q_nope,
            q_rope_view,
            kv_2d,
            idx_a,
            out,
            lse_out,
            sm_scale,
            indptr_a,
            tl_a,
            q_scale_v,
            kv_scale_a,
            kv_b_2d,
            idx_b,
            indptr_b_v,
            tl_b,
            kv_scale_b_v,
            vr,
        )
        return out, lse_out

    arch = _safe_get_gfx_runtime()
    if arch != "gfx1250":
        raise NotImplementedError(
            "mla_prefill_sparse_fp8 requires non-strict gfx1250 "
            f"(plain FP8 K128 WMMA), got {arch or 'unknown'}"
        )
    if M == 0:
        return out, lse_out

    from aiter.ops.flydsl.mla_kernels import _launch_mla_prefill_sparse_fp8_validated

    _launch_mla_prefill_sparse_fp8_validated(
        q_nope,
        q_rope_view,
        kv_2d,
        idx_a,
        out,
        lse_out,
        sm_scale,
        device,
        M,
        H,
        indptr_a=indptr_a,
        tl_a=tl_a,
        q_scale=q_scale_v,
        kv_scale_a=kv_scale_a,
        kv_b_2d=kv_b_2d,
        idx_b=idx_b,
        indptr_b=indptr_b_v,
        tl_b=tl_b,
        kv_scale_b=kv_scale_b_v,
        vr=vr,
    )
    return out, lse_out
