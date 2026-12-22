# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 split-KV partials for DSv4.1 MXFP8 sparse attention.

The low-level op writes ``(part_acc, part_ml)`` for an external split combine
and sink. It runs any valid ``T >= 0`` on gfx942. The 80-CU (MI308X) gate and
the 6-token default live in the support and policy helpers, so a bench can
still time the 1-to-80 token range, including the 5-token crossover.
"""

import contextlib
import functools
import math
import os

import torch

from ..jit.core import compile_ops
from ..jit.utils.build_targets import torch_processor_count_to_cu
from ..jit.utils.chip_info import (
    get_cu_num,
    get_gfx_runtime,
    get_gfx_runtime_for_device,
)

_MD = "module_mla_sparse_v41_fp8kv_gfx942"
_D = 512
_GROUPS = _D // 32
_MAX_HEADS = 16
_HIP_CU_COUNT = 80
_HIP_SPLITS = (20, 10, 5, 3, 2)
_ENV = "AITER_MLA_SPARSE_V41_FP8KV_GFX942"


def _optional_dtype(name: str):
    return getattr(torch, name, None)


_DATA_DTYPES = {torch.uint8}
_SCALE_DTYPES = {torch.uint8}
_fnuz = _optional_dtype("float8_e4m3fnuz")
if _fnuz is not None:
    _DATA_DTYPES.add(_fnuz)
_e8m0 = _optional_dtype("float8_e8m0fnu")
if _e8m0 is not None:
    _SCALE_DTYPES.add(_e8m0)


def mla_sparse_v41_fp8kv_gfx942_num_splits(
    tokens: int, avg_keys: float, *, cu_count: int = _HIP_CU_COUNT
) -> int:
    """Split count for an 80-CU-style grid: two (token, split) pairs per CU.

    ``tokens == 0`` is one split. A result of 1 means the call should not take
    this kernel. ``cu_count`` scales the pair budget (default 80, the MI308X).
    """
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"tokens must be an int >= 0, got {tokens!r}")
    if isinstance(cu_count, bool) or not isinstance(cu_count, int) or cu_count <= 0:
        raise ValueError(f"cu_count must be an int > 0, got {cu_count!r}")
    if tokens == 0:
        return 1
    if (
        isinstance(avg_keys, bool)
        or not isinstance(avg_keys, (int, float))
        or not math.isfinite(float(avg_keys))
        or avg_keys < 0
    ):
        raise ValueError(f"avg_keys must be a finite float >= 0, got {avg_keys!r}")
    pairs = 2 * cu_count
    cap = max(1, int(avg_keys // 32))
    return next((s for s in _HIP_SPLITS if tokens * s <= pairs and s <= cap), 1)


def _device_index(device) -> int | None:
    if isinstance(device, int):
        return device
    dev = device if isinstance(device, torch.device) else torch.device(device)
    return dev.index


@functools.cache
def _gfx_for_index(device_index: int) -> str:
    return get_gfx_runtime_for_device(device_index)


def _live_arch(device) -> str:
    if device is None:
        return get_gfx_runtime()
    index = _device_index(device)
    if index is None:
        return get_gfx_runtime_for_device(device)
    return _gfx_for_index(index)


def _cu_cap() -> str:
    return os.environ.get("CU_NUM", "0") or "0"


@functools.cache
def _cus_for_index(device_index: int, cu_cap: str) -> int:
    props = torch.cuda.get_device_properties(device_index)
    physical = torch_processor_count_to_cu(
        props.gcnArchName, props.multi_processor_count
    )
    cap = int(cu_cap)
    return min(cap, physical) if cap > 0 else physical


def _live_cus(device) -> int:
    if device is None:
        return get_cu_num()
    index = _device_index(device)
    if index is None:
        index = torch.cuda.current_device()
    return _cus_for_index(index, _cu_cap())


def mla_sparse_v41_fp8kv_gfx942_supported(
    tokens: int,
    heads: int,
    head_dim: int = _D,
    *,
    device: torch.device | int | None = None,
    arch: str | None = None,
    cu_count: int | None = None,
    min_tokens: int = 6,
) -> bool:
    """True on an 80-CU gfx942 once ``tokens`` reaches ``min_tokens`` (default 6)."""
    if os.environ.get(_ENV, "1") == "0":
        return False
    if head_dim != _D or not 1 <= heads <= _MAX_HEADS or tokens < min_tokens:
        return False
    if arch is None:
        if torch.version.hip is None or not torch.cuda.is_available():
            return False
        arch = _live_arch(device)
    if cu_count is None:
        cu_count = _live_cus(device)
    return arch == "gfx942" and cu_count == _HIP_CU_COUNT


def _aligned(tensor: torch.Tensor, align: int) -> bool:
    return tensor.numel() == 0 or tensor.data_ptr() % align == 0


def _plane_ok(data: torch.Tensor, scale: torch.Tensor, query: torch.Tensor) -> bool:
    if data.device != query.device or scale.device != query.device:
        return False
    if data.dim() != 2 or scale.dim() != 2:
        return False
    if data.shape[-1] != _D or scale.shape[-1] != _GROUPS:
        return False
    if data.shape[0] != scale.shape[0]:
        return False
    if data.dtype not in _DATA_DTYPES or scale.dtype not in _SCALE_DTYPES:
        return False
    if data.stride(-1) != 1 or scale.stride(-1) != 1:
        return False
    if data.stride(-2) != data.shape[-1] or scale.stride(-2) != scale.shape[-1]:
        return False
    return data.data_ptr() % 16 == 0 and scale.data_ptr() % 16 == 0


def _csr_ok(tensor: torch.Tensor, query: torch.Tensor, length: int | None) -> bool:
    if tensor.device != query.device or tensor.dim() != 1:
        return False
    if tensor.dtype != torch.int32 or not tensor.is_contiguous():
        return False
    if length is not None and tensor.shape[0] != length:
        return False
    return _aligned(tensor, 4)


def _jit_launcher_loaded() -> bool:
    from ..jit import core as jit_core

    return _MD in jit_core.__mds


def _query_on_capturing_stream(query) -> bool:
    return bool(
        torch.cuda.is_available()
        and query.is_cuda
        and torch.cuda.is_current_stream_capturing()
    )


def _query_is_cuda(query) -> bool:
    device = getattr(query, "device", None)
    return device is not None and device.type == "cuda"


def _cuda_is_available() -> bool:
    return torch.cuda.is_available()


def mla_sparse_v41_fp8kv_gfx942_applies(
    query,
    prefix_data,
    prefix_scale,
    kv_indices_prefix,
    kv_indptr_prefix,
    extend_data,
    extend_scale,
    kv_indices_extend,
    kv_indptr_extend,
    *,
    num_splits: int | None = None,
    min_tokens: int = 6,
    arch: str | None = None,
    cu_count: int | None = None,
) -> bool:
    """Fast dispatch predicate. A capturing stream with an unloaded JIT returns False.

    CSR lists are not bounds-checked. Each indptr is length ``T + 1``; the
    caller keeps it monotonic and keeps every index inside its plane or ``-1``.
    """
    if not _query_is_cuda(query):
        return False
    if query.dim() != 3 or query.dtype != torch.bfloat16 or query.stride(-1) != 1:
        return False
    if query.stride(0) % 8 or query.stride(1) % 8 or query.data_ptr() % 16:
        return False
    tokens, heads, dim = query.shape
    if not mla_sparse_v41_fp8kv_gfx942_supported(
        tokens,
        heads,
        dim,
        device=query.device if arch is None else None,
        arch=arch,
        cu_count=cu_count,
        min_tokens=min_tokens,
    ):
        return False
    if num_splits is None:
        if tokens <= 0:
            return False
        avg_keys = (kv_indices_prefix.numel() + kv_indices_extend.numel()) / tokens
        if mla_sparse_v41_fp8kv_gfx942_num_splits(tokens, avg_keys) <= 1:
            return False
    elif num_splits <= 1:
        return False
    if not _plane_ok(prefix_data, prefix_scale, query) or not _plane_ok(
        extend_data, extend_scale, query
    ):
        return False
    lists = (
        kv_indices_prefix,
        kv_indptr_prefix,
        kv_indices_extend,
        kv_indptr_extend,
    )
    if any(not _csr_ok(tensor, query, None) for tensor in lists):
        return False
    if (
        kv_indptr_prefix.shape[0] != tokens + 1
        or kv_indptr_extend.shape[0] != tokens + 1
    ):
        return False
    return not _query_on_capturing_stream(query) or _jit_launcher_loaded()


def _warmup_device(device) -> torch.device:
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        return torch.device("cuda", device)
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"warm_up device must be CUDA, got {dev}")
    if dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _warmup_args(device: torch.device):
    query = torch.empty(0, 1, _D, dtype=torch.bfloat16, device=device)
    data = torch.empty(0, _D, dtype=torch.uint8, device=device)
    scale = torch.empty(0, _GROUPS, dtype=torch.uint8, device=device)
    indices = torch.empty(0, dtype=torch.int32, device=device)
    indptr = torch.zeros(1, dtype=torch.int32, device=device)
    part_acc = torch.empty(0, _D, dtype=torch.float32, device=device)
    part_ml = torch.empty(0, 2, dtype=torch.float32, device=device)
    return (
        query,
        data,
        scale,
        indices,
        indptr,
        data,
        scale,
        indices,
        indptr,
        part_acc,
        part_ml,
        1.0,
        1,
    )


def warm_up_mla_sparse_v41_fp8kv_gfx942(device=None) -> None:
    """Build and load the module by running a valid ``T == 0`` launch.

    The host checks fill the warp-size and gfx942 caches, then return before
    any kernel is queued. Without a GPU the real launcher raises
    ``RuntimeError``. A replaced launcher is called with ``T == 0`` CPU tensors.
    On a non-gfx942 GPU this builds and then raises ``RuntimeError`` from the
    C++ arch check, so gate with ``mla_sparse_v41_fp8kv_gfx942_supported`` first.
    """
    launcher = _mla_sparse_v41_fp8kv_split_partials_gfx942_jit
    mocked = not hasattr(launcher, "__wrapped__")
    if not _cuda_is_available():
        if not mocked or device is not None:
            raise RuntimeError(
                "warm_up_mla_sparse_v41_fp8kv_gfx942 needs a CUDA device"
            )
        launcher(*_warmup_args(torch.device("cpu")))
        return
    dev = _warmup_device(device)
    with torch.cuda.device(dev):
        launcher(*_warmup_args(dev))


def _require_tensor(value, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a tensor")  # noqa: TRY004
    return value


def _check_query(query: torch.Tensor) -> tuple[int, int, int]:
    if query.dim() != 3 or query.dtype != torch.bfloat16:
        raise ValueError("query must be BF16 with shape [T, H, 512]")
    tokens, heads, dim = (int(v) for v in query.shape)
    if dim != _D or not 1 <= heads <= _MAX_HEADS or tokens < 0:
        raise ValueError("query must have T >= 0, 1 <= H <= 16 and D == 512")
    if query.stride(-1) != 1:
        raise ValueError("query dim stride must be 1")
    if query.stride(0) < 0 or query.stride(0) % 8:
        raise ValueError("query token stride must be a non-negative multiple of 8")
    if query.stride(1) < 0 or query.stride(1) % 8:
        raise ValueError("query head stride must be a non-negative multiple of 8")
    if not _aligned(query, 16):
        raise ValueError("query must be 16-byte aligned")
    return tokens, heads, dim


def _check_plane(
    data: torch.Tensor, scale: torch.Tensor, query: torch.Tensor, name: str
) -> None:
    if data.device != query.device or scale.device != query.device:
        raise ValueError(f"{name} planes must be on the query device")
    if data.dim() != 2 or data.shape[-1] != _D:
        raise ValueError(f"{name} data must have shape [rows, 512]")
    if (
        scale.dim() != 2
        or scale.shape[-1] != _GROUPS
        or scale.shape[0] != data.shape[0]
    ):
        raise ValueError(
            f"{name} scale must have shape [rows, 16] matching the data plane"
        )
    if data.dtype not in _DATA_DTYPES:
        raise ValueError(f"{name} data must be uint8 or float8_e4m3fnuz")
    if scale.dtype not in _SCALE_DTYPES:
        raise ValueError(f"{name} scale must be uint8 or float8_e8m0fnu")
    if data.stride(-1) != 1 or scale.stride(-1) != 1:
        raise ValueError(f"{name} planes must have a unit last stride")
    if data.shape[0] > 0 and data.stride(-2) != data.shape[-1]:
        raise ValueError(f"{name} data must be contiguous")
    if scale.shape[0] > 0 and scale.stride(-2) != scale.shape[-1]:
        raise ValueError(f"{name} scale must be contiguous")
    if not _aligned(data, 16) or not _aligned(scale, 16):
        raise ValueError(f"{name} planes must be 16-byte aligned")


def _check_csr(
    tensor: torch.Tensor, query: torch.Tensor, name: str, length: int | None
) -> None:
    if (
        tensor.device != query.device
        or tensor.dim() != 1
        or tensor.dtype != torch.int32
    ):
        raise ValueError(f"{name} must be a 1-D int32 tensor on the query device")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if length is not None and tensor.shape[0] != length:
        raise ValueError(f"{name} must have length {length}")
    if not _aligned(tensor, 4):
        raise ValueError(f"{name} must be 4-byte aligned")


def _check_partial(
    tensor: torch.Tensor,
    query: torch.Tensor,
    tokens: int,
    splits: int,
    heads: int,
    last: int,
    align: int,
    name: str,
) -> None:
    if tensor.dtype != torch.float32 or tensor.device != query.device:
        raise ValueError(f"{name} must be fp32 on the query device")
    flat = (tokens * splits * heads, last)
    ranked = (tokens, splits, heads, last)
    if tensor.shape != flat and tensor.shape != ranked:
        raise ValueError(f"{name} must have shape {flat} or {ranked}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if not _aligned(tensor, align):
        raise ValueError(f"{name} must be {align}-byte aligned")


def _launch_device(device: torch.device):
    if device.type == "cuda":
        return torch.cuda.device(device)
    return contextlib.nullcontext()


@compile_ops(
    "module_mla_sparse_v41_fp8kv_gfx942",
    fc_name="mla_sparse_v41_fp8kv_split_partials_gfx942",
    develop=True,
    mutates_args=["part_acc", "part_ml"],
)
def _mla_sparse_v41_fp8kv_split_partials_gfx942_jit(
    query: torch.Tensor,
    prefix_data: torch.Tensor,
    prefix_scale: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    extend_data: torch.Tensor,
    extend_scale: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    part_acc: torch.Tensor,
    part_ml: torch.Tensor,
    softmax_scale: float,
    num_splits: int,
) -> None:
    return None


def mla_sparse_v41_fp8kv_split_partials_gfx942(
    query,
    prefix_data,
    prefix_scale,
    kv_indices_prefix,
    kv_indptr_prefix,
    extend_data,
    extend_scale,
    kv_indices_extend,
    kv_indptr_extend,
    softmax_scale: float,
    num_splits: int,
    part_acc: torch.Tensor | None = None,
    part_ml: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill split partials ``(part_acc, part_ml)`` on ``query.device``.

    Omitted outputs are allocated as ``[T * num_splits * H, 512]`` and
    ``[T * num_splits * H, 2]`` fp32. ``T == 0`` returns without a launch.

    CSR lists are not bounds-checked. Each indptr is length ``T + 1``; the
    caller keeps it monotonic and keeps every index inside its plane or ``-1``.
    """
    query = _require_tensor(query, "query")
    if not _query_is_cuda(query):
        raise ValueError("query must be a CUDA tensor")
    tokens, heads, _ = _check_query(query)
    if (
        isinstance(num_splits, bool)
        or not isinstance(num_splits, int)
        or num_splits < 1
    ):
        raise ValueError(f"num_splits must be an int >= 1, got {num_splits!r}")
    try:
        scale = float(softmax_scale)
    except (TypeError, ValueError) as exc:
        raise ValueError("softmax_scale must be a finite float") from exc
    if not math.isfinite(scale):
        raise ValueError("softmax_scale must be finite")
    if tokens > 0 and tokens > (2**31 - 1) // num_splits:
        raise ValueError("T * num_splits overflows int32")
    _check_plane(
        _require_tensor(prefix_data, "prefix_data"),
        _require_tensor(prefix_scale, "prefix_scale"),
        query,
        "prefix",
    )
    _check_plane(
        _require_tensor(extend_data, "extend_data"),
        _require_tensor(extend_scale, "extend_scale"),
        query,
        "extend",
    )
    indptr_len = tokens + 1
    _check_csr(
        _require_tensor(kv_indices_prefix, "kv_indices_prefix"),
        query,
        "kv_indices_prefix",
        None,
    )
    _check_csr(
        _require_tensor(kv_indices_extend, "kv_indices_extend"),
        query,
        "kv_indices_extend",
        None,
    )
    _check_csr(
        _require_tensor(kv_indptr_prefix, "kv_indptr_prefix"),
        query,
        "kv_indptr_prefix",
        indptr_len,
    )
    _check_csr(
        _require_tensor(kv_indptr_extend, "kv_indptr_extend"),
        query,
        "kv_indptr_extend",
        indptr_len,
    )
    rows = tokens * num_splits * heads
    if part_acc is None:
        part_acc = torch.empty((rows, _D), dtype=torch.float32, device=query.device)
    else:
        _check_partial(
            _require_tensor(part_acc, "part_acc"),
            query,
            tokens,
            num_splits,
            heads,
            _D,
            16,
            "part_acc",
        )
    if part_ml is None:
        part_ml = torch.empty((rows, 2), dtype=torch.float32, device=query.device)
    else:
        _check_partial(
            _require_tensor(part_ml, "part_ml"),
            query,
            tokens,
            num_splits,
            heads,
            2,
            4,
            "part_ml",
        )
    if tokens == 0:
        return part_acc, part_ml
    with _launch_device(query.device):
        _mla_sparse_v41_fp8kv_split_partials_gfx942_jit(
            query,
            prefix_data,
            prefix_scale,
            kv_indices_prefix,
            kv_indptr_prefix,
            extend_data,
            extend_scale,
            kv_indices_extend,
            kv_indptr_extend,
            part_acc,
            part_ml,
            scale,
            num_splits,
        )
    return part_acc, part_ml


__all__ = [
    "mla_sparse_v41_fp8kv_gfx942_applies",
    "mla_sparse_v41_fp8kv_gfx942_num_splits",
    "mla_sparse_v41_fp8kv_gfx942_supported",
    "mla_sparse_v41_fp8kv_split_partials_gfx942",
    "warm_up_mla_sparse_v41_fp8kv_gfx942",
]
