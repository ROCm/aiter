# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native gfx1250 Split-K sparse MLA decode for the fp8_ds_mla cache."""

import ctypes
import functools
import itertools
import math
import threading

import torch
from flydsl.runtime.device import get_rocm_arch
from flydsl.utils import env
from torch._subclasses.fake_tensor import FakeTensor

from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime_for_device

from .kernels.kernels_common import LOG2E
from .kernels.sparse_mla_decode_fp8ds_gfx1250 import (
    BLOCK_N,
    HEAD_COUNTS,
    KV_LORA_RANK,
    QK_ROPE_HEAD_DIM,
    RECORD_BYTES,
    build_sparse_mla_decode_fp8ds_module,
    build_sparse_mla_decode_reduce_module,
)
from .kernels.tensor_shim import _run_compiled, ptr_arg

_ARCHS = ("gfx1250", "gfx1250-strict")
_HEAD_GROUPED_COUNTS = (64, 96, 128)
_REDUCE_VARIANTS = ("fast", "fast_small", "general")
_INDEX_DTYPES = (torch.int32, torch.int64)
_D_QK = KV_LORA_RANK + QK_ROPE_HEAD_DIM
_MAX_NUM_SPLITS = 1024
_MAX_DENSE_TOPK = 65536
# Leave room for signed i64 tile-cursor arithmetic and tail round-up.
_MAX_INDEX_ELEMS = 1 << 62
_COMPILE_LOCK = threading.Lock()
_LAUNCHER_CACHE = {}
_REDUCE_CACHE = {}


@functools.cache
def _device_arch(device_index: int) -> str:
    return get_gfx_runtime_for_device(device_index)


def _compiler_target_for_arch(arch: str) -> str | None:
    if arch not in _ARCHS:
        return None
    try:
        target = get_rocm_arch()
    except RuntimeError:
        return None
    return target if target.split(":", 1)[0].lower() == arch else None


def _get_launcher(
    target, strict, device, heads, mode, has_invalid, split_k, return_lse, widths
):
    # A compiled launcher belongs to the compiler target and device that compiled it.
    return build_sparse_mla_decode_fp8ds_module(
        heads, mode, has_invalid, split_k, return_lse, widths=widths, strict=strict
    )


def _get_reduce(target, device, return_lse, variant):
    return build_sparse_mla_decode_reduce_module(return_lse, variant)


def _is_compiled(exe, specialization_key=None):
    if env.compile.compile_only:
        return False
    if specialization_key is None:
        return getattr(exe, "_cf", None) is not None
    compiled = getattr(exe, "_cf_by_specialization", None)
    return compiled is not None and compiled.get(specialization_key) is not None


def _run_cached(cache, key, build, *args, specialization_key=None):
    exe = cache.get(key)
    if _is_compiled(exe, specialization_key):
        _run_compiled(exe, *args, specialization_key=specialization_key)
        return
    with _COMPILE_LOCK:
        exe = cache.get(key)
        if exe is None:
            exe = cache[key] = build(*key)
        _run_compiled(exe, *args, specialization_key=specialization_key)


def _is_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _valid_splits(splits):
    return type(splits) is int and 1 <= splits <= _MAX_NUM_SPLITS


def _workspace(q, splits):
    needed = q.shape[0] * splits * q.shape[1]
    return (
        torch.empty((needed, KV_LORA_RANK), dtype=torch.float32, device=q.device),
        torch.empty((needed, 2), dtype=torch.float32, device=q.device),
    )


def _is_real_tensor(x):
    return torch.is_tensor(x) and not isinstance(x, FakeTensor)


def _is_cache(kv, device):
    if not (
        _is_real_tensor(kv)
        and kv.layout == torch.strided
        and not kv.is_neg()
        and not kv.is_conj()
        and kv.device == device
        and kv.element_size() == 1
    ):
        return False
    if kv.ndim not in (2, 3, 4) or kv.shape[-1] != RECORD_BYTES:
        return False
    if kv.stride(-1) != 1 or kv.data_ptr() % 16:
        return False
    pitch = RECORD_BYTES
    for dim in range(kv.ndim - 2, -1, -1):
        if kv.size(dim) > 1 and kv.stride(dim) != pitch:
            return False
        pitch *= kv.size(dim)
    return True


def _is_index(x, device, ndim):
    return (
        _is_real_tensor(x)
        and x.layout == torch.strided
        and not x.is_neg()
        and not x.is_conj()
        and x.device == device
        and x.ndim == ndim
        and x.dtype in _INDEX_DTYPES
        and x.data_ptr() % x.element_size() == 0
    )


def _is_head_view(x):
    return x.stride(2) == 1 and not (
        x.stride(0) % 2 or x.stride(1) % 2 or x.data_ptr() % 4
    )


def _is_nonoverlapping_out_view(x, tokens, heads):
    if not _is_head_view(x):
        return False
    if tokens == 0:
        return True
    dims = [
        (d, s)
        for d, s in (
            (tokens, x.stride(0)),
            (heads, x.stride(1)),
            (x.shape[2], x.stride(2)),
        )
        if d > 1
    ]
    if any(s <= 0 for _, s in dims):
        return False
    span = 1
    for size, stride in sorted(dims, key=lambda dim: dim[1]):
        if stride < span:
            return False
        span += (size - 1) * stride
    return True


def _byte_span(t, shape, period=None):
    if 0 in shape:
        return None
    lo = hi = t.data_ptr()
    elem_size = t.element_size()
    for size, stride in zip(shape, t.stride()):
        byte_stride = stride * elem_size
        if size <= 1 or (period is not None and byte_stride % period == 0):
            continue
        offset = (size - 1) * byte_stride
        lo += min(0, offset)
        hi += max(0, offset)
    return lo, hi + elem_size


def _overlaps(a, b, a_shape=None, b_shape=None):
    if a.device != b.device:
        return False
    a_shape = a.shape if a_shape is None else a_shape
    b_shape = b.shape if b_shape is None else b_shape
    a_span, b_span = _byte_span(a, a_shape), _byte_span(b, b_shape)
    if (
        a_span is None
        or b_span is None
        or a_span[0] >= b_span[1]
        or b_span[0] >= a_span[1]
    ):
        return False
    periods = {
        stride * t.element_size()
        for t, shape in ((a, a_shape), (b, b_shape))
        for size, stride in zip(shape, t.stride())
        if size > 1 and stride > 0
    }
    for period in periods:
        # Strides divisible by the common period vanish in residue space.
        a_lo, a_hi = _byte_span(a, a_shape, period)
        b_lo, b_hi = _byte_span(b, b_shape, period)
        w_a, w_b = a_hi - a_lo, b_hi - b_lo
        if w_a + w_b > period:
            continue
        d = (b_lo - a_lo) % period
        if w_a <= d and d + w_b <= period:
            return False
    return True


def flydsl_sparse_mla_decode_fp8ds_supported(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indptr: torch.Tensor | None = None,
    kv_indices: torch.Tensor | None = None,
    softmax_scale: float = _D_QK**-0.5,
    *,
    indices: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    expected_topk: int | None = None,
    num_splits: int | None = None,
    has_invalid: bool = True,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
) -> bool:
    """Check architecture, shapes and layouts without reading device contents.

    Q and out must be bf16 and 4-byte aligned, with unit inner and even
    token/head strides. KV is a flat view of contiguous 656-byte records with
    a 16-byte-aligned base. Index tensors are int32 or int64 on Q's device.
    See the decode entrypoint for the CSR and dense index-value contracts.
    """
    return (
        _unsupported_reason(
            q,
            kv_buffer,
            kv_indptr,
            kv_indices,
            softmax_scale,
            indices=indices,
            topk_length=topk_length,
            expected_topk=expected_topk,
            num_splits=num_splits,
            has_invalid=has_invalid,
            out=out,
            return_lse=return_lse,
        )
        is None
    )


def _unsupported_reason(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indptr: torch.Tensor | None,
    kv_indices: torch.Tensor | None,
    softmax_scale: float,
    *,
    indices: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    expected_topk: int | None,
    num_splits: int | None,
    has_invalid: bool,
    out: torch.Tensor | None,
    return_lse: bool,
) -> str | None:
    if type(has_invalid) is not bool or type(return_lse) is not bool:
        return "has_invalid and return_lse must be bool"
    if expected_topk is not None and (
        type(expected_topk) is not int or expected_topk < 1
    ):
        return "expected_topk must be a positive integer"
    if not _is_real_tensor(q):
        return "q must be a real CUDA tensor (FakeTensor is not supported)"
    if not q.is_cuda:
        return "q must be on a CUDA device"
    if q.dtype != torch.bfloat16:
        return "q must have dtype bfloat16"
    if q.ndim != 3 or q.shape[1] not in HEAD_COUNTS or q.shape[2] != _D_QK:
        return f"q must have shape [T, H, {_D_QK}] with H in {HEAD_COUNTS}"
    tokens, heads, _ = q.shape
    threads = 128 if heads <= 16 else (heads // 16) * 32
    if tokens >= (1 << 32) // max(128, threads):
        return "q has too many tokens for the producer grid"
    if q.layout != torch.strided or q.is_neg() or q.is_conj() or not _is_head_view(q):
        return "q must be a strided, 4-byte-aligned view with even outer strides and unit inner stride"
    arch = _device_arch(q.get_device())
    if _compiler_target_for_arch(arch) is None:
        return f"q device architecture {arch} is unsupported or does not match the FlyDSL compiler target"
    if not _is_cache(kv_buffer, q.device):
        return "kv_buffer must be a one-byte tensor on q.device with contiguous 656-byte records and 16-byte alignment"
    if not (
        isinstance(softmax_scale, (int, float))
        and not isinstance(softmax_scale, bool)
        and abs(softmax_scale) <= 1e16
        and math.isfinite(ctypes.c_float(float(softmax_scale) * LOG2E).value)
    ):
        return "softmax_scale must be a finite number with magnitude at most 1e16"
    if num_splits is not None and not _valid_splits(num_splits):
        return f"num_splits must be an integer in [1, {_MAX_NUM_SPLITS}]"
    if out is not None and not (
        _is_real_tensor(out)
        and out.layout == torch.strided
        and not out.is_neg()
        and not out.is_conj()
        and out.dtype == q.dtype
        and out.device == q.device
        and out.ndim == 3
        and out.shape[:2] == q.shape[:2]
        and out.shape[2] >= KV_LORA_RANK
        and _is_nonoverlapping_out_view(out, tokens, heads)
    ):
        return "out must be a non-overlapping, 4-byte-aligned bf16 [T, H, >=512] view on q.device with even outer strides and unit inner stride"
    if indices is None:
        if topk_length is not None:
            return "topk_length requires dense indices and cannot be used with CSR"
        if not _is_index(kv_indptr, q.device, 1) or kv_indptr.numel() != tokens + 1:
            return "kv_indptr must be an aligned int32/int64 [T+1] tensor on q.device"
        if not _is_index(kv_indices, q.device, 1):
            return "kv_indices must be an aligned 1D int32/int64 tensor on q.device"
        if kv_indices.numel() > _MAX_INDEX_ELEMS:
            return f"kv_indices must have at most {_MAX_INDEX_ELEMS} elements"
    else:
        if kv_indptr is not None or kv_indices is not None:
            return "dense indices and CSR kv_indptr/kv_indices are mutually exclusive"
        if not _is_index(indices, q.device, 2) or indices.shape[0] != tokens:
            return "indices must be an aligned int32/int64 [T, K] tensor on q.device"
        if indices.shape[1] > _MAX_DENSE_TOPK:
            return f"indices K must be at most {_MAX_DENSE_TOPK}"
        if topk_length is not None and (
            not _is_index(topk_length, q.device, 1) or topk_length.numel() < tokens
        ):
            return "topk_length must be an aligned 1D int32/int64 tensor with at least T entries on q.device"
        if (
            kv_buffer.numel() == 0
            and tokens > 0
            and topk_length is None
            and not has_invalid
            and indices.shape[1] > 0
        ):
            return (
                "kv_buffer cannot be empty when dense indices must contain live slots"
            )
    if out is not None:
        for name, tensor in (
            ("q", q),
            ("kv_buffer", kv_buffer),
            ("kv_indptr", kv_indptr),
            ("kv_indices", kv_indices),
            ("indices", indices),
            ("topk_length", topk_length),
        ):
            if tensor is not None and _overlaps(out, tensor):
                return f"out must not overlap {name}"
    return None


@functools.cache
def _device_cu_num(device_index: int) -> int:
    return get_cu_num_device(device_index)


def auto_num_splits(
    num_tokens: int,
    topk: int,
    cu_num: int,
    *,
    waves_per_cta: int = 4,
    ctas_per_cu: int = 1,
) -> int:
    """Choose splits to minimize wave-quantized tile time plus reduce overhead."""
    if num_tokens <= 0 or topk <= BLOCK_N:
        return 1
    nt = (topk + BLOCK_N - 1) // BLOCK_N
    cap = max(1, cu_num * ctas_per_cu)
    max_s = min(32, nt, max(1, (2 * cap) // num_tokens))
    best_s, best_cost = 1, float("inf")
    w_full = (ctas_per_cu * waves_per_cta + 3) // 4
    for s in range(1, max_s + 1):
        ctas = num_tokens * s
        full_waves, rem = divmod(ctas, cap)
        waves_total = full_waves * w_full
        if rem:
            rem_per_cu = (rem + cu_num - 1) // cu_num
            waves_total += (rem_per_cu * waves_per_cta + 3) // 4
        tiles = (nt + s - 1) // s
        reduce_pen = 1.5 + 0.25 * (ctas / max(1, cu_num)) if s > 1 else 0.0
        cost = waves_total * (tiles + 0.5) + reduce_pen
        if cost < best_cost:
            best_cost, best_s = cost, s
    return best_s


def flydsl_sparse_mla_decode_fp8ds(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indptr: torch.Tensor | None = None,
    kv_indices: torch.Tensor | None = None,
    softmax_scale: float = _D_QK**-0.5,
    *,
    indices: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    expected_topk: int | None = None,
    num_splits: int | None = None,
    has_invalid: bool = True,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode bf16 [T, H, 576] queries over 656 B fp8_ds_mla KV records.

    Provide CSR offsets [T+1] and flat slots, or keyword ``indices`` [T, K]
    and optional ``topk_length`` [T] (only the specified prefix of each row is
    used). Device index contents are not scanned by the host predicate; callers
    must uphold: CSR offsets are nonnegative, nondecreasing, and <=
    ``kv_indices.numel()``; every live slot ID is a signed-int32-range index
    satisfying ``0 <= slot < kv_rows`` (where ``kv_rows = kv_buffer.numel() // 656``);
    ``-1`` holes appear only when ``has_invalid`` is true; an empty KV cache
    (``kv_rows == 0``) is valid only when no live slot is referenced. KV holds
    512 OCP E4M3 bytes, four f32 power-of-two scales and 64 bf16 RoPE values
    per record (contents are trusted, not inspected on host). Each 128-element
    Q latent block uses dual OCP E4M3 quantization (hi + lo / 32) scaled to the
    block amax. Require |softmax_scale| <= 1e16 and, if set, positive integer
    ``expected_topk``. To keep FP32 online-softmax denominator/numerator and
    split-K reduction drift within tolerance, ``num_splits`` must be in
    [1, 1024] when supplied and dense ``K <= 65536``. For CSR, callers must
    ensure ``kv_indptr[t + 1] - kv_indptr[t] <= 65536`` for each row.
    Assumes inference-range Q/K/V and ``softmax_scale`` so both base-2 softmax
    logits (``score * LOG2E``) and unnormalized per-split FP32 numerator sums
    stay finite before normalization (extreme scores near FLT_MAX / LOG2E or
    extreme V near 2**121 across many equal-weight keys can overflow FP32).

    Returns (out, lse); out is bf16 [T, H, 512] (or the supplied non-overlapping
    destination, which must not overlap inputs; only the first 512 columns
    are written). LSE is optional fp32 [T, H], in natural log units. Empty rows give zero and -inf.
    Eager execution and HIPGraph capture only (no torch.compile or FakeTensor).
    Warm the requested specialization before graph capture.
    """
    reason = _unsupported_reason(
        q,
        kv_buffer,
        kv_indptr,
        kv_indices,
        softmax_scale,
        indices=indices,
        topk_length=topk_length,
        expected_topk=expected_topk,
        num_splits=num_splits,
        has_invalid=has_invalid,
        out=out,
        return_lse=return_lse,
    )
    if reason is not None:
        raise ValueError(f"unsupported flydsl_sparse_mla_decode_fp8ds call: {reason}")
    tokens, heads, _ = q.shape
    if out is None:
        out = torch.empty((tokens, heads, KV_LORA_RANK), dtype=q.dtype, device=q.device)
    lse = (
        torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    if tokens == 0:
        return out, lse

    if indices is None:
        mode, indices, meta = "csr", kv_indices, kv_indptr
        topk = (indices.numel() + tokens - 1) // tokens
        stride_idx = 0
    else:
        mode = "dense" if topk_length is None else "dense_len"
        meta = indices if topk_length is None else topk_length
        topk = indices.shape[1]
        stride_idx = indices.stride(0)
    device = q.get_device()
    arch = _device_arch(device)
    cu_num = _device_cu_num(device)
    split_topk = topk if expected_topk is None else min(topk, expected_topk)
    kernel_heads, head_groups = heads, 1
    if tokens == 1 and heads in _HEAD_GROUPED_COUNTS:
        kernel_heads, head_groups = 16, heads // 16
    elif (
        num_splits is None
        and heads in _HEAD_GROUPED_COUNTS
        and split_topk <= 4 * BLOCK_N
        and 1 < tokens < cu_num
        and tokens * (heads // 16) <= 2 * cu_num
    ):
        # Short-K grouped S=1 fills CUs with lower-VGPR H=16 CTAs and skips Phase 2.
        kernel_heads, head_groups, num_splits = 16, heads // 16, 1
    if num_splits is None:
        waves_per_cta = 4 if kernel_heads <= 16 else kernel_heads // 16
        ctas_per_cu = 3 if kernel_heads <= 16 else (2 if kernel_heads <= 64 else 1)
        num_splits = auto_num_splits(
            tokens,
            split_topk,
            cu_num,
            waves_per_cta=waves_per_cta,
            ctas_per_cu=ctas_per_cu,
        )
    split_k = num_splits > 1
    with torch.cuda.device(q.device):
        target = _compiler_target_for_arch(arch)
        if target is None:
            raise ValueError("unsupported flydsl_sparse_mla_decode_fp8ds target")
        strict = arch == "gfx1250-strict"
        widths = (indices.element_size(), meta.element_size())
        launcher_key = (
            target,
            strict,
            device,
            kernel_heads,
            mode,
            has_invalid,
            split_k,
            return_lse,
            widths,
        )
        if split_k:
            if num_splits > 32:
                variant = "general"
            elif tokens * heads < cu_num:
                variant = "fast_small"
            else:
                variant = "fast"
            reduce_key = (target, device, return_lse, variant)
        if _is_capturing() and (
            not _is_compiled(_LAUNCHER_CACHE.get(launcher_key), widths)
            or (split_k and not _is_compiled(_REDUCE_CACHE.get(reduce_key)))
        ):
            raise RuntimeError(
                "flydsl_sparse_mla_decode_fp8ds specialization is not warmed for CUDA graph capture; "
                "call flydsl_sparse_mla_decode_fp8ds_warmup() before capture"
            )
        stream = torch.cuda.current_stream(q.device)
        if split_k:
            po, pl = _workspace(q, num_splits)
        else:
            po, pl = out, lse if return_lse else out
        _run_cached(
            _LAUNCHER_CACHE,
            launcher_key,
            _get_launcher,
            ptr_arg(q),
            ptr_arg(kv_buffer),
            ptr_arg(indices),
            ptr_arg(meta),
            ptr_arg(po),
            ptr_arg(pl),
            tokens,
            num_splits,
            head_groups,
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            stride_idx,
            indices.stride(-1),
            meta.stride(0),
            topk,
            float(softmax_scale * LOG2E),
            stream,
            specialization_key=widths,
        )
        if split_k:
            _run_cached(
                _REDUCE_CACHE,
                reduce_key,
                _get_reduce,
                ptr_arg(po),
                ptr_arg(pl),
                ptr_arg(out),
                ptr_arg(lse if return_lse else out),
                tokens,
                heads,
                num_splits,
                out.stride(0),
                out.stride(1),
                stream,
            )
    return out, lse


def flydsl_sparse_mla_decode_fp8ds_warmup(
    device: torch.device | str | int | None = None,
    heads: tuple[int, ...] = HEAD_COUNTS,
    index_modes: tuple[str, ...] = ("csr", "dense", "dense_len"),
    has_invalid: tuple[bool, ...] = (False, True),
    num_splits: tuple[int, ...] = (1, 2),
    return_lse: tuple[bool, ...] = (False, True),
    index_dtypes: tuple[tuple[torch.dtype, torch.dtype], ...] = (
        (torch.int32, torch.int32),
    ),
) -> None:
    """Compile the requested variants on ``device`` before graph capture.

    Each dtype pair describes (slots, offsets/lengths); dense without lengths
    uses the slots dtype for both. Split counts >1 share a producer specialization;
    all reducer grid variants are warmed independently.
    """
    if not isinstance(heads, (tuple, list)) or any(
        type(h) is not int or h not in HEAD_COUNTS for h in heads
    ):
        raise ValueError(f"warmup heads must be integers in {HEAD_COUNTS}")
    if not isinstance(num_splits, (tuple, list)) or any(
        not _valid_splits(splits) for splits in num_splits
    ):
        raise ValueError(
            f"warmup num_splits entries must be integers in [1, {_MAX_NUM_SPLITS}]"
        )
    if not isinstance(index_dtypes, (tuple, list)) or any(
        not isinstance(pair, (tuple, list))
        or len(pair) != 2
        or any(dtype not in _INDEX_DTYPES for dtype in pair)
        for pair in index_dtypes
    ):
        raise ValueError(
            "warmup index_dtypes must contain (int32/int64, int32/int64) pairs"
        )
    if not isinstance(index_modes, (tuple, list)) or any(
        not isinstance(mode, str) or mode not in ("csr", "dense", "dense_len")
        for mode in index_modes
    ):
        raise ValueError("warmup index_modes must contain csr, dense, or dense_len")
    for name, flags in (("has_invalid", has_invalid), ("return_lse", return_lse)):
        if not isinstance(flags, (tuple, list)) or any(
            type(v) is not bool for v in flags
        ):
            raise ValueError(f"warmup {name} must contain bools")
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        raise ValueError(f"unsupported sparse MLA decode device: {dev}")
    dev_index = torch.cuda.current_device() if dev.index is None else dev.index
    if _compiler_target_for_arch(_device_arch(dev_index)) is None:
        raise ValueError(f"unsupported sparse MLA decode target for device {dev}")
    if 16 not in heads and any(h in _HEAD_GROUPED_COUNTS for h in heads):
        heads = (*heads, 16)
    # Two tokens keep head_groups=1 so each requested producer is compiled.
    kv = torch.zeros((1, RECORD_BYTES), dtype=torch.uint8, device=dev)
    for h, mode, invalid, splits, lse, (idx_type, meta_type) in itertools.product(
        heads, index_modes, has_invalid, num_splits, return_lse, index_dtypes
    ):
        q = torch.zeros((2, h, _D_QK), dtype=torch.bfloat16, device=dev)
        slot = torch.zeros((2, 1), dtype=idx_type, device=dev)
        if mode == "csr":
            iptr = torch.arange(3, dtype=meta_type, device=dev)
            kwargs = {"kv_indptr": iptr, "kv_indices": slot.view(-1)}
        else:
            lengths = (
                torch.ones(2, dtype=meta_type, device=dev)
                if mode == "dense_len"
                else None
            )
            kwargs = {"indices": slot, "topk_length": lengths}
        flydsl_sparse_mla_decode_fp8ds(
            q, kv, **kwargs, has_invalid=invalid, num_splits=splits, return_lse=lse
        )
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev)
        device = stream.device.index
        target = _compiler_target_for_arch(_device_arch(device))
        if target is None:
            raise ValueError(f"unsupported sparse MLA decode target for device {dev}")
        # A real launch materializes the reducer callable before graph capture.
        out = torch.empty((1, 1, KV_LORA_RANK), dtype=torch.bfloat16, device=dev)
        po, pl = _workspace(out, 33)
        pl.zero_()
        lse_out = torch.empty((1, 1), dtype=torch.float32, device=dev)
        for variant, lse in itertools.product(_REDUCE_VARIANTS, return_lse):
            _run_cached(
                _REDUCE_CACHE,
                (target, device, lse, variant),
                _get_reduce,
                ptr_arg(po),
                ptr_arg(pl),
                ptr_arg(out),
                ptr_arg(lse_out if lse else out),
                1,
                1,
                33 if variant == "general" else 2,
                out.stride(0),
                out.stride(1),
                stream,
            )
    torch.cuda.synchronize(dev)
