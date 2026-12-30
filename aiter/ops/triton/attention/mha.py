# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import math
import os
import warnings
from typing import Literal

import torch
import triton
import triton.language as tl
from packaging.version import Version
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.attention.mha import (
    _MIN_PIPE_BLOCKS as _GLUON_MIN_PIPE_BLOCKS,
)
from aiter.ops.triton._gluon_kernels.gfx950.attention.mha import (
    _attn_fwd as _gluon_attn_fwd,
)
from aiter.ops.triton._gluon_kernels.gfx950.attention.mha import (
    _attn_fwd_m16 as _gluon_attn_fwd_m16,
)
from aiter.ops.triton._gluon_kernels.gfx950.attention.mha import (
    _get_config as _get_gluon_config,
)
from aiter.ops.triton._gluon_kernels.gfx950.attention.mha import (
    _get_m16_config as _get_gluon_m16_config,
)
from aiter.ops.triton._gluon_kernels.gfx950.attention.mha import (
    kv_async_copy_ok as _gluon_kv_async_copy_ok,
)
from aiter.ops.triton._triton_kernels.attention.dao_ai import (
    flash_attn_2,
)
from aiter.ops.triton._triton_kernels.attention.mha import _attn_fwd, _get_config
from aiter.ops.triton.attention.mha_fused_bwd import flash_attn_fused_backward
from aiter.ops.triton.attention.mha_onekernel_bwd import flash_attn_onekernel_backward
from aiter.ops.triton.utils import types
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.device_info import get_num_sms, get_num_xcds
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

# ---------------------------------------------------------------------------
# Gluon backend capability helpers
#
# The Gluon backend is a forward-only flash-attention kernel and does NOT
# implement the full feature set of the default Triton MHA backend. These
# helpers are the single source of truth for "can the Gluon backend serve this
# call?" and are shared by the wrappers below (to reject unsupported calls) and
# the unit tests (to skip unsupported parametrizations).
# ---------------------------------------------------------------------------
_GLUON_SUPPORTED_ARCHS = ("gfx950",)
_TRITON_GE_36 = Version(triton.__version__) >= Version("3.6.0")

# gfx1250 gluon forward, signature-compatible with `_attn_fwd`.
_gluon_gfx1250_attn_fwd = None
if get_arch() == "gfx1250":
    try:
        from aiter.ops.triton._gluon_kernels.gfx1250.attention.mha_bf16 import (
            _attn_fwd as _gluon_gfx1250_attn_fwd,
        )
    except Exception:  # noqa: BLE001 - any import/compile issue falls back to Triton
        _gluon_gfx1250_attn_fwd = None

_USE_FUSED_BWD_KERNEL = False


def is_gluon_available() -> bool:
    """True when the Gluon MHA forward kernel can actually run on this device."""
    if not _TRITON_GE_36 or not hasattr(gl, "map_elementwise"):
        return False
    arch = get_arch() or ""
    return any(supported in arch for supported in _GLUON_SUPPORTED_ARCHS)


@functools.cache
def is_gluon_async_copy_ok(
    head_dim_pow2, pe_head_dim, block_n, num_warps, elem_bits, stride_align
) -> bool:
    """True when the Gluon kernel can async-copy every K/V tile of this launch.

    A pure function of the launch shape; the kernel's constexpr_function costs
    tens of microseconds per call from host code, so make it cached.
    """
    return bool(
        _gluon_kv_async_copy_ok(
            head_dim_pow2, pe_head_dim, block_n, num_warps, elem_bits, stride_align
        )
    )


_MHA_BACKENDS = ("triton", "gluon")


def _resolve_backend(
    backend: Literal["triton", "gluon"] | None,
) -> Literal["triton", "gluon"]:
    """None selects the default Triton backend; anything else must be known."""
    if backend is None:
        return "triton"
    if backend not in _MHA_BACKENDS:
        raise ValueError(
            f"Unknown MHA backend {backend!r}, expected one of {_MHA_BACKENDS}"
        )
    return backend


def mha_set_use_fused_bwd_kernel(value: bool):
    """
    Set whether to use fused backward kernel (with atomics) or one-kernel backward (without atomics).
    Fused backward is faster but doesn't support positional encoding.
    """
    global _USE_FUSED_BWD_KERNEL
    _USE_FUSED_BWD_KERNEL = value


_MHA_IMPL: Literal["default", "dao_ai"] = "default"


def _resolve_implementation(
    implementation: Literal["default", "dao_ai"] | None,
) -> Literal["default", "dao_ai"]:
    if implementation is None:
        return _MHA_IMPL
    if implementation not in ("default", "dao_ai"):
        raise ValueError(f"Unknown MHA implementation {implementation!r}")
    return implementation


def mha_set_impl(impl: Literal["default", "dao_ai"]):
    """Set the default implementation for subsequent calls without an explicit choice."""
    global _MHA_IMPL
    _MHA_IMPL = _resolve_implementation(impl)


def _use_gluon_fwd(q, k, v, IS_FP8, sm_scale) -> bool:
    """Whether the gfx1250 gluon forward can serve this call.

    The kernel implements every forward feature of `_attn_fwd`: causal / varlen
    / GQA / sliding window / sink / LSE / alibi / padded head / PE head dim /
    return_scores / dropout, in bf16 and fp8. What is left below are the
    kernel's structural preconditions, not feature gaps.
    """
    if _gluon_gfx1250_attn_fwd is None:
        return False
    if _MHA_SWIZZLE != "default":
        return False
    # bf16 throughout, or fp8 throughout -- no mixed-precision q/k/v.
    if not (
        all(t.dtype is torch.bfloat16 for t in (q, k, v))
        or (IS_FP8 and q.dtype is k.dtype is v.dtype)
    ):
        return False
    # The K/V TDM descriptors hardcode a unit innermost stride
    # (`strides=[stride_kn, 1]`). Q and O are indexed with explicit strides, so
    # only K/V are constrained.
    if not all(t.stride(-1) == 1 for t in (k, v)):
        return False
    return sm_scale > 0


def _disable_gluon_fwd(err: Exception) -> None:
    """Use the Triton forward for the rest of the process after a Gluon failure."""
    global _gluon_gfx1250_attn_fwd
    _gluon_gfx1250_attn_fwd = None
    _LOGGER.warning(
        "gfx1250 Gluon MHA forward failed (%s: %s). Using the Triton kernel.",
        type(err).__name__,
        err,
    )


_USE_INT64_STRIDES = True


def mha_set_use_int64_strides(value: bool):
    """Use 64-bit integer strides to prevent integer overflows with very large tensors."""
    global _USE_INT64_STRIDES
    _USE_INT64_STRIDES = value


def _fwd_offsets_fit_int32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor | None,
    batch: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    block_m: int,
    block_n: int,
    philox_offset: int,
    num_stages: int = 1,
) -> bool:
    """Conservatively bound forward offsets, including masked lanes, on the host.

    Byte offsets as well as element offsets must fit signed i32. Tensor storage
    offsets are already part of the 64-bit base pointers. All strides must be
    nonnegative so bounding the final sum also bounds its products/partial sums.
    No cumulative-length tensors are read: total packed tokens bound their starts.
    """
    limit = (1 << 31) - 1
    if min(batch, max_seqlen_q, max_seqlen_k, block_m, block_n) <= 0:
        return False
    if not 0 <= philox_offset <= limit:
        return False

    padded_q = triton.cdiv(max_seqlen_q, block_m) * block_m
    # Include the final pointer/counter increment and pipeline lookahead.
    padded_k = (triton.cdiv(max_seqlen_k, block_n) + max(num_stages, 1) + 1) * block_n
    varlen = q.ndim == 3
    q_rows = padded_q + (q.shape[0] if varlen else 0)
    k_rows = padded_k + (k.shape[0] if varlen else 0)

    def fits(tensor, shape):
        strides = tensor.stride()
        if any(stride < 0 or stride > limit for stride in strides):
            return False
        offset = sum((size - 1) * stride for size, stride in zip(shape, strides))
        return offset <= limit // tensor.element_size()

    for tensor, rows in ((q, q_rows), (k, k_rows), (v, k_rows), (o, q_rows)):
        # Rounding the whole Q/K feature extent up also bounds the separate PE tile.
        features = max(triton.next_power_of_2(tensor.shape[-1]), 16)
        shape = (rows, tensor.shape[-2], features)
        if not varlen:
            shape = (batch, *shape)
        if not fits(tensor, shape):
            return False

    heads = q.shape[-2]
    lse_shape = (q_rows, heads) if varlen else (batch, heads, padded_q)
    if lse is not None and not fits(lse, lse_shape):
        return False

    # s_dmask uses contiguous [batch, head, max_q, max_k] strides even when it
    # is not returned. Keep the same decision for both RETURN_SCORES variants.
    score_offset = (
        (batch * heads - 1) * max_seqlen_q * max_seqlen_k
        + (padded_q - 1) * max_seqlen_k
        + padded_k
        - 1
    )
    return score_offset <= limit // 4 and philox_offset + score_offset <= limit


_MHA_SWIZZLE_VALUES = ("default", "spatial")

_env_swizzle = os.environ.get("AITER_TRITON_MHA_SWIZZLE", "default")
if _env_swizzle not in _MHA_SWIZZLE_VALUES:
    raise ValueError(
        f"Invalid AITER_TRITON_MHA_SWIZZLE value: {_env_swizzle!r}. "
        f"Must be one of {_MHA_SWIZZLE_VALUES}."
    )
_MHA_SWIZZLE: Literal["default", "spatial"] = _env_swizzle
del _env_swizzle


def mha_set_swizzle(value: Literal["default", "spatial"]):
    """Set MHA workgroup swizzle mode.

    Args:
        value: ``"default"`` preserves the existing remap_xcd behaviour.
               ``"spatial"`` enables XCD-aware KV-head mapping for MHA and GQA.
    """
    if value not in _MHA_SWIZZLE_VALUES:
        raise ValueError(
            f"Invalid swizzle value: {value!r}. Must be one of {_MHA_SWIZZLE_VALUES}."
        )
    global _MHA_SWIZZLE
    _MHA_SWIZZLE = value


def _effective_swizzle(
    num_q_heads: int, num_k_heads: int, num_xcds: int, num_blocks: int, batch: int
) -> str:
    """Use "spatial" only if the work splits evenly across XCDs, else "default"."""
    if _MHA_SWIZZLE != "spatial":
        return _MHA_SWIZZLE
    if num_q_heads == num_k_heads:
        ok = num_q_heads % num_xcds == 0
    elif num_k_heads >= num_xcds:
        ok = num_k_heads % num_xcds == 0
    else:
        q_per_kv = num_q_heads // num_k_heads
        ok = (
            num_xcds % num_k_heads == 0
            and (q_per_kv * num_blocks * batch) % (num_xcds // num_k_heads) == 0
        )
    return "spatial" if ok else "default"


def _get_sliding_window_size(window_size: tuple[int, int]) -> int:
    return max(int(window_size[0]), 0)


def gluon_forward_unsupported_reason(
    *,
    dropout_p: float = 0.0,
    bias=None,
    alibi_slopes=None,
    block_table=None,
):
    """Reason (str) why the Gluon forward backend can't serve this config, else None."""
    if not is_gluon_available():
        return (
            f"Gluon MHA backend requires one of {_GLUON_SUPPORTED_ARCHS} with "
            f"Gluon map_elementwise support (arch={get_arch()!r}, triton={triton.__version__})"
        )
    if dropout_p and dropout_p != 0.0:
        return "Gluon MHA backend does not support dropout"
    if bias is not None:
        return "Gluon MHA backend does not support attention bias"
    if alibi_slopes is not None:
        return "Gluon MHA backend does not support alibi slopes"
    if block_table is not None:
        return "Gluon MHA backend does not support paged KV (block_table)"
    return None


def check_gluon_forward_support(**feature_flags) -> None:
    reason = gluon_forward_unsupported_reason(**feature_flags)
    if reason is not None:
        raise ValueError(reason)


def _get_softmax_scale(q: torch.Tensor, softmax_scale: float | None) -> float:
    return q.shape[-1] ** (-0.5) if softmax_scale is None else softmax_scale


def _pack_attn_returns(out, softmax_lse, s_dmask, return_lse, return_attn_probs):
    result = [out]
    if return_lse:
        result.append(softmax_lse)
    if return_attn_probs:
        result.append(s_dmask)
    return result[0] if len(result) == 1 else tuple(result)


def _gluon_flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    causal: bool,
    window_size: tuple[int, int],
    return_lse: bool,
    return_softmax: bool,
    max_seqlen_q: int,
    max_seqlen_k: int,
    o: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    descale_q: torch.Tensor | None = None,
    descale_k: torch.Tensor | None = None,
    descale_v: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    config: dict[str, any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Validate + launch the Gluon forward kernel for both fixed-length (bshd)
    and varlen (thd) batches.

    Arguments:
        q, k, v: query / key / value tensors (layout per the mode above).
        sm_scale: QK^T scale.
        causal: whether to apply a (bottom-right aligned) causal mask.
        window_size: (left, right) local attention window. A zero right bound
            selects causal attention. Positive right bounds require causal=True.
        return_lse: allocate and write the log-sum-exp. When False the kernel
            skips the LSE epilogue entirely.
        return_softmax: also write out the per-block softmax probabilities.
        max_seqlen_q/max_seqlen_k: max sequence lengths in the batch (varlen).
        o: optional preallocated output, shaped like q but with V's head dim.
            Defaults to a fresh tensor (fp32 for fp8).
        cu_seqlens_q/cu_seqlens_k: (batch + 1,) int32 cumulative lengths (varlen).
        descale_q: (batch, num_q_heads) fp32 dequant scalars for q (fp8 only).
        descale_k/descale_v: (batch, num_k_heads) fp32 dequant scalars for k/v (fp8 only).
        sink: (num_q_heads,) attention sink logits, or None. Each one acts as an
            extra softmax column with no value vector.
    Return:
        o: same layout as q. Dtype is fp32 for fp8 inputs unless the caller passed
            an ``o`` of a different dtype, in which case that dtype is returned.
        softmax_lse: fp32 log-sum-exp, shaped (batch, num_q_heads, max_seqlen_q)
            for bshd and (total_q, num_q_heads) for varlen, or None when
            ``return_lse`` is False.
        s_dmask: fp32 (batch, num_q_heads, max_seqlen_q, max_seqlen_k) softmax
            probabilities, or None when ``return_softmax`` is False.
    """
    varlen = cu_seqlens_q is not None

    assert is_gluon_available(), (
        f"Gluon MHA backend requires one of {_GLUON_SUPPORTED_ARCHS} with "
        f"Gluon map_elementwise support (arch={get_arch()!r}, triton={triton.__version__})"
    )
    assert q.shape[-1] == k.shape[-1], "q/k head_dim mismatch"
    # Unless q is pre-scaled, the kernel takes the row max of the unscaled scores,
    # which needs a nonnegative scale.
    assert sm_scale >= 0, f"Gluon MHA requires sm_scale >= 0 (got {sm_scale})"

    right = int(window_size[1])
    if right == 0:
        causal = True
    elif right != -1 and not (causal and right > 0):
        raise ValueError("Gluon MHA requires right=-1, right=0, or causal attention")
    sliding_window = max(int(window_size[0]), -1)
    seqlen_k_max = int(max_seqlen_k) if varlen else k.shape[1]
    if sliding_window >= seqlen_k_max - 1:
        # This bound includes every key, even for the last query row.
        sliding_window = -1

    IS_FP8 = types._is_fp8(q)
    FP8_MAX = torch.finfo(q.dtype).max if IS_FP8 else 0.0

    qk_head_dim = q.shape[-1]
    v_head_dim = v.shape[-1]
    pe_head_dim = qk_head_dim - v_head_dim
    if IS_FP8:
        assert (
            descale_q is not None and descale_k is not None and descale_v is not None
        ), "FP8 Gluon MHA requires descale_q/descale_k/descale_v"
        assert (
            q.dtype == types.e4m3_dtype
            and k.dtype == types.e4m3_dtype
            and v.dtype == types.e4m3_dtype
        ), (
            f"FP8 Gluon MHA only supports the e4m3 fp8 dtype ({types.e4m3_dtype}) "
            f"(got q={q.dtype}, k={k.dtype}, v={v.dtype})"
        )

    # The 16x16 kernel does not return scores, and its fp16 path divides by the scale.
    kernel = _gluon_attn_fwd
    if (
        config is None
        and not return_softmax
        and (q.dtype == torch.bfloat16 or (q.dtype == torch.float16 and sm_scale > 0))
    ):
        config = _get_gluon_m16_config(
            is_bf16=q.dtype == torch.bfloat16,
            causal=causal,
            varlen=varlen,
            pe_head_dim=pe_head_dim,
            v_head_dim=v_head_dim,
            sliding_window=sliding_window,
            seqlen_q=int(max_seqlen_q) if varlen else q.shape[1],
            seqlen_k=seqlen_k_max,
            batch=cu_seqlens_q.numel() - 1 if varlen else q.shape[0],
            num_q_heads=q.shape[-2],
            num_cus=get_num_sms(),
        )
        if config is not None:
            kernel = _gluon_attn_fwd_m16
    if config is None:
        config = _get_gluon_config(
            is_fp8=IS_FP8,
            is_fp32=q.dtype == torch.float32,
            has_pe=pe_head_dim > 0,
            causal=causal,
            v_head_dim=v_head_dim,
            sliding_window=sliding_window,
            seqlen_k=seqlen_k_max,
        )
    config = dict(config)
    BLOCK_M = config.pop("BLOCK_M")
    BLOCK_N = config.pop("BLOCK_N")
    assert BLOCK_N % 32 == 0, "BLOCK_N must be a multiple of 32"
    # The scaled f8f6f4 MFMA is 32x32x64 (K=64), so the P@V contraction
    # (BLOCK_N) must be a multiple of 64.
    assert (
        not IS_FP8 or BLOCK_N % 64 == 0
    ), "FP8 Gluon MHA requires BLOCK_N to be a multiple of 64"

    if varlen:
        _, num_q_heads, _ = q.shape
        _, num_k_heads, _ = k.shape
        batch = cu_seqlens_q.numel() - 1
        seqlen_q = int(max_seqlen_q)
        seqlen_k = int(max_seqlen_k)
    else:
        batch, seqlen_q, num_q_heads, _ = q.shape
        _, seqlen_k, num_k_heads, _ = k.shape

    assert (
        num_q_heads % num_k_heads == 0
    ), "num_q_heads must be divisible by num_k_heads"
    assert (sink is None) or (
        sink.dim() == 1 and sink.shape[0] == num_q_heads
    ), "Sink must be 1D and have one element per query head."

    # Pad to a vectorizable head dim
    head_size_og = v_head_dim
    if head_size_og % 8 != 0:
        # FP8 needs 16 elements for 128-bit async copies. Keep already aligned
        # heads unchanged: adding pad kernels to them costs more than it saves.
        pad_multiple = 16 if IS_FP8 else 8
        pad = (-head_size_og) % pad_multiple
        warnings.warn(
            f"Gluon MHA is padding q/k/v from head_dim {head_size_og} to "
            f"{head_size_og + pad} so the head-axis accesses vectorize. This costs "
            f"three extra pad kernels per call; use a head_dim that is a multiple "
            f"of 8 to avoid them.",
            # 3 frames up is the flash_attn_func / flash_attn_varlen_func caller.
            stacklevel=3,
        )
        q = torch.nn.functional.pad(q, [0, pad])
        k = torch.nn.functional.pad(k, [0, pad])
        v = torch.nn.functional.pad(v, [0, pad])
        v_head_dim = v.shape[-1]

    # o keeps the unpadded head dim: the kernel drops the padding lanes in its
    # store (BLOCK_DMODEL_OUT), so it writes straight into the caller's buffer.
    o_shape = q.shape[:-1] + (head_size_og,)
    o_dtype = torch.float32 if IS_FP8 else q.dtype
    if o is None:
        o = torch.empty(o_shape, dtype=o_dtype, device=q.device)
    else:
        assert (
            o.shape == o_shape
        ), f"Gluon MHA out shape mismatch: expected {tuple(o_shape)}, got {tuple(o.shape)}"
        assert (
            o.dtype == o_dtype
        ), f"Gluon MHA out dtype mismatch: expected {o_dtype}, got {o.dtype}"

    # softmax_lse [batch, num_q_heads, seqlen_q] (bshd) or
    # [total_q, num_q_heads] (varlen). Skip the buffer when the caller does
    # not want LSE so the kernel can drop the epilogue store.
    if return_lse:
        if varlen:
            softmax_lse = torch.empty(
                (q.shape[0], num_q_heads), device=q.device, dtype=torch.float32
            )
            lse_strides = (0, softmax_lse.stride(1), softmax_lse.stride(0))
        else:
            softmax_lse = torch.empty(
                (batch, num_q_heads, seqlen_q), device=q.device, dtype=torch.float32
            )
            lse_strides = softmax_lse.stride()
    else:
        softmax_lse = None
        lse_strides = (0, 0, 0)

    # s_dmask [batch, num_q_heads, seqlen_q, seqlen_k]
    if return_softmax:
        s_dmask = torch.zeros(
            (batch, num_q_heads, seqlen_q, seqlen_k),
            device=q.device,
            dtype=torch.float32,
        )
        sd_strides = s_dmask.stride()
    else:
        s_dmask = None
        sd_strides = (0, 0, 0, 0)

    if varlen:
        # (total_tokens, head, head_dim)
        q_strides = (0, q.stride(1), q.stride(0), q.stride(2))
        k_strides = (0, k.stride(1), k.stride(0), k.stride(2))
        v_strides = (0, v.stride(1), v.stride(0), v.stride(2))
        o_strides = (0, o.stride(1), o.stride(0), o.stride(2))
    else:
        # (batch, head, seq, head_dim)
        q_strides = (q.stride(0), q.stride(2), q.stride(1), q.stride(3))
        k_strides = (k.stride(0), k.stride(2), k.stride(1), k.stride(3))
        v_strides = (v.stride(0), v.stride(2), v.stride(1), v.stride(3))
        o_strides = (o.stride(0), o.stride(2), o.stride(1), o.stride(3))

    min_pad = 64 if IS_FP8 else 16
    BLOCK_DMODEL_POW2 = max(triton.next_power_of_2(v_head_dim), min_pad)
    BLOCK_DMODEL_PE_POW2 = (
        0 if pe_head_dim == 0 else max(triton.next_power_of_2(pe_head_dim), 16)
    )
    assert (pe_head_dim == 0 and BLOCK_DMODEL_PE_POW2 == 0) or (
        head_size_og == BLOCK_DMODEL_POW2 and pe_head_dim == BLOCK_DMODEL_PE_POW2
    ), "Positional encoding support requires NOPE and PE head sizes to be unpadded powers of 2."
    # fp8's 32x32x64 MFMA contracts 64 at a time.
    assert (not IS_FP8) or (
        pe_head_dim % 64 == 0
    ), "FP8 positional encoding requires the PE head size to be a multiple of 64."

    # K/V reach LDS only by async copy: contiguous last axis, 16-byte-aligned base,
    # strides aligned to the copy's vector.  A K or V that fails is copied to a
    # contiguous buffer, which always qualifies (the head dim is padded to 8 above).
    def _stride_align(t, strides):
        if strides[3] != 1 or t.data_ptr() % 16 != 0:
            return 0
        return math.gcd(16, *strides[:3])

    def _contiguous(t):
        # clone, not .contiguous(): a contiguous view at a misaligned offset has to
        # move too, and .contiguous() would hand it back unchanged.
        t = t.clone(memory_format=torch.contiguous_format)
        if varlen:
            return t, (0, t.stride(1), t.stride(0), t.stride(2))
        return t, (t.stride(0), t.stride(2), t.stride(1), t.stride(3))

    kv_async_args = (
        BLOCK_DMODEL_POW2,
        BLOCK_DMODEL_PE_POW2,
        BLOCK_N,
        config["num_warps"],
        k.element_size() * 8,
    )
    # Checked per tensor, so only the one that fails is copied.  The copy predicate
    # only gets easier as the alignment grows, so two passing tensors pass together.
    k_align = _stride_align(k, k_strides)
    if not is_gluon_async_copy_ok(*kv_async_args, k_align):
        k, k_strides = _contiguous(k)
        k_align = _stride_align(k, k_strides)
    v_align = _stride_align(v, v_strides)
    if not is_gluon_async_copy_ok(*kv_async_args, v_align):
        v, v_strides = _contiguous(v)
        v_align = _stride_align(v, v_strides)
    kv_stride_align = min(k_align, v_align)
    assert is_gluon_async_copy_ok(*kv_async_args, kv_stride_align), (
        f"Gluon MHA cannot async-copy K/V for head_dim={v_head_dim}, "
        f"BLOCK_N={BLOCK_N}, num_warps={config['num_warps']}"
    )

    # Largest power of two, capped at the 128-bit load width, that divides every
    # head-axis stride. gcd against a power of two can only return a power of two,
    # so this is always a valid alignment hint for the kernel's head offsets.
    head_stride_align = math.gcd(16, q_strides[1], k_strides[1], v_strides[1])

    grid = (batch * num_q_heads * triton.cdiv(seqlen_q, BLOCK_M), 1)

    # Eager FP8 keeps runtime lengths and scale to avoid register spills.
    # Other modes specialize them to simplify the dense pipeline.
    specialize = not IS_FP8 or bool(config.get("LAZY_RESCALE_THRESHOLD"))
    # Causal lazy rescale with constant lengths spills on a Q/K head of 128+, so
    # pass runtime lengths when the pipelined loop runs.  Windows and short K stay
    # faster with constants.
    specialize_seqlen = specialize and not (
        causal
        and sliding_window < 0
        and qk_head_dim >= 128
        and bool(config.get("LAZY_RESCALE_THRESHOLD"))
        and seqlen_k_max >= _GLUON_MIN_PIPE_BLOCKS.value * BLOCK_N + BLOCK_M
    )
    kernel[grid](
        q,
        k,
        v,
        o,
        softmax_lse,
        s_dmask,
        descale_q,
        descale_k,
        descale_v,
        sink,
        gl.constexpr(sm_scale) if specialize else sm_scale,
        cu_seqlens_q,
        cu_seqlens_k,
        gl.constexpr(seqlen_q) if specialize_seqlen else seqlen_q,
        gl.constexpr(seqlen_k) if specialize_seqlen else seqlen_k,
        *q_strides,
        *k_strides,
        *v_strides,
        *o_strides,
        *lse_strides,
        *sd_strides,
        descale_q.stride(0) if descale_q is not None else 0,
        descale_k.stride(0) if descale_k is not None else 0,
        descale_v.stride(0) if descale_v is not None else 0,
        NUM_Q_HEADS=num_q_heads,
        NUM_K_HEADS=num_k_heads,
        IS_CAUSAL=causal,
        VARLEN=varlen,
        BATCH=batch,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_DMODEL=v_head_dim,
        BLOCK_DMODEL_POW2=BLOCK_DMODEL_POW2,
        BLOCK_DMODEL_PE=pe_head_dim,
        BLOCK_DMODEL_OUT=head_size_og,
        NUM_XCD=get_num_xcds(),
        USE_INT64_STRIDES=_USE_INT64_STRIDES,
        IS_FP8=IS_FP8,
        FP8_MAX=FP8_MAX,
        ENABLE_SINK=sink is not None,
        SLIDING_WINDOW=sliding_window,
        RETURN_SCORES=return_softmax,
        HEAD_STRIDE_ALIGN=head_stride_align,
        KV_STRIDE_ALIGN=kv_stride_align,
        # fp8 keeps the per-tile scale: q is already fp8, so re-rounding q*scale back
        # into fp8 would throw away far more than the multiply costs.  So does fp16:
        # q*scale can overflow it where the fp32 scores would not.
        SCALE_ON_Q=not IS_FP8 and q.dtype != torch.float16,
        **config,
        enable_fp_fusion=True,
    )

    return o, softmax_lse, s_dmask


def _flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: torch.Tensor | None,
    alibi_slopes: torch.Tensor | None,
    return_lse: bool,
    return_softmax: bool,
    max_seqlen_q: int,
    max_seqlen_k: int,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    descale_q: torch.Tensor | None = None,
    descale_k: torch.Tensor | None = None,
    descale_v: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    config: dict[str, any] | None = None,
    out_dtype: torch.dtype | None = None,
    implementation: Literal["default", "dao_ai"] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    int,
    int,
    torch.Tensor | None,
]:

    implementation = _resolve_implementation(implementation)
    if bias is not None:
        raise ValueError("Bias is not supported yet in the Triton Backend")
    if implementation != "dao_ai" and window_size_right != -1:
        raise ValueError("window_size_right is not supported yet in the Triton Backend")
    sliding_window = max(window_size_left, 0)

    # Triton cannot specialize on numpy scalar types; ensure native Python int
    max_seqlen_q = int(max_seqlen_q)
    max_seqlen_k = int(max_seqlen_k)

    # FP8
    IS_FP8 = types._is_fp8(q)
    FP8_MAX: tl.constexpr = torch.finfo(q.dtype).max
    is_varlen = cu_seqlens_q is not None

    if out_dtype is None:
        out_dtype = torch.float32 if IS_FP8 else q.dtype
    if out_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(
            f"out_dtype must be float32, bfloat16 or float16, got {out_dtype}"
        )
    if is_varlen:
        # Layout is thd.
        # q and k are [total_tokens, num_head, head_dim_qk].
        # v is [total_tokens, num_head, head_dim_v].
        batch, seqlen_q, num_q_heads = (
            len(cu_seqlens_q) - 1,
            max_seqlen_q,
            q.shape[1],
        )
        num_k_heads = k.shape[1]
        q_strides = (0, q.stride(1), q.stride(0), q.stride(2))
        k_strides = (0, k.stride(1), k.stride(0), k.stride(2))
        v_strides = (0, v.stride(1), v.stride(0), v.stride(2))
    else:
        # Layout is bshd.
        # q and k are [batch, seq_len, num_head, head_dim_qk].
        # v is [batch, seq_len, num_head, head_dim_v].
        batch, seqlen_q, num_q_heads = (int(x) for x in q.shape[:-1])
        num_k_heads = k.shape[2]
        q_strides = (q.stride(0), q.stride(2), q.stride(1), q.stride(3))
        k_strides = (k.stride(0), k.stride(2), k.stride(1), k.stride(3))
        v_strides = (v.stride(0), v.stride(2), v.stride(1), v.stride(3))

    qk_head_dim = q.shape[-1]
    v_head_dim = v.shape[-1]
    pe_head_dim = qk_head_dim - v_head_dim
    # padding for head_dim. Power of 2 or 16
    BLOCK_DMODEL_POW2 = max(triton.next_power_of_2(v_head_dim), 16)
    BLOCK_DMODEL_PE_POW2 = (
        0 if pe_head_dim == 0 else max(triton.next_power_of_2(pe_head_dim), 16)
    )
    assert (pe_head_dim == 0 and BLOCK_DMODEL_PE_POW2 == 0) or (
        v_head_dim == BLOCK_DMODEL_POW2 and pe_head_dim == BLOCK_DMODEL_PE_POW2
    ), "Positional encoding support requires NOPE and PE head sizes to be unpadded powers of 2."
    assert (not IS_FP8) or (
        IS_FP8 and pe_head_dim == 0
    ), "Positional encoding doesn't support FP8."

    assert (sink is None) or (
        sink is not None and sink.dim() == 1 and sink.shape[0] == num_q_heads
    ), "Sink must be 1D and have one element per query head."

    enable_dropout = dropout_p > 0.0
    dense_inference = (
        not is_varlen
        and q.shape == k.shape == v.shape
        and window_size_left == -1
        and alibi_slopes is None
        and sink is None
        and not return_softmax
        and not any(tensor.requires_grad for tensor in (q, k, v))
    )

    def fwd_config(backend):
        return _get_config(
            enable_dropout,
            q.dtype,
            has_pe=pe_head_dim > 0,
            head_dim_v=v_head_dim,
            causal=bool(causal),
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            batch_heads=batch * num_q_heads,
            backend=backend,
        )

    gluon_fwd = implementation == "default" and _use_gluon_fwd(
        q, k, v, IS_FP8, softmax_scale
    )
    auto_config = implementation == "default" and config is None
    if auto_config:
        with torch.cuda.device(q.get_device()):
            config = fwd_config("gluon" if gluon_fwd else "triton")

    can_skip_lse = (
        implementation == "default"
        and dense_inference
        and q.dtype == k.dtype == v.dtype == out_dtype == torch.float16
        and q.shape[-1] == 64
        and max_seqlen_q == max_seqlen_k == q.shape[1]
        and not causal
        and dropout_p == 0
        and not return_lse
    )
    # Consume the host option without changing the cached launch parameters.
    mode = None
    if config is not None and "INFERENCE_MODE" in config:
        config = config.copy()
        mode = config.pop("INFERENCE_MODE")
    skip_lse = can_skip_lse and mode in ("omit_lse", "omit_lse_int32")
    # Dense noncausal self-attention stores every output element.
    allocate = torch.empty if skip_lse else torch.zeros
    o = allocate((q.shape[:-1] + v.shape[-1:]), dtype=out_dtype, device=q.device)
    if is_varlen:
        o_strides = (0, o.stride(1), o.stride(0), o.stride(2))
    else:
        o_strides = (o.stride(0), o.stride(2), o.stride(1), o.stride(3))

    # softmax_lse [batch, num_q_heads, seqlen_q]. Varlen: [total_q, num_q_heads], and
    # FA2's [num_q_heads, total_q] for dao_ai.
    if skip_lse:
        softmax_lse = None
    elif is_varlen and implementation == "dao_ai":
        softmax_lse = torch.zeros(
            (num_q_heads, q.shape[0]), device=q.device, dtype=torch.float32
        )
    elif is_varlen:
        softmax_lse = torch.zeros(
            (q.shape[0], num_q_heads), device=q.device, dtype=torch.float32
        )
        stride_lse_z, stride_lse_h, stride_lse_m = (
            0,
            softmax_lse.stride(1),
            softmax_lse.stride(0),
        )
    else:
        softmax_lse = torch.zeros(
            (batch, num_q_heads, max_seqlen_q), device=q.device, dtype=torch.float32
        )
        stride_lse_z, stride_lse_h, stride_lse_m = softmax_lse.stride()

    # exp_scores [batch, num_q_heads, seqlen_q, seqlen_k]
    rng_state = None
    if enable_dropout and implementation != "dao_ai":
        # Make the seeds on the CPU. A GPU tensor would sync the device in .item().
        philox_seed = torch.randint(0, 0xFFFFFF, (1,), device="cpu")[
            0
        ].item()  # No specific reason to restrict range to 0xffffff
        philox_offset = torch.randint(0, 0xFFFFFF, (1,), device="cpu")[
            0
        ].item()  # Pass in an int, not Tensor
    else:
        philox_seed = 0
        philox_offset = 0
    sd_strides = (
        num_q_heads * max_seqlen_q * max_seqlen_k,
        max_seqlen_q * max_seqlen_k,
        max_seqlen_k,
        1,
    )
    if return_softmax:
        # dao_ai returns the scores in q's dtype, as FA2 does.
        s_dmask = torch.zeros(
            (batch, num_q_heads, max_seqlen_q, max_seqlen_k),
            device=q.device,
            dtype=q.dtype if implementation == "dao_ai" else torch.float32,
        )
    else:
        s_dmask = None

    if implementation == "dao_ai":
        assert sink is None, "dao_ai impl does not support attention sink."
        assert (
            pe_head_dim == 0
        ), "dao_ai impl does not support positional encoding (pe_head_dim > 0)."
        assert (
            not IS_FP8
        ), "dao_ai impl does not support FP8. Use the default impl or FA3 path."
        assert (
            out_dtype == q.dtype
        ), f"Output and input must have the same dtype in dao_ai impl, got out_dtype={out_dtype} and q.dtype={q.dtype}."
        if is_varlen:
            o, softmax_lse, s_dmask, rng_state = flash_attn_2.varlen_fwd(
                q,
                k,
                v,
                o,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_k=None,
                leftpad_k=None,
                block_table_=None,
                alibi_slopes=alibi_slopes,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                zero_tensors=False,
                causal=causal,
                window_size_left=window_size_left,
                window_size_right=window_size_right,
                softcap=0.0,
                return_softmax=return_softmax,
                softmax_lse=softmax_lse,
                sd_mask=s_dmask,
            )
        else:
            o, softmax_lse, s_dmask, rng_state = flash_attn_2.fwd(
                q,
                k,
                v,
                o,
                alibi_slopes,
                dropout_p,
                softmax_scale,
                causal,
                window_size_left=window_size_left,
                window_size_right=window_size_right,
                softcap=0.0,
                return_softmax=return_softmax,
                softmax_lse=softmax_lse,
                sd_mask=s_dmask,
            )
    else:
        with torch.cuda.device(q.get_device()):
            use_int64_strides = _USE_INT64_STRIDES
            if (use_int64_strides and skip_lse and mode == "omit_lse_int32") or (
                use_int64_strides
                and get_arch() == "gfx950"
                and q.dtype == torch.bfloat16
                and pe_head_dim > 0
                and enable_dropout
                and alibi_slopes is None
                and sink is None
            ):
                use_int64_strides = not _fwd_offsets_fit_int32(
                    q,
                    k,
                    v,
                    o,
                    softmax_lse,
                    batch,
                    max_seqlen_q,
                    max_seqlen_k,
                    config["BLOCK_M"],
                    config["BLOCK_N"],
                    philox_offset,
                    config.get("num_stages", 1),
                )

            grid = lambda META: (
                batch * num_q_heads * triton.cdiv(seqlen_q, META["BLOCK_M"]),
            )

            def launch(fwd_impl):
                fwd_impl[grid](
                    q,
                    k,
                    v,
                    descale_q,
                    descale_k,
                    descale_v,
                    o,
                    alibi_slopes,
                    s_dmask,
                    softmax_lse,
                    sink,
                    *q_strides,
                    *k_strides,
                    *v_strides,
                    descale_q.stride(0) if descale_q is not None else 0,
                    descale_k.stride(0) if descale_k is not None else 0,
                    descale_v.stride(0) if descale_v is not None else 0,
                    *o_strides,
                    alibi_slopes.stride(0) if alibi_slopes is not None else 0,
                    alibi_slopes.stride(1) if alibi_slopes is not None else 0,
                    sd_strides[0],
                    sd_strides[1],
                    sd_strides[2],
                    sd_strides[3],
                    stride_lse_z if softmax_lse is not None else 0,
                    stride_lse_h if softmax_lse is not None else 0,
                    stride_lse_m if softmax_lse is not None else 0,
                    softmax_scale,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    dropout_p,
                    philox_seed,
                    philox_offset,
                    SEQLEN_Q=max_seqlen_q,
                    SEQLEN_K=max_seqlen_k,
                    IS_CAUSAL=causal,
                    NUM_Q_HEADS=num_q_heads,
                    NUM_K_HEADS=num_k_heads,
                    BLOCK_DMODEL=v_head_dim,
                    BLOCK_DMODEL_POW2=BLOCK_DMODEL_POW2,
                    BLOCK_DMODEL_PE=pe_head_dim,
                    RETURN_SCORES=return_softmax,
                    ENABLE_DROPOUT=enable_dropout,
                    IS_FP8=IS_FP8,
                    FP8_MAX=FP8_MAX,
                    VARLEN=is_varlen,
                    BATCH=batch,
                    NUM_XCD=get_num_xcds(),
                    SWIZZLE=_effective_swizzle(
                        num_q_heads,
                        num_k_heads,
                        get_num_xcds(),
                        triton.cdiv(seqlen_q, config["BLOCK_M"]),
                        batch,
                    ),
                    USE_INT64_STRIDES=use_int64_strides,
                    ENABLE_SINK=sink is not None,
                    SLIDING_WINDOW=sliding_window,
                    # Soundness precondition: only set when every Q/K/V head-axis
                    # stride is a multiple of 8 elements. q_strides[1]/k_strides[1]/
                    # v_strides[1] are the head-axis strides in both thd and bshd
                    # layouts (see q_strides assembly above).
                    HEAD_STRIDE_ALIGNED_8=(
                        q_strides[1] % 8 == 0
                        and k_strides[1] % 8 == 0
                        and v_strides[1] % 8 == 0
                    ),
                    **config,
                    enable_fp_fusion=True,
                )

            # Each warp needs at least one 16-row WMMA M-tile.
            use_gluon = gluon_fwd and config["BLOCK_M"] // 16 >= config["num_warps"]
            if use_gluon:
                # A Triton without the gfx1250 warp-pipeline support fails to compile it.
                try:
                    launch(_gluon_gfx1250_attn_fwd)
                except Exception as err:  # noqa: BLE001
                    _disable_gluon_fwd(err)
                    use_gluon = False
            if not use_gluon:
                if auto_config and gluon_fwd:
                    config = fwd_config("triton")
                launch(_attn_fwd)

    return o, softmax_lse, s_dmask, philox_seed, philox_offset, rng_state


def _flash_attn_backward(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dbias: torch.Tensor | None,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    alibi_slopes: torch.Tensor | None,
    deterministic: bool,
    max_seqlen_q: int,
    max_seqlen_k: int,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    philox_seed: int | None = None,
    philox_offset: int | None = None,
    rng_state: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    dsink: torch.Tensor | None = None,
    implementation: Literal["default", "dao_ai"] | None = None,
) -> torch.Tensor | None:
    """Write the gradients into dq, dk, dv (and dbias, dsink) for a forward of
    _flash_attn_forward. Pass the forward's dropout state: philox_seed and philox_offset
    for the default implementation, rng_state for dao_ai.

    Returns the softmax delta for dao_ai and None for default.
    """
    implementation = _resolve_implementation(implementation)
    if implementation == "dao_ai":
        assert sink is None, "dao_ai impl does not support attention sink."
        if cu_seqlens_q is None:
            return flash_attn_2.bwd(
                do,
                q,
                k,
                v,
                out,
                softmax_lse,
                dq,
                dk,
                dv,
                alibi_slopes,
                dropout_p,
                softmax_scale,
                causal,
                window_size_left=window_size_left,
                window_size_right=window_size_right,
                softcap=0.0,
                deterministic=deterministic,
                rng_state=rng_state,
            )[3]
        return flash_attn_2.varlen_bwd(
            do,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            alibi_slopes,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            zero_tensors=False,
            causal=causal,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            softcap=0.0,
            deterministic=deterministic,
            rng_state=rng_state,
        )[3]

    with torch.cuda.device(q.get_device()):
        sliding_window = max(window_size_left, 0)
        if _USE_FUSED_BWD_KERNEL:
            if sliding_window > 0:
                raise ValueError(
                    "Fused backward doesn't support sliding window attention. "
                    "Disable fused backward or use the one-kernel backward."
                )
            assert (
                sink is None and dsink is None
            ), "Fused backward doesn't support sinks."
            flash_attn_fused_backward(
                do,
                q,
                k,
                v,
                out,
                softmax_lse,
                dq,
                dk,
                dv,
                dbias,
                softmax_scale,
                alibi_slopes,
                causal,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                dropout_p=dropout_p,
                philox_seed=philox_seed,
                philox_offset=philox_offset,
                USE_INT64_STRIDES=_USE_INT64_STRIDES,
            )
        else:
            flash_attn_onekernel_backward(
                do,
                q,
                k,
                v,
                out,
                softmax_lse,
                dq,
                dk,
                dv,
                dbias,
                softmax_scale,
                alibi_slopes,
                causal,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                dropout_p=dropout_p,
                philox_seed=philox_seed,
                philox_offset=philox_offset,
                USE_INT64_STRIDES=_USE_INT64_STRIDES,
                sink=sink,
                dsink=dsink,
                sliding_window=sliding_window,
            )
    return None


class _FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_softmax,
        sink,
        is_grad_enabled,
        config=None,
        implementation=None,
    ):
        implementation = _resolve_implementation(implementation)
        ctx.implementation = implementation
        is_grad = is_grad_enabled and any(
            x is not None and x.requires_grad for x in [q, k, v, sink]
        )
        softmax_scale = _get_softmax_scale(q, softmax_scale)
        head_size_og = q.size(3)
        ctx.head_sizes = (q.shape[-1], k.shape[-1], v.shape[-1])
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, philox_seed, philox_offset, rng_state = (
            _flash_attn_forward(
                q,
                k,
                v,
                dropout_p,
                softmax_scale,
                causal=causal,
                window_size_left=int(window_size[0]),
                window_size_right=int(window_size[1]),
                bias=bias,
                alibi_slopes=alibi_slopes,
                # Padding inside autograd.Function.forward can clear requires_grad.
                return_lse=return_lse or is_grad,
                return_softmax=return_softmax and dropout_p > 0,
                max_seqlen_q=q.shape[1],
                max_seqlen_k=k.shape[1],
                sink=sink,
                config=config,
                implementation=implementation,
            )
        )

        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, sink)
            ctx.rng_state = rng_state
            ctx.philox_seed = philox_seed
            ctx.philox_offset = philox_offset
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.bias = bias
            ctx.window_size = window_size
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic

        out = out_padded[..., :head_size_og]
        return _pack_attn_returns(out, softmax_lse, S_dmask, return_lse, return_softmax)

    @staticmethod
    def backward(ctx, do, *args):
        q, k, v, out, softmax_lse, sink = ctx.saved_tensors
        bias = ctx.bias
        dbias = torch.empty_like(bias) if bias is not None else None
        dq, dk, dv = torch.zeros_like(q), torch.empty_like(k), torch.empty_like(v)
        dsink = (
            torch.zeros_like(sink, dtype=torch.float32) if sink is not None else None
        )
        head_size_v_og = do.size(3)
        do_padded = do
        if head_size_v_og % 8 != 0:
            do_padded = torch.nn.functional.pad(do, [0, 8 - head_size_v_og % 8])
        _flash_attn_backward(
            do_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            dbias,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            int(ctx.window_size[0]),
            int(ctx.window_size[1]),
            ctx.alibi_slopes,
            ctx.deterministic,
            max_seqlen_q=q.shape[1],
            max_seqlen_k=k.shape[1],
            philox_seed=ctx.philox_seed,
            philox_offset=ctx.philox_offset,
            rng_state=ctx.rng_state,
            sink=sink,
            dsink=dsink,
            implementation=ctx.implementation,
        )

        dq = dq[..., : ctx.head_sizes[0]]
        dk = dk[..., : ctx.head_sizes[1]]
        dv = dv[..., : ctx.head_sizes[2]]
        return (
            dq,
            dk,
            dv,
            None,  # dropout_p
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            dbias,
            None,  # alibi_slopes
            None,  # deterministic
            None,  # return_lse
            None,  # return_softmax
            dsink,
            None,  # is_grad_enabled
            None,  # config
            None,  # implementation
        )


def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    bias=None,
    alibi_slopes=None,
    deterministic=True,
    return_lse=False,
    return_attn_probs=False,
    sink=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    config: dict[str, any] | None = None,
    backend: Literal["triton", "gluon"] | None = "triton",
    *,
    q_mx_scale: torch.Tensor | None = None,
    k_mx_scale: torch.Tensor | None = None,
    v_mx_scale: torch.Tensor | None = None,
    mx_p_scale: int = 127,
    q_block_descale: torch.Tensor | None = None,
    k_block_descale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    p_scale: float = 1.0,
    implementation: Literal["default", "dao_ai"] | None = None,
):
    """dropout_p should be set to 0.0 during evaluation
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k: (batch_size, seqlen, nheads_k, headdim)
        v: (batch_size, seqlen, nheads_k, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim_q).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        bias: (seqlen_q, seqlen_k)
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_lse: bool. Whether to return the log-sum-exp of each attention row.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
        sink: (nheads,), attention sink scores (one per Q head), or None
        q_descale, k_descale, v_descale: optional fp8 dequant scalars, honored only
            by the "gluon" backend when q/k/v are fp8. Shapes (batch, num_q_heads)
            for q and (batch, num_k_heads) for k/v; the output is fp32.
        implementation: "default" or "dao_ai"; None uses mha_set_impl's default.
            The selected implementation is retained for backward.
        backend: "triton" (default) or "gluon". The "gluon" backend runs the
            forward-only gfx950 Gluon kernel and supports the base feature set
            plus FP8, positional encoding, attention sink, a left sliding window
            and return_lse/return_attn_probs (no dropout/bias/alibi, no right
            window and no backward pass). For FP8, pass pre-quantized fp8 q/k/v
            with q_descale/k_descale/v_descale. Note that the Gluon backend fills
            in S_dmask even at dropout_p == 0, where the Triton backend leaves it
            zeroed.
        q_mx_scale, k_mx_scale, v_mx_scale: keyword-only e8m0 scales for MXFP8
            q/k/v. When all three are set, this call runs the gfx950 MXFP8 Triton
            kernel and does not enter the default Triton or Gluon path. Each scale
            is shaped (batch, seqlen/32, nheads, headdim/32). q/k/v stay in
            (batch, seqlen, nheads, headdim) and are pre-quantized e4m3. The
            output is bf16. This mode is forward-only and rejects dropout, bias,
            sink, sliding window, and backend="gluon". Leaving these arguments
            unset keeps the existing behavior.
        mx_p_scale: keyword-only softmax-probability scale for the MXFP8 path.
            Defaults to 127. It is only used when the MXFP8 scales are set.
        q_block_descale, k_block_descale, v_scale: keyword-only. When all three
            are set, this call runs the block-scale FP8 Triton kernel and does
            not enter the default Triton or Gluon path. q_block_descale is
            (batch, num_q_heads, cdiv(seqlen_q, 64)) and k_block_descale is
            (batch, num_k_heads, cdiv(seqlen_k, 64)), one fp32 descale per 64
            tokens. v_scale is a single fp32 tensor scale. q/k/v are
            pre-quantized fp8 in the usual (batch, seqlen, nheads, headdim)
            layout, and the output is bf16. This mode is forward-only and rejects
            dropout, bias, alibi, sink, sliding window, return_attn_probs, and
            backend="gluon". Leaving these arguments unset keeps the existing behavior.
        p_scale: keyword-only softmax-probability scale for the block-scale
            path. Defaults to 1.0. It is only used when the block scales are set.
        config: optional Triton launch parameters. For dense FP16 D64 non-causal
            inference, INFERENCE_MODE="omit_lse" skips the output clear and
            unrequested log-sum-exp. "omit_lse_int32" also uses 32-bit offsets
            when the padded address range fits. Both require equal Q/K/V shapes,
            no dropout, window, bias, sink or gradient, and return_lse=False.
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_lse=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    if (
        q_mx_scale is not None
        or k_mx_scale is not None
        or v_mx_scale is not None
        or mx_p_scale != 127
    ):
        if _resolve_backend(backend) == "gluon":
            raise ValueError("MXFP8 attention is supported on the triton backend only.")
        # Resolve first: it applies the mha_set_impl default and rejects unknown values.
        if _resolve_implementation(implementation) == "dao_ai":
            raise ValueError(
                "MXFP8 attention is not supported by the dao_ai implementation."
            )
        if q_mx_scale is None or k_mx_scale is None or v_mx_scale is None:
            raise ValueError(
                "MXFP8 attention requires q_mx_scale, k_mx_scale, and v_mx_scale."
            )
        if any(
            tensor is not None and getattr(tensor, "requires_grad", False)
            for tensor in (q, k, v, q_mx_scale, k_mx_scale, v_mx_scale)
        ):
            raise RuntimeError(
                "MXFP8 attention on flash_attn_func is forward-only. "
                "dq/dk/dv cannot be attached to fp8 q/k/v."
            )
        if dropout_p:
            raise ValueError("MXFP8 attention does not support dropout.")
        if bias is not None:
            raise ValueError("MXFP8 attention does not support bias.")
        if sink is not None:
            raise ValueError("MXFP8 attention does not support sink.")
        if int(window_size[0]) != -1 or int(window_size[1]) != -1:
            raise ValueError("MXFP8 attention does not support sliding window.")
        from aiter.ops.triton.attention.mxfp8_attention import (
            mxfp8_attention_forward,
        )

        out, softmax_lse, exp_scores = mxfp8_attention_forward(
            q,
            k,
            v,
            q_scale=q_mx_scale,
            k_scale=k_mx_scale,
            v_scale=v_mx_scale,
            p_scale=mx_p_scale,
            sm_scale=_get_softmax_scale(q, softmax_scale),
            alibi_slopes=alibi_slopes,
            causal=causal,
            return_softmax=return_attn_probs,
            layout="bshd",
        )
        return _pack_attn_returns(
            out.detach(),
            softmax_lse,
            exp_scores,
            return_lse,
            return_attn_probs,
        )

    if (
        q_block_descale is not None
        or k_block_descale is not None
        or v_scale is not None
        or p_scale != 1.0
    ):
        if _resolve_backend(backend) == "gluon":
            raise ValueError(
                "Block-scale FP8 attention is supported on the triton backend only."
            )
        # Resolve first: it applies the mha_set_impl default and rejects unknown values.
        if _resolve_implementation(implementation) == "dao_ai":
            raise ValueError(
                "Block-scale FP8 attention is not supported by the dao_ai implementation."
            )
        from aiter.ops.triton.attention.block_scale_fp8_attention import (
            block_scale_fp8_attention,
        )

        return block_scale_fp8_attention(
            q,
            k,
            v,
            q_block_descale,
            k_block_descale,
            v_scale,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            bias=bias,
            alibi_slopes=alibi_slopes,
            return_lse=return_lse,
            return_attn_probs=return_attn_probs,
            sink=sink,
            p_scale=p_scale,
        )

    backend = _resolve_backend(backend)
    if backend == "gluon" and implementation is not None:
        raise ValueError("implementation is only supported by the Triton backend")
    implementation = _resolve_implementation(implementation)
    _LOGGER.info(
        "FLASH_ATTN [%s]:  q=%s  k=%s  v=%s",
        backend,
        tuple(q.shape),
        tuple(k.shape),
        tuple(v.shape),
    )

    if backend == "gluon":
        with torch.cuda.device(q.get_device()):
            check_gluon_forward_support(
                dropout_p=dropout_p,
                bias=bias,
                alibi_slopes=alibi_slopes,
            )
            softmax_scale = _get_softmax_scale(q, softmax_scale)
            out, softmax_lse, s_dmask = _gluon_flash_attn_forward(
                q,
                k,
                v,
                softmax_scale,
                causal=causal,
                window_size=window_size,
                return_lse=return_lse,
                return_softmax=return_attn_probs,
                max_seqlen_q=q.shape[1],
                max_seqlen_k=k.shape[1],
                descale_q=q_descale,
                descale_k=k_descale,
                descale_v=v_descale,
                sink=sink,
                config=config,
            )
        return _pack_attn_returns(
            out, softmax_lse, s_dmask, return_lse, return_attn_probs
        )

    return _FlashAttnFunc.apply(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_attn_probs,
        sink,
        torch.is_grad_enabled(),
        config,
        implementation,
    )


class _FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_softmax,
        block_table,
        out,
        sink,
        is_grad_enabled,
        config=None,
        implementation=None,
    ):
        implementation = _resolve_implementation(implementation)
        ctx.implementation = implementation
        is_grad = is_grad_enabled and any(
            x is not None and x.requires_grad for x in [q, k, v, sink]
        )
        softmax_scale = _get_softmax_scale(q, softmax_scale)
        head_size_og = q.size(2)
        ctx.head_sizes = (q.shape[-1], k.shape[-1], v.shape[-1])
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, philox_seed, philox_offset, rng_state = (
            _flash_attn_forward(
                q,
                k,
                v,
                dropout_p,
                softmax_scale,
                causal=causal,
                window_size_left=int(window_size[0]),
                window_size_right=int(window_size[1]),
                bias=bias,
                alibi_slopes=alibi_slopes,
                return_lse=return_lse,
                return_softmax=return_softmax and dropout_p > 0.0,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                sink=sink,
                config=config,
                implementation=implementation,
            )
        )
        if is_grad:
            ctx.save_for_backward(
                q, k, v, out_padded, softmax_lse, cu_seqlens_q, cu_seqlens_k, sink
            )
            ctx.max_seqlen_q = max_seqlen_q
            ctx.max_seqlen_k = max_seqlen_k
            ctx.rng_state = rng_state
            ctx.philox_seed = philox_seed
            ctx.philox_offset = philox_offset
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.bias = bias
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
        out = out_padded[..., :head_size_og]

        return _pack_attn_returns(out, softmax_lse, S_dmask, return_lse, return_softmax)

    @staticmethod
    def backward(ctx, do, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, sink = ctx.saved_tensors
        dq, dk, dv = torch.zeros_like(q), torch.empty_like(k), torch.empty_like(v)
        bias = ctx.bias
        dbias = torch.empty_like(bias) if bias is not None else None
        dsink = (
            torch.zeros_like(sink, dtype=torch.float32) if sink is not None else None
        )
        head_size_og = do.size(2)
        do_padded = do
        if head_size_og % 8 != 0:
            do_padded = torch.nn.functional.pad(do, [0, 8 - head_size_og % 8])
        _flash_attn_backward(
            do_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            dbias,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            int(ctx.window_size[0]),
            int(ctx.window_size[1]),
            ctx.alibi_slopes,
            ctx.deterministic,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            philox_seed=ctx.philox_seed,
            philox_offset=ctx.philox_offset,
            rng_state=ctx.rng_state,
            sink=sink,
            dsink=dsink,
            implementation=ctx.implementation,
        )

        dq = dq[..., : ctx.head_sizes[0]]
        dk = dk[..., : ctx.head_sizes[1]]
        dv = dv[..., : ctx.head_sizes[2]]
        return (
            dq,
            dk,
            dv,
            None,  # cu_seqlens_q,
            None,  # cu_seqlens_k
            None,  # max_seqlen_q
            None,  # max_seqlen_k
            None,  # dropout_p
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            dbias,
            None,  # alibi_slopes
            None,  # deterministic
            None,  # return_lse
            None,  # return_softmax
            None,  # block_table
            None,  # out
            dsink,
            None,  # is_grad_enabled
            None,  # config
            None,  # implementation
        )


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_lse=False,
    return_attn_probs=False,
    block_table=None,
    out=None,
    sink=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    config: dict[str, any] | None = None,
    backend: Literal["triton", "gluon"] | None = "triton",
    *,
    implementation: Literal["default", "dao_ai"] | None = None,
):
    """dropout_p should be set to 0.0 during evaluation
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in K, V with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (total_q, nheads, headdim), where total_q = total number of query tokens in the batch.
        k: (total_k, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        v: (total_k, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        cu_seqlens_q: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into q.
        cu_seqlens_k: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into kv.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        bias: (seqlen_q, seqlen_k)
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_lse: bool. Whether to return the log-sum-exp of each attention row.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
        sink: (nheads,), attention sink scores (one per Q head), or None
        q_descale, k_descale, v_descale: optional fp8 dequant scalars, honored only
            by the "gluon" backend when q/k/v are fp8. Shapes (batch, num_q_heads)
            for q and (batch, num_k_heads) for k/v; the output is fp32.
        implementation: "default" or "dao_ai"; None uses mha_set_impl's default.
            The selected implementation is retained for backward.
        backend: "triton" (default) or "gluon". The "gluon" backend runs the
            forward-only gfx950 Gluon kernel and supports the base feature set
            plus FP8, positional encoding, attention sink, a left sliding window
            and return_lse/return_attn_probs (no dropout/bias/alibi, no right
            window and no backward pass). For FP8, pass pre-quantized fp8 q/k/v
            with q_descale/k_descale/v_descale. Note that the Gluon backend fills
            in S_dmask even at dropout_p == 0, where the Triton backend leaves it
            zeroed.
    Return:
        out: (total, nheads, headdim).
        softmax_lse [optional, if return_lse=True]: (total_q, nheads). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    backend = _resolve_backend(backend)
    if backend == "gluon" and implementation is not None:
        raise ValueError("implementation is only supported by the Triton backend")
    implementation = _resolve_implementation(implementation)
    if (
        backend == "triton"
        and implementation == "dao_ai"
        and (block_table is not None or out is not None)
    ):
        raise NotImplementedError("dao_ai varlen does not support block_table or out")
    _LOGGER.info(
        "FLASH_ATTN_VARLEN [%s]:  q=%s  k=%s  v=%s",
        backend,
        tuple(q.shape),
        tuple(k.shape),
        tuple(v.shape),
    )

    if backend == "gluon":
        with torch.cuda.device(q.get_device()):
            check_gluon_forward_support(
                dropout_p=dropout_p,
                bias=bias,
                alibi_slopes=alibi_slopes,
                block_table=block_table,
            )
            softmax_scale = _get_softmax_scale(q, softmax_scale)
            attn_out, softmax_lse, s_dmask = _gluon_flash_attn_forward(
                q,
                k,
                v,
                softmax_scale,
                causal=causal,
                window_size=window_size,
                return_lse=return_lse,
                return_softmax=return_attn_probs,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                o=out,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                descale_q=q_descale,
                descale_k=k_descale,
                descale_v=v_descale,
                sink=sink,
                config=config,
            )
        return _pack_attn_returns(
            attn_out, softmax_lse, s_dmask, return_lse, return_attn_probs
        )

    return _FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_attn_probs,
        block_table,
        out,
        sink,
        torch.is_grad_enabled(),
        config,
        implementation,
    )


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | int | None = None,
    softmax_scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    num_splits: int = 0,
    rotary_cos: torch.Tensor | None = None,
    rotary_sin: torch.Tensor | None = None,
    cache_batch_idx: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    rotary_interleaved: bool = True,
    return_softmax_lse: bool = False,
):
    """
    This mirrors the public flash_attn v2 interface for KV cache using the AMD Triton backend.

    Args:
        q: (batch, seqlen_q, nheads_q, headdim)
        k_cache / v_cache: Either contiguous (batch, seqlen_cache, nheads_k, headdim) or paged
            (num_blocks, page_block_size, nheads_k, headdim) when block_table provided.
        k, v: Optional incremental tokens to append in-place (appended logically after existing cache).
        cache_seqlens: int or (batch,) current valid lengths per batch entry.
        softmax_scale: Optional override; defaults to 1/sqrt(headdim).
        causal: Apply causal masking.
        window_size: (left, right) local attention window; (-1,-1) = full.
        softcap: (float) currently must be 0.0 (backend limitation).
        num_splits: 0 or 1 only (backend limitation >1).
        rotary_cos/rotary_sin: Optional rotary embeddings (applied if provided) - interleaving flag unused here.
        cache_batch_idx/cache_leftpad: Optional indexing / left padding metadata.
            block_table: Optional paging table mapping logical blocks for paged KV cache.
        alibi_slopes: (nheads,) or (batch,nheads) bias slopes (currently ignored if provided - placeholder).
        rotary_interleaved: Flag kept for parity (currently forwarded as True constant to backend which ignores it).
            return_softmax_lse: If True returns (out, lse) else out.

    Returns:
        out (and optionally softmax_lse): (batch, seqlen_q, nheads_q, headdim)
    """
    # Feature guards / normalization
    if softcap != 0.0:
        raise NotImplementedError(
            "softcap != 0 not supported in v2 KV cache backend yet"
        )
    if num_splits not in (0, 1):
        raise NotImplementedError(
            "num_splits > 1 not supported in v2 KV cache backend yet"
        )

    softmax_scale = _get_softmax_scale(q, softmax_scale)

    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (k_cache.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )

    # Contiguity (align last dim contiguous requirement similar to v3 path assumptions)
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1

    out, softmax_lse = flash_attn_2.fwd_kvcache(
        q,
        k_cache,
        v_cache,
        k,
        v,
        cache_seqlens,
        rotary_cos,
        rotary_sin,
        cache_batch_idx,
        cache_leftpad,
        block_table,
        alibi_slopes,
        None,  # out tensor
        softmax_scale,
        causal,
        int(window_size[0]),
        int(window_size[1]),
        0.0,  # softcap (guarded)
        rotary_interleaved,
        num_splits,
    )
    return (out, softmax_lse) if return_softmax_lse else out
