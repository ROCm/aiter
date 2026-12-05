# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.build_targets import base_gfx_arch
from ..jit.utils.chip_info import get_gfx_runtime

FUSED_QKNORM_IDXRQKNORM_SUPPORTS_PACKED_SHUFFLE = True
FUSED_QKNORM_IDXRQKNORM_SUPPORTS_FP8_INDEX_Q = True

_FP8_E4M3_DTYPES = tuple(
    dt
    for dt in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
    )
    if dt is not None
)


_FP4 = ("mxfp4", "nvfp4")

# Targets with opus::fp32_to_fp8 (opus.hpp).
_FP8_CVT_GFX = ("gfx942", "gfx950", "gfx1200", "gfx1201", "gfx1250")


# The live arch, a constant to torch.compile (no graph break on the driver query).
@torch.compiler.assume_constant_result
def _gfx() -> str:
    return base_gfx_arch(get_gfx_runtime())


def _is_fp8_e4m3_tensor(t: Tensor | None) -> bool:
    return t is not None and t.dtype in _FP8_E4M3_DTYPES


@compile_ops(
    "module_fused_qknorm_idxrqknorm",
    fc_name="fused_qknorm_idxrqknorm",
    develop=True,
)
def _fused_qknorm_idxrqknorm_hip(
    qkv: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    cos_sin_cache: Tensor,
    positions: Tensor,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: Tensor | None,
    index_k_norm_weight: Tensor | None,
    num_index_heads: int,
    slot_mapping: Tensor | None,
    kv_cache_k: Tensor | None,
    kv_cache_v: Tensor | None,
    index_cache: Tensor | None,
    block_size: int,
    q_out: Tensor | None,
    index_q_out: Tensor | None,
    index_slot_mapping: Tensor | None,
    kv_cache_dtype: str = "auto",
    index_cache_dtype: str = "auto",
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
    asm_layout: bool = False,
    skip_index_branch: bool = False,
    qkv_partials: Tensor | None = None,
    check_only: bool = False,
) -> None:
    pass


def _take_deferred_front(qkv: Tensor):
    from .gemm_a8w8_qkv_front import take_deferred

    return take_deferred(qkv)


def _run_deferred_front(
    deferred,
    q_norm_weight,
    k_norm_weight,
    cos_sin_cache,
    positions,
    num_heads,
    num_kv_heads,
    rotary_dim,
    eps,
    index_q_norm_weight,
    index_k_norm_weight,
    num_index_heads,
    slot_mapping,
    kv_cache_k,
    kv_cache_v,
    index_cache,
    block_size,
    q_out,
    index_q_out,
    index_slot_mapping,
    kv_cache_dtype,
    index_cache_dtype,
    k_scale,
    v_scale,
    asm_layout,
    skip_index_branch,
) -> None:
    """Dispatch a parked fused QKV front. The chain kernel is the TP4 MiniMax-M3.1 head set with NVFP4 K / V / index-K
    pages; anything else cannot consume the parked activation (the QKV was never computed), so it raises.
    """
    from .gemm_a8w8_qkv_front import run_deferred

    if not (
        (num_heads, num_kv_heads, num_index_heads, rotary_dim) == (16, 1, 1, 64)
        and kv_cache_dtype == "nvfp4"
        and index_cache_dtype == "nvfp4"
        and not skip_index_branch
        and not asm_layout
        and block_size == 128
        and q_out is not None
        and index_q_out is not None
        and kv_cache_k is not None
        and kv_cache_v is not None
        and kv_cache_k.data_ptr() == kv_cache_v.data_ptr()
        and index_cache is not None
        and slot_mapping is not None
    ):
        raise RuntimeError(
            "fused_qknorm_idxrqknorm: a deferred QKV front (gemm_a8w8_qkv_front) serves only the 16/1/1-head, rot 64, "
            "NVFP4 K / V / index-K, block 128, non-asm-layout insert with q_out and index_q_out"
        )
    if index_slot_mapping is None:
        index_slot_mapping = slot_mapping
    # ``[pages, 2 * kv heads * 9216]`` uint8 pages (K side then V side) as the kernel's [pages, 2, 128, 72] views
    pages = kv_cache_k
    kv_pages = torch.as_strided(
        pages,
        (pages.shape[0], 2 * num_kv_heads, 128, 72),
        (pages.stride(0), 128 * 72, 72, 1),
    )
    run_deferred(
        deferred,
        q_norm_weight,
        k_norm_weight,
        index_q_norm_weight,
        index_k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        index_slot_mapping,
        kv_pages,
        index_cache.view(-1, 128, 72),
        k_scale,
        v_scale,
        q_out,
        index_q_out,
        num_heads,
        num_kv_heads,
        num_index_heads,
        eps,
    )


# ---- NVFP4 raw front ---------------------------------------------------------------------------
# The MiniMax-M3 TP4 NVFP4 insert (16 q / 1 kv / 1 index heads, head_dim 128, rotary 64, bf16) is
# launched eagerly at prefill sizes, where the generic entry's marshalling of 16 tensors through
# aiter_tensor_t costs about 20 us of host time per call. This front checks the operands of that one
# call shape in Python and hands raw device pointers and the stream to a second entry of the same
# module, for every token count; the C++ launcher then picks the prefill variant from
# AITER_FUSED_QKNORM_NVFP4_PREFILL_MIN_TOKENS tokens (default 2) and the generic kernel below it.
# Any other call (and any call the front declines) takes the generic path unchanged.
_NV_PF_ROW = (16 + 2 * 1 + 1 + 1) * 128  # qkv row, elements
_NV_PF_PAGE = 9216  # bytes of one K (or V) side of a 128-token NVFP4 page
_nv_pf_mod = None
_nv_pf_gfx950 = None


def _nvfp4_raw_front(
    qkv,
    q_norm_weight,
    k_norm_weight,
    cos_sin_cache,
    positions,
    eps,
    index_q_norm_weight,
    index_k_norm_weight,
    slot_mapping,
    kv_cache_k,
    kv_cache_v,
    index_cache,
    q_out,
    index_q_out,
    index_slot_mapping,
    k_scale,
    v_scale,
):
    """True when the call was handed to the raw entry."""
    global _nv_pf_mod, _nv_pf_gfx950
    n = qkv.shape[0]
    if n < 1:
        return False
    bf16 = torch.bfloat16
    if (
        qkv.dtype is not bf16
        or qkv.dim() != 2
        or qkv.shape[1] != _NV_PF_ROW
        or not qkv.is_contiguous()
        or cos_sin_cache.dtype is not bf16
        or cos_sin_cache.dim() != 2
        or cos_sin_cache.shape[1] != 64
        or not cos_sin_cache.is_contiguous()
        or positions.dtype is not torch.int64
        or positions.numel() != n
        or not positions.is_contiguous()
        or q_out is None
        or q_out.dtype is not bf16
        or q_out.numel() != n * 2048
        or not q_out.is_contiguous()
        or index_q_out is None
        or index_q_out.dtype is not torch.float8_e4m3fn
        or index_q_out.numel() != n * 128
        or not index_q_out.is_contiguous()
    ):
        return False
    for w in (q_norm_weight, k_norm_weight, index_q_norm_weight, index_k_norm_weight):
        if (
            w is None
            or w.dtype is not bf16
            or w.numel() != 128
            or not w.is_contiguous()
        ):
            return False
    for sl in (slot_mapping, index_slot_mapping):
        if (
            sl is None
            or sl.dtype is not torch.int64
            or sl.numel() != n
            or not sl.is_contiguous()
        ):
            return False
    if (
        kv_cache_k is None
        or kv_cache_v is None
        or kv_cache_k.data_ptr() != kv_cache_v.data_ptr()
        or kv_cache_k.dtype is not torch.uint8
        or kv_cache_k.dim() != 2
        or kv_cache_k.shape[1] != 2 * _NV_PF_PAGE
        or kv_cache_k.stride(1) != 1
        or kv_cache_k.stride(0) < 2 * _NV_PF_PAGE
        or kv_cache_k.stride(0) % 16
        or kv_cache_k.data_ptr() % 16
        or index_cache is None
        or index_cache.dtype is not torch.uint8
        or not index_cache.is_contiguous()
        or index_cache.numel() % _NV_PF_PAGE
        or index_cache.numel() // _NV_PF_PAGE < kv_cache_k.shape[0]
        or k_scale is None
        or v_scale is None
        or k_scale.dtype is not torch.float32
        or v_scale.dtype is not torch.float32
        or k_scale.numel() != 1
        or v_scale.numel() != 1
    ):
        return False
    dev = qkv.get_device()
    if dev < 0 or dev != torch.cuda.current_device():
        return False
    for t in (
        kv_cache_k,
        index_cache,
        k_scale,
        v_scale,
        q_out,
        index_q_out,
        cos_sin_cache,
        positions,
        slot_mapping,
        index_slot_mapping,
        q_norm_weight,
        k_norm_weight,
        index_q_norm_weight,
        index_k_norm_weight,
    ):
        if t.get_device() != dev:
            return False
    if _nv_pf_gfx950 is None:
        _nv_pf_gfx950 = get_gfx_runtime() == "gfx950"
    if not _nv_pf_gfx950:
        return False
    if _nv_pf_mod is None:
        from ..jit import core as jit_core

        if (
            jit_core.AITER_REBUILD
            and "module_fused_qknorm_idxrqknorm" not in jit_core.rebuilded_list
        ):
            return False  # the generic call below does the requested rebuild first
        try:
            module = jit_core.get_module("module_fused_qknorm_idxrqknorm")
        except ModuleNotFoundError:
            return False  # not built yet: the generic call below builds it
        if not hasattr(module, "fused_qknorm_nvfp4_raw"):
            return False  # a build older than the raw entry: the generic call serves it
        _nv_pf_mod = module
    _nv_pf_mod.fused_qknorm_nvfp4_raw(
        qkv.data_ptr(),
        q_out.data_ptr(),
        index_q_out.data_ptr(),
        q_norm_weight.data_ptr(),
        k_norm_weight.data_ptr(),
        index_q_norm_weight.data_ptr(),
        index_k_norm_weight.data_ptr(),
        cos_sin_cache.data_ptr(),
        positions.data_ptr(),
        slot_mapping.data_ptr(),
        index_slot_mapping.data_ptr(),
        kv_cache_k.data_ptr(),
        index_cache.data_ptr(),
        k_scale.data_ptr(),
        v_scale.data_ptr(),
        n,
        kv_cache_k.stride(0),
        eps,
        torch.cuda.current_stream(dev).cuda_stream,
    )
    return True


def fused_qknorm_idxrqknorm(
    qkv: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    cos_sin_cache: Tensor,
    positions: Tensor,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: Tensor | None = None,
    index_k_norm_weight: Tensor | None = None,
    num_index_heads: int = 0,
    slot_mapping: Tensor | None = None,
    kv_cache_k: Tensor | None = None,
    kv_cache_v: Tensor | None = None,
    index_cache: Tensor | None = None,
    block_size: int = 0,
    q_out: Tensor | None = None,
    index_q_out: Tensor | None = None,
    index_slot_mapping: Tensor | None = None,
    kv_cache_dtype: str = "auto",
    index_cache_dtype: str | None = None,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
    asm_layout: bool = False,
    skip_index_branch: bool = False,
    qkv_partials: Tensor | None = None,
    check_only: bool = False,
) -> None:
    # The main K/V caches are always passed as separate kv_cache_k / kv_cache_v
    # tensors. asm_layout selects the in-cache addressing: page-16 SHUFFLE
    # (asm_layout=True) vs plain page-128 (asm_layout=False, where kv_cache_k /
    # kv_cache_v are typically the key/value slices of a fused
    # [num_blocks, 2, block_size, num_kv_heads, head_dim] cache).
    # MXFP4 pages are uint8, 8704 B per 128 tokens: [128 x 64 B e2m1][128 x 4 B e8m0].
    # kv_cache_dtype="mxfp4": sparse insert only (pass skip_index_branch=True for a layer that
    #   reuses another layer's top-k); K/V are [num_pages, num_kv_heads, 8704], block_size 128,
    #   no k_scale/v_scale.
    # index_cache_dtype="mxfp4": index_cache is whole contiguous pages; only the index-K write
    #   changes.
    # kv_cache_dtype="nvfp4" + index_cache_dtype="nvfp4" (together; an index-less layer, skip_index_branch,
    #   passes index_cache_dtype "auto"): K, V and index-K are quantized to NVFP4 (e2m1 + one e4m3 scale per
    #   16 elements) straight into the pages, in the same pass as norm/RoPE. kv_cache_k and kv_cache_v are the
    #   same uint8 [num_pages, 2 * num_kv_heads * 9216] pages ([K data | K scale | V data | V scale]; K scale
    #   in MFMA lane order, V data in 32-bit words (8 tokens x 4 bit), V scale [group][token]), block_size 128,
    #   16 B aligned page stride and base; V is written by atomic and/or on 32-bit words, so no two tokens of one call
    #   may share a slot;
    #   index_cache is whole contiguous 9216 B pages ([128 x 64 B e2m1][128 x 8 B e4m3]); k_scale / v_scale are
    #   the fp32 [1] global scales of K and V (the index key has none; they must be positive). The
    #   rounding is that of the torch reference in op_tests/test_fused_qknorm_nvfp4.py, on gfx950's fp8 / fp4
    #   converts; nvfp4 (like mxfp4) is refused off gfx950.
    # q_out may be an e4m3 tensor (fp8 or uint8, insert mode): unit-scale e4m3 cast, saturating
    #   (+-inf too; NaN stays NaN), written instead of the bf16 q (as index_q_out).
    # qkv_partials: the FP32 [num_splits (2, 4 or 8), >= num_tokens, row] split-K partials of
    #   a bf16 qkv its GEMM left unreduced, any mode. They are summed as the gfx1250 split-K
    #   GEMM's reduce kernel does (FP32, split order, one round to nearest even) and the
    #   reduced row is written back into qkv: on gfx1250 only, in the op's own pass in insert
    #   mode with every qkv slot processed (no skip_index_branch), no fp4 cache and no fp8
    #   q_out; by a reduce kernel launched first otherwise (off gfx1250, every call).
    # Refused arguments raise RuntimeError before anything is launched; the generic C++
    #   entry checks the dtype, layout and device of every tensor the kernels read or write,
    #   and the size of each but the asm_layout index_cache (its capacity is the caller's, as
    #   are the slot_mapping and positions values). A parked QKV front and the raw NVFP4
    #   front below check their own operands instead.
    # check_only: run every check of the generic entry, launch nothing; a refusal raises
    #   ValueError (see fused_qknorm_idxrqknorm_supports).
    if index_cache_dtype is None:
        index_cache_dtype = (
            "fp8"
            if _is_fp8_e4m3_tensor(index_cache) or _is_fp8_e4m3_tensor(index_q_out)
            else "auto"
        )

    # A QKV projection parked by gemm_a8w8_qkv_front (its static tier is a fused one): the GEMM runs here, in the
    # same launch as the insert (1-64 rows) or ahead of the reduce-insert (65-128 rows). ``qkv`` is uncomputed.
    # A check_only call launches nothing and leaves the parked front where it is.
    deferred = None if check_only else _take_deferred_front(qkv)
    if deferred is not None:
        _run_deferred_front(
            deferred,
            q_norm_weight,
            k_norm_weight,
            cos_sin_cache,
            positions,
            num_heads,
            num_kv_heads,
            rotary_dim,
            eps,
            index_q_norm_weight,
            index_k_norm_weight,
            num_index_heads,
            slot_mapping,
            kv_cache_k,
            kv_cache_v,
            index_cache,
            block_size,
            q_out,
            index_q_out,
            index_slot_mapping,
            kv_cache_dtype,
            index_cache_dtype,
            k_scale,
            v_scale,
            asm_layout,
            skip_index_branch,
        )
        return

    if (
        kv_cache_dtype == "nvfp4"
        and index_cache_dtype == "nvfp4"
        and not skip_index_branch
        and not asm_layout
        and num_heads == 16
        and num_kv_heads == 1
        and num_index_heads == 1
        and rotary_dim == 64
        and block_size == 128
        # the raw entry launches, and reads qkv as it is
        and qkv_partials is None
        and not check_only
        # data_ptr() / get_device() in _nvfp4_raw_front cannot be traced: a torch.compile(fullgraph=True)
        # call must use the existing guarded HIP entry below (it has a fake/meta implementation for
        # tracing), the same restriction aiter/ops/triton/normalization/rmsnorm.py:83-85 documents.
        and not torch.compiler.is_compiling()
        and _nvfp4_raw_front(
            qkv,
            q_norm_weight,
            k_norm_weight,
            cos_sin_cache,
            positions,
            eps,
            index_q_norm_weight,
            index_k_norm_weight,
            slot_mapping,
            kv_cache_k,
            kv_cache_v,
            index_cache,
            q_out,
            index_q_out,
            index_slot_mapping,
            k_scale,
            v_scale,
        )
    ):
        return

    # opus has no fp4 conversion off gfx950 and no fp8 conversion on gfx1100/gfx115x: the
    # stores would silently write zeros. The arch is looked up only for such a store.
    refused = ValueError if check_only else RuntimeError
    if (kv_cache_dtype in _FP4 or index_cache_dtype in _FP4) and _gfx() != "gfx950":
        raise refused("fused_qknorm_idxrqknorm mxfp4/nvfp4 caches require gfx950")
    # The index cache and index_q_out are written only with the index branch processed,
    # the index cache in insert mode only. Per call: "auto" first (cheaper than startswith),
    # qkv.dtype read once.
    index_branch = num_index_heads > 0 and not skip_index_branch
    dt = qkv.dtype
    if (
        (
            kv_cache_k is not None
            and (
                (kv_cache_dtype != "auto" and kv_cache_dtype.startswith("fp8"))
                or (
                    index_branch
                    and index_cache_dtype != "auto"
                    and index_cache_dtype.startswith("fp8")
                )
            )
        )
        or (q_out is not None and q_out.dtype != dt)
        or (index_branch and index_q_out is not None and index_q_out.dtype != dt)
    ) and _gfx() not in _FP8_CVT_GFX:
        raise refused(
            f"an fp8 cache, q_out or index_q_out requires one of {_FP8_CVT_GFX}"
        )

    _fused_qknorm_idxrqknorm_hip(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        num_heads,
        num_kv_heads,
        rotary_dim,
        eps,
        index_q_norm_weight,
        index_k_norm_weight,
        num_index_heads,
        slot_mapping,
        kv_cache_k,
        kv_cache_v,
        index_cache,
        block_size,
        q_out,
        index_q_out,
        index_slot_mapping,
        kv_cache_dtype,
        index_cache_dtype,
        k_scale,
        v_scale,
        asm_layout,
        skip_index_branch,
        qkv_partials,
        check_only,
    )


def fused_qknorm_idxrqknorm_supports(*args, **kwargs) -> bool:
    """Whether fused_qknorm_idxrqknorm takes this call: the op's own checks, run with
    the same arguments, without launching anything (host only, no sync, no output). A
    caller that has another path asks this instead of restating the op's limits. Only a
    refusal answers False; a JIT build or module load failure raises. Eager only: under
    torch.compile (FakeTensor) the C++ checks do not run, so it can answer True for a
    call the op refuses. The answer is the generic entry's: a call that a parked QKV front
    (gemm_a8w8_qkv_front) or the raw NVFP4 front would serve is judged by those when it
    runs."""
    try:
        fused_qknorm_idxrqknorm(*args, **kwargs, check_only=True)
    except ValueError:
        return False
    return True
