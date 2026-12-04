# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os

import torch
import triton

from aiter.ops.triton._triton_kernels.fusions.fused_kv_cache import (
    _fused_qk_rope_cat_and_cache_mla_kernel as triton_fused_qk_rope_cat_and_cache_mla_kernel,
)
from aiter.ops.triton._triton_kernels.fusions.fused_kv_cache import (
    _fused_qk_rope_cosine_cache_llama_kernel,
)
from aiter.ops.triton._triton_kernels.fusions.fused_kv_cache import (
    _fused_qk_rope_reshape_and_cache_kernel as triton_fused_qk_rope_reshape_and_cache_kernel,
)

try:
    from aiter.ops.triton._gluon_kernels.gfx1250.fusions.fused_kv_cache import (
        _fused_qk_rope_cat_and_cache_mla_kernel as gluon_fused_qk_rope_cat_and_cache_mla_kernel,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.fusions.fused_kv_cache import (
        _fused_qk_rope_reshape_and_cache_kernel as gluon_fused_qk_rope_reshape_and_cache_kernel,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.fusions.fused_kv_cache import (
        _qpe_htile_kernel as gluon_qpe_htile_kernel,
    )
except:  # noqa: E722
    gluon_fused_qk_rope_cat_and_cache_mla_kernel = None
    gluon_fused_qk_rope_reshape_and_cache_kernel = None
    gluon_qpe_htile_kernel = None

from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.types import e4m3_dtype

_LOGGER = AiterTritonLogger()

DEVICE_ARCH = arch_info.get_arch()

_BLOCK_H_MIN_TOKENS = int(os.environ.get("AITER_FUSED_KV_CACHE_MIN_TOKENS", "128"))


def q_nope_prestored_supported() -> bool:
    """Return True when ``fused_qk_rope_cat_and_cache_mla`` accepts
    ``q_nope_prestored=True`` on this device.

    The option needs the gfx1250 Gluon head-tile kernel. A caller must also
    keep the wrapper's other limits for it: one KV head, one slot for each
    token (``len(slot_mapping) == B``, pure decode), no zero-filled decode
    outputs (``num_decode_toks_for_zeros == 0``) and a ``q_out`` that already
    holds q_nope.
    """
    return (
        DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
        and gluon_qpe_htile_kernel is not None
    )


def fused_qk_rope_cat_and_cache_mla_fake_tensor(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    pos: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_scale: torch.Tensor,
    is_neox: bool,
    num_decode_toks_for_zeros: int = 0,
    apply_scale: bool = True,
    q_out: torch.Tensor = None,
    decode_q_pe_out: torch.Tensor = None,
    k_pe_out: torch.Tensor = None,
    q_out_dtype: torch.dtype = None,
    shuffled_kv_cache: bool = False,
    upcast_operand: bool = False,
    q_nope_prestored: bool = False,
    seg_page_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, qh, d_nope = q_nope.shape
    _, _, d_pe = q_pe.shape
    bk, kh, dk_nope = k_nope.shape

    if q_out is None:
        q_out = torch.empty(
            (b, qh, d_nope + d_pe),
            dtype=q_out_dtype if q_out_dtype is not None else q_nope.dtype,
            device=q_nope.device,
        )

    if decode_q_pe_out is None:
        decode_q_pe_out = torch.empty(
            (num_decode_toks_for_zeros, qh, d_pe),
            dtype=q_nope.dtype,
            device=q_nope.device,
        )

    if k_pe_out is None:
        k_pe_out = torch.empty((bk, kh, d_pe), dtype=k_pe.dtype, device=k_pe.device)

    if num_decode_toks_for_zeros > 0:
        q_nope_zeros_out = torch.empty(
            (num_decode_toks_for_zeros, qh, dk_nope),
            dtype=q_nope.dtype,
            device=q_nope.device,
        )
    else:
        q_nope_zeros_out = torch.empty(
            (0, qh, dk_nope),
            dtype=q_nope.dtype,
            device=q_nope.device,
        )

    return q_out, decode_q_pe_out, k_pe_out, q_nope_zeros_out


@torch_compile_guard(gen_fake=fused_qk_rope_cat_and_cache_mla_fake_tensor)
def fused_qk_rope_cat_and_cache_mla(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    pos: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_scale: torch.Tensor,
    is_neox: bool,
    num_decode_toks_for_zeros: int = 0,
    apply_scale: bool = True,
    q_out: torch.Tensor = None,
    decode_q_pe_out: torch.Tensor = None,
    k_pe_out: torch.Tensor = None,
    q_out_dtype: torch.dtype = None,
    shuffled_kv_cache: bool = False,
    upcast_operand: bool = False,
    q_nope_prestored: bool = False,
    seg_page_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform RoPE on q_pe and k_pe and concat q_nope with q_pe and k_nope with k_pe along the last dimension
    the concatenated k_nope and k_pe are copied to kv_cache inplace

    Key parameters:
    - q_nope: Matrix X with shape (B, QH, D1).
    - q_pe: Matrix W with shape (B, QH, D2).
    - k_nope: Matrix X with shape (B_slot, KH, D1).
    - k_pe: Matrix W with shape (B_slot, KH, D2).
    - kv_cache: Matrix W with shape (B_cache, KH, D1 + D2).
    - slot_mapping: Matrix W with shape (B_slot, ).

    B is the number of decode tokens, B_slot is the number of prefill + decode tokens, B_cache is the max number of tokens of kv_cache
    QH must be multiple of KH

    - q_out: Optional pre-allocated output (B, QH, D1+D2). Required when
      ``q_nope_prestored=True``.
    - q_nope_prestored: When True, ``q_out[..., :D1]`` already holds q_nope
      (e.g. a bf16-absorb k-up GEMM wrote q_nope straight into q_out), so this
      op only ropes q_pe into ``q_out[..., D1:]`` and writes the KV cache,
      skipping the q_nope read/copy. Restrictions (asserted below): requires
      ``q_out`` is not None, a single KV head (KH==1, i.e. MLA), and the
      gfx1250 pure-decode MLA path; q_pe/KV results are bit-identical to the
      full path.
      Check ``q_nope_prestored_supported()`` before writing q_nope into ``q_out``.
    - seg_page_size: When > 0 (gfx1250 only, KH == 1), kv_cache is written as
      seg-packed pages of that many tokens, each [tokens x D1 nope | tokens x
      D2 rope], the layout of the gfx1250 asm MLA decode kernel. q_out may then
      be a strided view of a padded buffer.

    Models without a rotary embedding use fused_qk_cat_and_cache_mla instead.

    Returns (kv_cache is written in place for every slot >= 0 and not returned):
    - q_out: The output matrix with shape (B, QH, D1+D2).
    - decode_q_pe_out: The rotated q_pe of the first num_decode_toks_for_zeros tokens, shape (num_decode_toks_for_zeros, QH, D2).
    - k_pe_out: The rotated k_pe with shape (B_slot, KH, D2); rows whose slot is -1 are not written.
    - q_nope_zeros_out: Zeros with shape (num_decode_toks_for_zeros, QH, D1).
    """
    _LOGGER.info(
        "FUSED_QK_ROPE_CAT_AND_CACHE_MLA: q_nope=%s q_pe=%s k_nope=%s k_pe=%s pos=%s cos=%s sin=%s kv_cache=%s slot_mapping=%s",
        tuple(q_nope.shape),
        tuple(q_pe.shape),
        tuple(k_nope.shape),
        tuple(k_pe.shape),
        tuple(pos.shape),
        tuple(cos.shape),
        tuple(sin.shape),
        tuple(kv_cache.shape),
        tuple(slot_mapping.shape),
    )
    return _cat_and_cache_mla(
        q_nope,
        q_pe,
        k_nope,
        k_pe,
        kv_cache,
        slot_mapping,
        pos,
        cos,
        sin,
        k_scale,
        is_neox,
        num_decode_toks_for_zeros,
        apply_scale,
        q_out,
        decode_q_pe_out,
        k_pe_out,
        q_out_dtype,
        shuffled_kv_cache,
        upcast_operand,
        q_nope_prestored,
        seg_page_size,
    )


def fused_qk_cat_and_cache_mla_fake_tensor(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    num_decode_toks_for_zeros: int = 0,
    apply_scale: bool = True,
    q_out: torch.Tensor = None,
    decode_q_pe_out: torch.Tensor = None,
    k_pe_out: torch.Tensor = None,
    q_out_dtype: torch.dtype = None,
    shuffled_kv_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return fused_qk_rope_cat_and_cache_mla_fake_tensor(
        q_nope,
        q_pe,
        k_nope,
        k_pe,
        kv_cache,
        slot_mapping,
        None,
        None,
        None,
        k_scale,
        False,
        num_decode_toks_for_zeros=num_decode_toks_for_zeros,
        q_out=q_out,
        decode_q_pe_out=decode_q_pe_out,
        k_pe_out=k_pe_out,
        q_out_dtype=q_out_dtype,
    )


@torch_compile_guard(gen_fake=fused_qk_cat_and_cache_mla_fake_tensor)
def fused_qk_cat_and_cache_mla(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    num_decode_toks_for_zeros: int = 0,
    apply_scale: bool = True,
    q_out: torch.Tensor = None,
    decode_q_pe_out: torch.Tensor = None,
    k_pe_out: torch.Tensor = None,
    q_out_dtype: torch.dtype = None,
    shuffled_kv_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    fused_qk_rope_cat_and_cache_mla for models without a rotary embedding
    (e.g. Kimi-K3): the PE halves are copied through unrotated, and the q
    concat, the k concat, the k_scale quantization and the KV-cache write stay
    fused in one launch. Shapes and the remaining arguments are those of
    fused_qk_rope_cat_and_cache_mla.

    Not available on gfx1250: the gluon kernel stages cos/sin through TDM and
    has no NoPE form.

    Returns (kv_cache is written in place for every slot >= 0 and not returned):
    - q_out: cat(q_nope, q_pe) with shape (B, QH, D1+D2).
    - decode_q_pe_out: q_pe of the first num_decode_toks_for_zeros tokens, shape (num_decode_toks_for_zeros, QH, D2).
    - k_pe_out: A copy of k_pe with shape (B_slot, KH, D2); rows whose slot is -1 are not written.
    - q_nope_zeros_out: Zeros with shape (num_decode_toks_for_zeros, QH, D1).
    """
    assert DEVICE_ARCH not in ("gfx1250", "gfx1250-strict"), (
        "fused_qk_cat_and_cache_mla has no gfx1250 kernel; the gluon "
        "fused_qk_rope_cat_and_cache_mla kernel requires rope"
    )
    _LOGGER.info(
        "FUSED_QK_CAT_AND_CACHE_MLA: q_nope=%s q_pe=%s k_nope=%s k_pe=%s kv_cache=%s slot_mapping=%s",
        tuple(q_nope.shape),
        tuple(q_pe.shape),
        tuple(k_nope.shape),
        tuple(k_pe.shape),
        tuple(kv_cache.shape),
        tuple(slot_mapping.shape),
    )
    return _cat_and_cache_mla(
        q_nope,
        q_pe,
        k_nope,
        k_pe,
        kv_cache,
        slot_mapping,
        None,
        None,
        None,
        k_scale,
        False,
        num_decode_toks_for_zeros,
        apply_scale,
        q_out,
        decode_q_pe_out,
        k_pe_out,
        q_out_dtype,
        shuffled_kv_cache,
        False,
    )


def _cat_and_cache_mla(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    pos: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    k_scale: torch.Tensor,
    is_neox: bool,
    num_decode_toks_for_zeros: int,
    apply_scale: bool,
    q_out: torch.Tensor | None,
    decode_q_pe_out: torch.Tensor | None,
    k_pe_out: torch.Tensor | None,
    q_out_dtype: torch.dtype | None,
    shuffled_kv_cache: bool,
    upcast_operand: bool,
    q_nope_prestored: bool = False,
    seg_page_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared launch for both entry points; pos=cos=sin=None is the NoPE form."""
    apply_rope = cos is not None
    if seg_page_size > 0:
        assert (
            DEVICE_ARCH in ("gfx1250", "gfx1250-strict") and apply_rope
        ), "seg-packed KV pages are only written by the gfx1250 gluon rope kernel"
        assert not shuffled_kv_cache, "seg-packed and shuffled KV layouts are exclusive"
        assert (
            kv_cache.dim() == 3 and kv_cache.shape[1] == 1
        ), "seg-packed KV pages need a (tokens, 1, D) single-head kv_cache"
        # The writer packs nope then rope with element offsets from the page
        # base, so a token stride larger than D stores past the view.
        assert (
            kv_cache.is_contiguous()
        ), "seg-packed pages need a contiguous (tokens, 1, D) kv_cache"
        assert (
            kv_cache.shape[0] % seg_page_size == 0
        ), "seg-packed kv_cache must hold whole pages"

    b, qh, d_nope = q_nope.shape
    b2, qh2, d_pe = q_pe.shape
    bk, kh, dk_nope = k_nope.shape
    bk2, kh2, dk2 = k_pe.shape
    kv_cache_dtype = kv_cache.dtype
    d_freq = cos.shape[-1] if apply_rope else d_pe
    assert kv_cache_dtype in [
        torch.bfloat16,
        e4m3_dtype,
        torch.uint8,
    ], "KV cache dtype must be BF16, FP8 or packed FP4"

    block_size = 1
    SCALE_K_WIDTH_NOPE = 4
    SCALE_K_WIDTH_ROPE = 4
    if kv_cache_dtype == torch.uint8:
        assert shuffled_kv_cache, "shuffle_kv_cache must be True for FP4 KV cache"
        _b_cache, h_cache, block_size, d_cache = kv_cache.shape
        SCALE_K_LORA = d_nope // 16
        SCALE_K_ROPE = d_pe // 16
        SCALE_K_WIDTH_NOPE = (
            min(16, triton.next_power_of_2(SCALE_K_LORA))
            if SCALE_K_LORA >= 4
            else SCALE_K_LORA
        )
        SCALE_K_WIDTH_ROPE = (
            min(16, triton.next_power_of_2(SCALE_K_ROPE))
            if SCALE_K_ROPE >= 4
            else SCALE_K_ROPE
        )
    else:
        if shuffled_kv_cache:
            _b_cache, h_cache, block_size, d_cache = kv_cache.shape
        else:
            _b_cache, h_cache, d_cache = kv_cache.shape
    (b_slot,) = slot_mapping.shape

    # allow bk >= b to support prefill + decode mixed scenario
    assert (
        b == b2 and bk == bk2 and b_slot <= bk and b <= bk
    ), "Q batch dimensions should be identical (b == b2), K batch dimensions should be identical (bk == bk2), slot_mapping should not exceed K batch size (b_slot <= bk), and Q batch should not exceed K batch (b <= bk)"
    assert qh == qh2, "Q head should be identical"
    assert kh == kh2 == h_cache, "K head should be identical"
    assert d_pe == dk2, "D dimension of q_pe and k_pe should be identical"
    assert d_nope == dk_nope, "D dimension of q_nope and k_nope should be identical"
    if kv_cache.dtype == torch.uint8:
        assert (
            (d_nope + d_pe) // 2 + (d_nope + d_pe) // 16
        ) == d_cache, "The D dimension of kv_cache should be (d_nope + d_rope) // 2 + (d_nope + d_rope) // 16 for FP4 KV cache"
    else:
        assert (
            dk_nope + d_pe == d_cache
        ), "D dimension of k_nope and k_pe should be summed up to be the D dimension of kv_cache"
    assert qh % kh == 0, "Q heads must be multiple of H heads"
    assert (d_freq == d_pe // 2) or (
        d_freq == d_pe
    ), "cos/sin last dim should be the same or half of the qk last dim"
    assert (
        0 <= num_decode_toks_for_zeros <= b
    ), "num_decode_toks_for_zeros must be in [0, B]: only the B decode tokens have q"
    if isinstance(k_scale, torch.Tensor):
        assert k_scale.numel() == 1, "k_scale should be a single-element torch.Tensor"
    reuse_freqs_front_part = d_freq == d_pe // 2
    assert not (q_nope_prestored and q_out is None), (
        "q_nope_prestored requires a q_out that already holds q_nope in "
        "q_out[..., :d_nope]"
    )

    if q_out is None:
        q_out = torch.empty(
            (b, qh, d_nope + d_pe),
            dtype=q_out_dtype if q_out_dtype is not None else q_nope.dtype,
            device=q_nope.device,
        )
    else:
        b_q_out, qh_q_out, d_q_out = q_out.shape
        assert (
            b == b_q_out and qh == qh_q_out and d_nope + d_pe == d_q_out
        ), "q_out shape mismatch"

    if decode_q_pe_out is None:
        decode_q_pe_out = torch.empty(
            (num_decode_toks_for_zeros, qh, d_pe),
            dtype=q_nope.dtype,
            device=q_nope.device,
        )
    else:
        b_decode_q_pe_out, qh_decode_q_pe_out, d_decode_q_pe_out = decode_q_pe_out.shape
        assert (
            num_decode_toks_for_zeros == b_decode_q_pe_out
            and qh == qh_decode_q_pe_out
            and d_pe == d_decode_q_pe_out
        ), "decode_q_pe_out shape mismatch"

    if k_pe_out is None:
        k_pe_out = torch.empty((bk, kh, d_pe), dtype=k_pe.dtype, device=k_pe.device)
    else:
        b_k_pe_out, hk_k_pe_out, d_k_pe_out = k_pe_out.shape
        assert (
            bk == b_k_pe_out and kh == hk_k_pe_out and d_pe == d_k_pe_out
        ), "k_pe_out shape mismatch, expected (bk, kh, d_pe)"

    q_nope_zeros_out = torch.empty(
        (num_decode_toks_for_zeros, qh, d_nope),
        dtype=q_nope.dtype,
        device=q_nope.device,
    )

    if shuffled_kv_cache:
        kv_cache_stride_b = kv_cache.stride(0)
        kv_cache_stride_h = kv_cache.stride(1)
        kv_cache_stride_d = kv_cache.stride(3)
    else:
        kv_cache_stride_b = kv_cache.stride(0)
        kv_cache_stride_h = kv_cache.stride(1)
        kv_cache_stride_d = kv_cache.stride(2)

    assert (
        kv_cache_stride_d == 1
    ), "The stride of the last dimension of KV cache must be 1"

    if q_nope_prestored:
        # q_nope already lives in q_out[..., :d_nope] (written there in the q_out
        # dtype by its producer, e.g. a bf16-absorb GEMM with an fp8 epilogue).
        # gfx1250 pure-decode MLA ropes only q_pe (head-tiled) and writes the KV
        # cache, reusing the full-rope kernel's gluon rope + _store_mla_kv_cache so
        # q_pe and the KV cache are bit-identical to the full-rope path.
        assert kh == 1, "q_nope_prestored supports a single KV head (MLA) only"
        assert (
            q_nope_prestored_supported()
            and b_slot == b
            and num_decode_toks_for_zeros == 0
        ), "q_nope_prestored is currently supported on gfx1250 pure-decode MLA only"
        BLOCK_H_HT = 16
        H_TILES_HT = triton.cdiv(qh, BLOCK_H_HT)
        gluon_qpe_htile_kernel[(b * H_TILES_HT,)](
            q_pe,
            k_nope,
            k_pe,
            pos,
            cos,
            sin,
            q_out,
            k_pe_out,
            kv_cache,
            slot_mapping,
            b,
            b_slot,
            *q_pe.stride(),
            *k_nope.stride(),
            *k_pe.stride(),
            pos.stride(0),
            cos.stride(0),
            cos.stride(-1),
            *q_out.stride(),
            *k_pe_out.stride(),
            kv_cache_stride_b,
            kv_cache_stride_h,
            kv_cache_stride_d,
            k_scale_ptr=k_scale,
            QH=qh,
            KH=kh,
            H_TILES=H_TILES_HT,
            BLOCK_H=BLOCK_H_HT,
            REUSE_FREQS_FRONT_PART=reuse_freqs_front_part,
            IS_NEOX=is_neox,
            BLOCK_D_nope=d_nope,
            BLOCK_D_pe=d_pe,
            BLOCK_D_HALF_pe=d_pe // 2,
            BLOCK_SIZE=block_size,
            SHUFFLED_KV_CACHE=shuffled_kv_cache,
            SCALE_K_WIDTH_NOPE=SCALE_K_WIDTH_NOPE,
            SCALE_K_WIDTH_ROPE=SCALE_K_WIDTH_ROPE,
            HAVE_K_SCALE=(k_scale is not None and apply_scale),
            UPCAST_OPERAND=upcast_operand,
            SEG_PAGE_SIZE=seg_page_size,
            num_warps=1,
        )
        return q_out, decode_q_pe_out, k_pe_out, q_nope_zeros_out

    n_pid = b * qh + (b_slot - b) * kh
    grid = (n_pid, 1, 1)
    extra_kernel_kwargs = {}
    if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
        _kernel = gluon_fused_qk_rope_cat_and_cache_mla_kernel
        extra_kernel_kwargs["SEG_PAGE_SIZE"] = seg_page_size
    else:
        _kernel = triton_fused_qk_rope_cat_and_cache_mla_kernel

    # The kernel never dereferences these when APPLY_ROPE is False.
    pos_stride_b = pos.stride(0) if apply_rope else 0
    cos_stride_b = cos.stride(0) if apply_rope else 0
    cos_stride_d = cos.stride(-1) if apply_rope else 0

    _kernel[grid](
        q_nope,
        q_pe,
        k_nope,
        k_pe,
        pos,
        cos,
        sin,
        q_out,
        decode_q_pe_out,
        k_pe_out,
        q_nope_zeros_out,
        kv_cache,
        slot_mapping,
        b,
        b_slot,
        num_decode_toks_for_zeros,
        *q_nope.stride(),
        *q_pe.stride(),
        *k_nope.stride(),
        *k_pe.stride(),
        pos_stride_b,
        cos_stride_b,
        cos_stride_d,
        *q_out.stride(),
        *decode_q_pe_out.stride(),
        *k_pe_out.stride(),
        *q_nope_zeros_out.stride(),
        kv_cache_stride_b,
        kv_cache_stride_h,
        kv_cache_stride_d,
        k_scale_ptr=k_scale,
        QH_PER_KH=qh // kh,
        QH=qh,
        KH=kh,
        REUSE_FREQS_FRONT_PART=reuse_freqs_front_part,
        IS_NEOX=is_neox,
        BLOCK_D_nope=d_nope,
        BLOCK_D_pe=d_pe,
        BLOCK_D_HALF_pe=d_pe // 2,
        BLOCK_SIZE=block_size,
        SHUFFLED_KV_CACHE=shuffled_kv_cache,
        SCALE_K_WIDTH_NOPE=SCALE_K_WIDTH_NOPE,
        SCALE_K_WIDTH_ROPE=SCALE_K_WIDTH_ROPE,
        OUTPUT_Q_NOPE_ZEROS_AND_Q_PE=(num_decode_toks_for_zeros > 0),
        HAVE_K_SCALE=(k_scale is not None and apply_scale),
        UPCAST_OPERAND=upcast_operand,
        APPLY_ROPE=apply_rope,
        num_warps=1,
        **extra_kernel_kwargs,
    )

    return q_out, decode_q_pe_out, k_pe_out, q_nope_zeros_out


def fused_qk_rope_reshape_and_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    pos: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    is_neox: bool,
    flash_layout: bool,
    apply_scale: bool = True,
    offs: torch.Tensor = None,
    q_out: torch.Tensor = None,
    k_out: torch.Tensor = None,
    output_zeros: bool = True,
    zeros_out: torch.Tensor = None,
    upcast_operand: bool = False,
):
    """
    Perform RoPE on q and k and along the last dimension and copy k and v into key_cache and value_cache inplace

    Key parameters:
    - q: shape (T, QH, D).
    - k: shape (T, KH, D).
    - v: shape (T, KH, D).
    - if flash_layout:
    -     key_cache: shape (T_cache, block_size, KH, D).
    -     value_cache: shape (T_cache, block_size, KH, D).
    - else:
    -     key_cache: shape (T_cache, KH, D // x, block_size, x).
    -     value_cache: shape (T_cache, KH, D, block_size).
    - KV cache dtype uint8 (NVFP4, always the shuffled layout; block_size 64, 128 or a multiple of 128):
    -     key_cache: shape (T_cache, KH, block_size, D // 2 + D // 16).
    -     value_cache: same as key_cache (NVFP4 V), or, for A8K4V8 (NVFP4 K, FP8 V),
    -         FP8 (e4m3) in the shuffled layout (T_cache, KH, block_size // 16, D, 16).
    -     A8K4V8 is selected by the dtypes (uint8 key_cache, FP8 value_cache). K is
    -     NVFP4-quantized per 16 values after dividing by k_scale; V is divided by
    -     v_scale and cast to FP8, so the attention side reads it with v_descale = v_scale
    -     and k_descale = 1 (pass k_scale=None or 1).
    - slot_mapping: shape (T_slot, ).

    T is the number of decode tokens, T_cache * block_size is the max number of tokens of kv_cache
    QH must be multiple of KH

    Returns:
    - q_out: same shape as input q.
    - k_out: same shape as input k.
    - key_cache: same shape as input key_cache (inplace).
    - value_cache: same shape as input value_cache (inplace).
    - zeros_out: same shape as input q.
    """
    _LOGGER.info(
        "FUSED_QK_ROPE_RESHAPE_AND_CACHE: q=%s k=%s pos=%s cos=%s sin=%s key_cache=%s value_cache=%s slot_mapping=%s",
        tuple(q.shape),
        tuple(k.shape),
        tuple(pos.shape),
        tuple(cos.shape),
        tuple(sin.shape),
        tuple(key_cache.shape),
        tuple(value_cache.shape),
        tuple(slot_mapping.shape),
    )

    t, qh, d = q.shape
    tk, kh, dk = k.shape
    tv, vh, dv = v.shape
    kv_cache_dtype = key_cache.dtype
    assert kv_cache_dtype in [
        torch.bfloat16,
        e4m3_dtype,
        torch.uint8,
    ], "KV cache dtype must be BF16, FP8 or packed FP4"

    SCALE_K_WIDTH = 4
    x_cache = 8
    value_shuffle_layout = False
    # A8K4V8: NVFP4 K, FP8 V
    k4v8 = kv_cache_dtype == torch.uint8 and value_cache.dtype != torch.uint8
    max_embd_pos = cos.shape[0]
    d_freq = cos.shape[-1]
    if kv_cache_dtype == torch.uint8:
        # always shuffled
        t_cache, kh_cache, block_size, d_cache = key_cache.shape
        if k4v8:
            assert value_cache.dtype == e4m3_dtype and value_cache.ndim == 5, (
                "A8K4V8 (uint8 key_cache) needs an FP8 value_cache in the shuffled layout "
                f"(T_cache, KH, block_size // 16, D, 16), got {value_cache.dtype} {tuple(value_cache.shape)}"
            )
            t_cache_v, vh_cache, slot_chunk_v, d_cache_v, x_cache = value_cache.shape
            assert x_cache == 16 // value_cache.element_size()
            block_size_v = slot_chunk_v * x_cache
            value_shuffle_layout = True
        else:
            t_cache_v, vh_cache, block_size_v, d_cache_v = value_cache.shape
        assert block_size == block_size_v
        # the scales are preshuffled in min(128, page)-row groups, the data in 16-row tiles
        assert block_size >= 64 and (
            block_size <= 128 or block_size % 128 == 0
        ), f"NVFP4 KV cache needs block_size 64, 128 or a multiple of 128, got {block_size}"
        SCALE_K = dk // 16
        SCALE_K_WIDTH = (
            min(16, triton.next_power_of_2(SCALE_K)) if SCALE_K >= 4 else SCALE_K
        )
    else:
        if flash_layout:
            t_cache, block_size, kh_cache, dk_cache = key_cache.shape
            t_cache_v, block_size_v, vh_cache, dv_cache = value_cache.shape
            value_shuffle_layout = False
        else:
            t_cache, kh_cache, dkx_cache, block_size, x_cache = key_cache.shape
            if value_cache.ndim == 5:
                # value_cache shuffle: (num_blocks, num_kv_heads, block_size // x, head_size, x)
                t_cache_v, vh_cache, slot_chunk_v, dv_cache, x_v = value_cache.shape
                value_shuffle_layout = True
                block_size_v = slot_chunk_v * x_v
                assert block_size_v == block_size and x_v == x_cache, (
                    f"value_cache shuffle (T,KH,block_size//x,D,x) must match key: "
                    f"{block_size_v=} {block_size=} {x_v=} {x_cache=}"
                )
            else:
                t_cache_v, vh_cache, dv_cache, block_size_v = value_cache.shape
                value_shuffle_layout = False
    (t_slot,) = slot_mapping.shape

    assert (
        t == tk == tv and t <= t_slot
    ), f"Number of tokens should be identical for q, kand v. The number of tokens of slot_mapping should no more less that of q, k and v, {t=} {tk=} {tv=} {t_slot=}"
    assert (
        block_size == block_size_v
    ), f"block size should be identical for key_cache, and value_cache {block_size} {block_size_v}"
    assert (
        kh == vh == kh_cache == vh_cache
    ), "KV head should be identical for k, v, key_cache, and value_cache"
    assert (
        t_cache == t_cache_v
    ), "Number of tokens should be identical for key_cache, and value_cache"
    if kv_cache_dtype == torch.uint8:
        assert d == dk == dv, "D dimension should be identical for q, k, and v"
        if k4v8:
            assert d_cache_v == dv, "D dimension of the FP8 value_cache should be dv"
        else:
            assert (
                d_cache == d_cache_v
            ), "D dimension should be identical for key_cache and value_cache"
        assert (
            dk // 2 + dk // 16 == d_cache
        ), "D dimension of key_cache should be (dk // 2 + dk // 16) for FP4 KV cache"
    else:
        if flash_layout:
            assert (
                d == dk == dv == dk_cache == dv_cache
            ), "D dimension should be identical for q, k, and v"
        else:
            assert (
                d == dk == dv == dkx_cache * x_cache == dv_cache
            ), "D dimension should be identical for q, k, and v"
            assert x_cache == triton.next_power_of_2(
                x_cache
            ), "x_size should be power of 2"

    assert d == triton.next_power_of_2(d), "D dimension should be power of 2"
    assert block_size == triton.next_power_of_2(
        block_size
    ), "block_size should be power of 2"
    assert qh % kh == 0, "Q heads must be multiple of H heads"
    assert (d_freq == d // 2) or (
        d_freq == d
    ), "cos/sin last dim should be the same or half of the qk last dim"
    reuse_freqs_front_part = d_freq == d // 2

    if q_out is None:
        q_out = torch.empty((t, qh, d), dtype=q.dtype, device=q.device)

    if k_out is None:
        k_out = torch.empty((tk, kh, dk), dtype=k.dtype, device=q.device)

    if zeros_out is not None:
        tz, qhz, dz = zeros_out.shape
        assert (
            t == tz and qh == qhz and d == dz
        ), f"q and zeros shape mismatch {q.shape=} {zeros_out.shape=}"
        output_zeros = True
    elif output_zeros:
        zeros_out = torch.empty((t, qh, d), dtype=q.dtype, device=q.device)
    else:
        zeros_out = None

    if kv_cache_dtype == torch.uint8:
        t_cache, kh_cache, block_size, d_cache = key_cache.shape
        key_cache_stride_t = key_cache.stride(0)
        key_cache_stride_h = key_cache.stride(1)
        key_cache_stride_d = key_cache.stride(3)
        key_cache_stride_b = key_cache.stride(2)
        key_cache_stride_x = 0
        value_cache_stride_t = value_cache.stride(0)
        value_cache_stride_h = value_cache.stride(1)
        value_cache_stride_d = value_cache.stride(3)
        if k4v8:
            value_cache_stride_b = 0
            value_cache_stride_slot_chunk = value_cache.stride(2)
            value_cache_stride_x = value_cache.stride(4)
            assert (
                key_cache_stride_d == 1
            ), "The stride of the last dimension of key_cache must be 1"
        else:
            value_cache_stride_b = value_cache.stride(2)
            value_cache_stride_slot_chunk = 0
            value_cache_stride_x = 0
            assert (
                key_cache_stride_d == value_cache_stride_d == 1
            ), "The stride of the last dimension of key_cache and value_cache must be 1"
    elif value_shuffle_layout:
        key_cache_stride_t = key_cache.stride(0)
        key_cache_stride_h = key_cache.stride(1)
        key_cache_stride_d = key_cache.stride(2)
        key_cache_stride_b = key_cache.stride(3)
        key_cache_stride_x = key_cache.stride(4)
        value_cache_stride_t = value_cache.stride(0)
        value_cache_stride_h = value_cache.stride(1)
        value_cache_stride_d = value_cache.stride(3)
        value_cache_stride_b = 0
        value_cache_stride_slot_chunk = value_cache.stride(2)
        value_cache_stride_x = value_cache.stride(4)
    elif not flash_layout:
        key_cache_stride_t = key_cache.stride(0)
        key_cache_stride_h = key_cache.stride(1)
        key_cache_stride_d = key_cache.stride(2)
        key_cache_stride_b = key_cache.stride(3)
        key_cache_stride_x = key_cache.stride(4)
        value_cache_stride_t = value_cache.stride(0)
        value_cache_stride_h = value_cache.stride(1)
        value_cache_stride_d = value_cache.stride(2)
        value_cache_stride_b = value_cache.stride(3)
        value_cache_stride_slot_chunk = 0
        value_cache_stride_x = 0
    else:
        key_cache_stride_t = key_cache.stride(0)
        key_cache_stride_h = key_cache.stride(2)
        key_cache_stride_d = key_cache.stride(3)
        key_cache_stride_b = key_cache.stride(1)
        key_cache_stride_x = 0
        value_cache_stride_t = value_cache.stride(0)
        value_cache_stride_h = value_cache.stride(2)
        value_cache_stride_d = value_cache.stride(3)
        value_cache_stride_b = value_cache.stride(1)
        value_cache_stride_slot_chunk = 0
        value_cache_stride_x = 0

    # On gfx1250 the gluon 2D kernel handles all bf16/fp8 cache layouts in
    # one path (BLOCK_T > 1). uint8/NVFP4 still falls back to the Triton
    # kernel (no NVFP4 support in the 2D gluon kernel yet).
    if DEVICE_ARCH in ("gfx1250", "gfx1250-strict") and kv_cache_dtype != torch.uint8:
        if t < 1024:
            BLOCK_T = 1
        elif t < 2048:
            BLOCK_T = 2
        else:
            BLOCK_T = 16
        n_pid = triton.cdiv(t, BLOCK_T) * qh + triton.cdiv(t_slot - t, BLOCK_T) * kh
        _kernel = gluon_fused_qk_rope_reshape_and_cache_kernel
        _extra_args = {"BLOCK_T": BLOCK_T}
    else:
        # 1 q-head per program is 2B/lane; tile heads once the grid is big enough.
        BLOCK_H = 1
        if t >= _BLOCK_H_MIN_TOKENS:
            qh_per_kh = qh // kh
            for cand in (16, 8, 4, 2):
                if qh % cand == 0 and (cand % qh_per_kh == 0 or qh_per_kh % cand == 0):
                    BLOCK_H = cand
                    break
        n_pid = t * (qh // BLOCK_H) + (t_slot - t) * kh
        _kernel = triton_fused_qk_rope_reshape_and_cache_kernel
        _extra_args = {
            "BLOCK_H": BLOCK_H,
            "KH_BLOCK": max(1, BLOCK_H // (qh // kh)),
            # NVFP4 scale preshuffle group (rows), as the attention kernels unshuffle it
            "SCALE_PRESHUFFLE": min(128, block_size),
        }
    grid = (n_pid, 1, 1)
    _kernel[grid](
        q,
        k,
        v,
        pos,
        cos,
        sin,
        offs,
        key_cache,
        value_cache,
        slot_mapping,
        q_out,
        k_out,
        zeros_out,
        t,
        t_slot,
        max_embd_pos,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        cos.stride(0),
        cos.stride(-1),
        *q_out.stride(),
        *k_out.stride(),
        key_cache_stride_t,
        key_cache_stride_h,
        key_cache_stride_d,
        key_cache_stride_b,
        key_cache_stride_x,
        value_cache_stride_t,
        value_cache_stride_h,
        value_cache_stride_d,
        value_cache_stride_b,
        value_cache_stride_slot_chunk,
        value_cache_stride_x,
        zeros_out.stride(0) if zeros_out is not None else 0,
        zeros_out.stride(1) if zeros_out is not None else 0,
        zeros_out.stride(2) if zeros_out is not None else 0,
        k_scale_ptr=k_scale,
        v_scale_ptr=v_scale,
        QH_PER_KH=qh // kh,
        QH=qh,
        KH=kh,
        REUSE_FREQS_FRONT_PART=reuse_freqs_front_part,
        IS_NEOX=is_neox,
        BLOCK_D_pe=d,
        BLOCK_D_HALF_pe=d // 2,
        BLOCK_SIZE=block_size,
        X_SIZE=x_cache if (not flash_layout or k4v8) else 0,
        SCALE_K_WIDTH=SCALE_K_WIDTH,
        FLASH_LAYOUT=flash_layout,
        VALUE_SHUFFLE_LAYOUT=value_shuffle_layout,
        HAVE_POS=(offs is not None),
        HAVE_K_SCALE=(k_scale is not None and apply_scale),
        HAVE_V_SCALE=(v_scale is not None and apply_scale),
        HAVE_ZEROS=output_zeros,
        UPCAST_OPERAND=upcast_operand,
        num_warps=1,
        **_extra_args,
    )

    if zeros_out is not None:
        return q_out, k_out, key_cache, value_cache, zeros_out
    return q_out, k_out, key_cache, value_cache


def reshape_and_cache_k4v8(
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Write K and V into an A8K4V8 KV cache (NVFP4 K, FP8 V), in place: the cache write of
    ``fused_qk_rope_reshape_and_cache`` for that format, without the RoPE, for callers whose
    K is already normed and roped (e.g. Qwen3.5's fused Q/K norm + MRoPE).

    - k, v: (T, KH, D), any strides (e.g. views into a packed qkv).
    - key_cache: uint8 (T_cache, KH, block_size, D // 2 + D // 16): e2m1 pairs shuffled in
      (16, 16) tiles, then the e4m3 per-16 scales preshuffled in min(128, block_size)-row groups.
    - value_cache: FP8 e4m3 (T_cache, KH, block_size // 16, D, 16), the shuffled layout.
    - slot_mapping: (T_slot >= T,) int, page * block_size + row; negative slots are skipped.
    - k_scale / v_scale: optional 1-element fp32. K is quantized from K / k_scale and V stored as
      V / v_scale; the attention side then reads k_descale = k_scale (pass None: 1) and
      v_descale = v_scale.
    block_size 64, 128 or a multiple of 128; D a power of 2, >= 64.
    """
    from aiter.ops.triton._triton_kernels.fusions.fused_kv_cache import (
        _reshape_and_cache_k4v8_kernel,
    )

    t, kh, d = k.shape
    assert v.shape == (t, kh, d), f"v {tuple(v.shape)} must match k {tuple(k.shape)}"
    assert key_cache.dtype == torch.uint8 and key_cache.ndim == 4, (
        f"A8K4V8 key_cache must be uint8 (T_cache, KH, block_size, D // 2 + D // 16), "
        f"got {key_cache.dtype} {tuple(key_cache.shape)}"
    )
    assert value_cache.dtype == e4m3_dtype and value_cache.ndim == 5, (
        f"A8K4V8 value_cache must be FP8 (T_cache, KH, block_size // 16, D, 16), "
        f"got {value_cache.dtype} {tuple(value_cache.shape)}"
    )
    t_cache, kh_cache, block_size, d_cache = key_cache.shape
    t_cache_v, kh_cache_v, slot_chunk_v, d_v, x_size = value_cache.shape
    assert (
        x_size == 16 // value_cache.element_size()
        and slot_chunk_v * x_size == block_size
    )
    assert t_cache == t_cache_v and kh == kh_cache == kh_cache_v and d_v == d
    assert d >= 64 and d == triton.next_power_of_2(
        d
    ), f"head size {d} must be a power of 2 >= 64"
    assert (
        d_cache == d // 2 + d // 16
    ), f"key_cache last dim {d_cache} != {d // 2 + d // 16}"
    assert block_size >= 64 and (
        block_size <= 128 or block_size % 128 == 0
    ), f"NVFP4 KV cache needs block_size 64, 128 or a multiple of 128, got {block_size}"
    assert key_cache.stride(3) == 1, "key_cache's last dim must be contiguous"
    (t_slot,) = slot_mapping.shape
    assert t <= t_slot, f"{t=} tokens but {t_slot=} slots"
    _LOGGER.info(
        "RESHAPE_AND_CACHE_K4V8: k=%s v=%s key_cache=%s value_cache=%s",
        tuple(k.shape),
        tuple(v.shape),
        tuple(key_cache.shape),
        tuple(value_cache.shape),
    )
    if t == 0:
        return
    scale_k = d // 16
    _reshape_and_cache_k4v8_kernel[(t * kh,)](
        k,
        v,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
        *k.stride(),
        *v.stride(),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(3),
        value_cache.stride(4),
        value_cache.stride(2),
        KH=kh,
        BLOCK_D=d,
        BLOCK_SIZE=block_size,
        X_SIZE=x_size,
        SCALE_K_WIDTH=(
            min(16, triton.next_power_of_2(scale_k)) if scale_k >= 4 else scale_k
        ),
        SCALE_PRESHUFFLE=min(128, block_size),
        HAVE_K_SCALE=k_scale is not None,
        HAVE_V_SCALE=v_scale is not None,
        num_warps=1,
    )


def reshape_and_cache_nvfp4_token_blocked_v(
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Write K and V into an FP8 or NVFP4 K cache with a token-blocked NVFP4 V cache, in place: the
    cache that ``unified_attention(..., nvfp4_v_token_blocks=True)`` reads.

    - k, v: (T, KH, D), any strides. K is already normed and roped.
    - key_cache: FP8 (T_cache, KH, D // X, block_size, X), the shuffled FP8 K layout; or uint8
      (T_cache, KH, block_size, D // 2 + D // 16), the shuffled NVFP4 K layout.
    - value_cache: uint8 (T_cache, KH, block_size, D // 2 + D // 16). A page holds, per head dim, its block_size token values as
      e2m1 packed in pairs along the token axis and one e4m3 scale per 16 tokens: the bytes of an NVFP4
      K page of the transposed matrix (D rows of block_size values).
    - slot_mapping: (T,) int, page * block_size + row; negative slots are skipped. The new tokens of a
      sequence must be consecutive, in order, in the batch.
    - k_scale / v_scale: optional 1-element fp32. K is quantized from K / k_scale (an FP8 K
      saturates to the FP8 range) and V from V / v_scale; the attention side reads
      k_descale = k_scale and v_descale = v_scale.

    A V scale covers 16 tokens. A write into a block that already holds tokens dequantizes them and
    quantizes the block again with the new tokens; a head dim whose maximum does not grow keeps its
    scale and its codes.
    block_size 128; D a power of 2, >= 64.
    """
    from aiter.ops.triton._triton_kernels.fusions.fused_kv_cache import (
        _reshape_and_cache_nvfp4_token_blocked_v_kernel,
    )

    t, kh, d = k.shape
    assert v.shape == (t, kh, d), f"v {tuple(v.shape)} must match k {tuple(k.shape)}"
    k_fp8 = key_cache.dtype != torch.uint8
    assert value_cache.dtype == torch.uint8 and value_cache.ndim == 4, (
        f"value_cache must be uint8 (T_cache, KH, block_size, D // 2 + D // 16), "
        f"got {value_cache.dtype} {tuple(value_cache.shape)}"
    )
    assert (
        value_cache.stride(3) == 1 and value_cache.stride(2) == value_cache.shape[3]
    ), "value_cache's pages must be contiguous"
    t_cache, kh_cache, block_size, d_cache = value_cache.shape
    if k_fp8:
        assert key_cache.dtype.itemsize == 1 and key_cache.ndim == 5, (
            f"key_cache must be FP8 (T_cache, KH, D // X, block_size, X) or NVFP4 uint8, "
            f"got {key_cache.dtype} {tuple(key_cache.shape)}"
        )
        x_size = key_cache.shape[4]
        assert key_cache.shape == (t_cache, kh_cache, d // x_size, block_size, x_size)
        assert (
            key_cache.stride(4) == 1
            and key_cache.stride(3) == x_size
            and key_cache.stride(2) == block_size * x_size
        ), "key_cache's pages must be contiguous"
    else:
        x_size = 1
        assert (
            key_cache.shape == value_cache.shape
        ), f"an NVFP4 key_cache must have value_cache's shape, got {tuple(key_cache.shape)}"
        assert (
            key_cache.stride(3) == 1 and key_cache.stride(2) == key_cache.shape[3]
        ), "key_cache's pages must be contiguous"
    assert kh == kh_cache
    assert d >= 64 and d == triton.next_power_of_2(
        d
    ), f"head size {d} must be a power of 2 >= 64"
    assert (
        d_cache == d // 2 + d // 16
    ), f"cache last dim {d_cache} != {d // 2 + d // 16}"
    assert (
        block_size == 128
    ), f"token-blocked NVFP4 V needs block_size 128, got {block_size}"
    (t_slot,) = slot_mapping.shape
    assert t <= t_slot, f"{t=} tokens but {t_slot=} slots"
    _LOGGER.info(
        "RESHAPE_AND_CACHE_NVFP4_TOKEN_BLOCKED_V: k=%s v=%s key_cache=%s value_cache=%s",
        tuple(k.shape),
        tuple(v.shape),
        tuple(key_cache.shape),
        tuple(value_cache.shape),
    )
    if t == 0:
        return
    scale_k = d // 16
    _reshape_and_cache_nvfp4_token_blocked_v_kernel[(t * kh,)](
        k,
        v,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
        t,
        *k.stride(),
        *v.stride(),
        key_cache.stride(0),
        key_cache.stride(1),
        value_cache.stride(0),
        value_cache.stride(1),
        KH=kh,
        BLOCK_D=d,
        BLOCK_SIZE=block_size,
        SCALE_K_WIDTH=(
            min(16, triton.next_power_of_2(scale_k)) if scale_k >= 4 else scale_k
        ),
        HAVE_K_SCALE=k_scale is not None,
        HAVE_V_SCALE=v_scale is not None,
        K_FP8=k_fp8,
        X_SIZE=x_size,
        FP8_MAX=float(torch.finfo(key_cache.dtype).max) if k_fp8 else 0.0,
        num_warps=1,
    )


def fused_qk_rope_cosine_cache_llama(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    pos: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    is_neox: bool,
    flash_layout: bool,
    apply_scale: bool = True,
    offs: torch.Tensor = None,
    q_out: torch.Tensor = None,
):
    """
    Perform RoPE on q and k and along the last dimension and copy k and v into key_cache and value_cache inplace

    Key parameters:
    - q: shape (T, QH, D).
    - k: shape (T, KH, D).
    - v: shape (T, KH, D).
    - if flash_layout:
    -     key_cache: shape (T_cache, block_size, KH, D).
    -     value_cache: shape (T_cache, block_size, KH, D).
    - else:
    -     key_cache: shape (T_cache, KH, D // x, block_size, x).
    -     value_cache: shape (T_cache, KH, D, block_size).
    - slot_mapping: shape (T_slot, ).

    T is the number of decode tokens, T_cache * block_size is the max number of tokens of kv_cache
    QH must be multiple of KH

    Returns:
    - q_out: same shape as input q.
    - key_cache: same shape as input key_cache (inplace).
    - value_cache: same shape as input value_cache (inplace).
    """
    _LOGGER.info(
        "FUSED_QK_ROPE_COSINE_CACHE_LLAMA: q=%s k=%s pos=%s cos=%s sin=%s key_cache=%s value_cache=%s slot_mapping=%s",
        tuple(q.shape),
        tuple(k.shape),
        tuple(pos.shape),
        tuple(cos.shape),
        tuple(sin.shape),
        tuple(key_cache.shape),
        tuple(value_cache.shape),
        tuple(slot_mapping.shape),
    )

    t, qh, d = q.shape
    tk, kh, dk = k.shape
    tv, vh, dv = v.shape
    if flash_layout:
        t_cache, block_size, kh_cache, dk_cache = key_cache.shape
        t_cache_v, block_size_v, vh_cache, dv_cache = value_cache.shape
    else:
        t_cache, kh_cache, dkx_cache, block_size, x_cache = key_cache.shape
        t_cache_v, vh_cache, dv_cache, block_size_v = value_cache.shape
    (t_slot,) = slot_mapping.shape

    assert (
        t == tk == tv and t <= t_slot
    ), f"Number of tokens should be identical for q, k and v. The number of tokens of slot_mapping should be no less than that of q, k and v, {t=} {tk=} {tv=} {t_slot=}"
    assert (
        block_size == block_size_v
    ), f"block size should be identical for key_cache, and value_cache {block_size} {block_size_v}"
    assert (
        kh == vh == kh_cache == vh_cache
    ), "KV head should be identical for k, v, key_cache, and value_cache"
    assert (
        t_cache == t_cache_v
    ), "Number of tokens should be identical for key_cache, and value_cache"
    if flash_layout:
        assert (
            d == dk == dv == dk_cache == dv_cache
        ), "D dimension should be identical for q, k, and v"
    else:
        assert (
            d == dk == dv == dkx_cache * x_cache == dv_cache
        ), "D dimension should be identical for q, k, and v"
        assert x_cache == triton.next_power_of_2(x_cache), "x_size should be power of 2"

    assert d == triton.next_power_of_2(d), "D dimension should be power of 2"
    assert qh % kh == 0, "Q heads must be multiple of H heads"
    d_freq = cos.shape[-1]
    assert (d_freq == d // 2) or (
        d_freq == d
    ), "cos/sin last dim should be the same or half of the qk last dim"
    reuse_freqs_front_part = d_freq == d // 2

    if q_out is None:
        q_out = torch.empty((t, qh, d), dtype=q.dtype, device=q.device)

    n_pid = t * qh + (t_slot - t) * kh
    grid = (n_pid, 1, 1)
    _fused_qk_rope_cosine_cache_llama_kernel[grid](
        q,
        k,
        v,
        pos,
        cos,
        sin,
        offs,
        key_cache,
        value_cache,
        slot_mapping,
        q_out,
        t,
        t_slot,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        cos.stride(0),
        cos.stride(-1),
        *q_out.stride(),
        key_cache.stride(0),
        key_cache.stride(1) if not flash_layout else key_cache.stride(2),
        key_cache.stride(2) if not flash_layout else key_cache.stride(3),
        key_cache.stride(3) if not flash_layout else key_cache.stride(1),
        key_cache.stride(4) if not flash_layout else 0,
        value_cache.stride(0),
        value_cache.stride(1) if not flash_layout else value_cache.stride(2),
        value_cache.stride(2) if not flash_layout else value_cache.stride(3),
        value_cache.stride(3) if not flash_layout else value_cache.stride(1),
        k_scale_ptr=k_scale,
        v_scale_ptr=v_scale,
        QH_PER_KH=qh // kh,
        QH=qh,
        KH=kh,
        REUSE_FREQS_FRONT_PART=reuse_freqs_front_part,
        IS_NEOX=is_neox,
        BLOCK_D_pe=d,
        BLOCK_D_HALF_pe=d // 2,
        BLOCK_SIZE=block_size,
        X_SIZE=x_cache if not flash_layout else 0,
        FLASH_LAYOUT=flash_layout,
        HAVE_POS=(offs is not None),
        HAVE_K_SCALE=(k_scale is not None and apply_scale),
        HAVE_V_SCALE=(v_scale is not None and apply_scale),
        num_warps=1,
    )
    return q_out, key_cache, value_cache
