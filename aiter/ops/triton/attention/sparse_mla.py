# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import math

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla import (
    _sparse_mla as _sparse_mla_gfx950,
)
from aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla import (
    _sparse_mla_reduce as _sparse_mla_reduce_gfx950,
)
from aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla_fp8 import (
    _sparse_mla_fp8,
)
from aiter.ops.triton._gluon_kernels.gfx1250.attention.pa_decode_sparse import (
    _pa_decode_sparse_reduce as _pa_decode_sparse_reduce_gfx1250,
)
from aiter.ops.triton._gluon_kernels.gfx1250.attention.pa_decode_sparse_fp8 import (
    _k3_reduce_v_up_gate,
)
from aiter.ops.triton._gluon_kernels.gfx1250.attention.pa_decode_sparse_fp8 import (
    _pa_decode_sparse_fp8 as _pa_decode_sparse_fp8_gfx1250,
)
from aiter.ops.triton.attention.pa_decode_sparse import (
    _PREFILL_MIN_ROWS,
    _as_int32_contiguous_1d,
    _check_epilogue,
    _launch_splits,
    _staged_block_m,
)
from aiter.ops.triton.quant.fused_mxfp8_quant import (
    K3_MLA_640_NOPE,
    K3_MLA_640_REC,
    K3_MLA_640_ROPE,
    _k3_mla_640_cache,
    k3_mla_640_q_pack,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.common_utils import max_addressable_bytes
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.device_info import get_num_sms, get_num_xcds
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def _check_out(out, q, kv_lora_rank):
    """Caller-supplied output buffer, or a fresh one. A buffer wider than
    kv_lora_rank is accepted and written in its leading columns."""
    C, H = q.shape[0], q.shape[1]
    if out is None:
        return torch.empty((C, H, kv_lora_rank), dtype=torch.bfloat16, device=q.device)
    assert (
        out.shape[0] == C and out.shape[1] == H
    ), f"out shape {tuple(out.shape)} != [{C}, {H}, >= {kv_lora_rank}]"
    assert out.shape[2] >= kv_lora_rank and out.stride(2) == 1
    assert out.dtype == torch.bfloat16 and out.device == q.device
    return out


def _cache_pointers(fmt, kv, d_qk, kv_scale):
    """-> (cache, alt_ptr, scl_ptr, block_size) for an MLA-route format. Pointer
    roles follow the kernel's Seg contract (see its docstring)."""
    if kv.ndim == 4:  # [slots, 1, 1, R], the asm mla_decode_fwd view
        kv = kv.reshape(kv.shape[0], kv.shape[3])
    elif kv.ndim == 3 and kv.shape[2] == d_qk:
        # vLLM paged cache [nb, block_size, R]: indices are global slot ids and
        # rows are contiguous. With unpadded pages the flat view is
        # stride-identical; a padded page pitch keeps the paged addressing.
        if not (kv.stride(2) == 1 and kv.stride(1) == kv.shape[2]):
            raise ValueError("a [nb, block, R] pool must have contiguous rows")
        if kv.stride(0) != kv.shape[1] * kv.shape[2]:
            block_size = kv.shape[1]
            if fmt == "bf16":
                return kv, kv, None, block_size
            if fmt == "fp8_scalar":
                u8 = kv.view(torch.uint8)
                return u8, u8, kv_scale.reshape(1), block_size
        kv = kv.reshape(-1, d_qk)
    if fmt == "bf16":
        return kv, kv, None, 1
    if fmt == "fp8_scalar":
        u8 = kv.view(torch.uint8)
        return u8, u8, kv_scale.reshape(1), 1
    # fp8_dsv32_mla: 512 fp8 | 4 f32 per-128 scales | 64 bf16 rope = 656 B.
    u8 = kv if kv.dtype == torch.uint8 else kv.view(torch.uint8)
    if not (u8.stride(2) == 1 and u8.stride(1) == u8.shape[2]):
        raise ValueError("fp8_dsv32_mla rows must be contiguous records")
    return u8, u8.view(torch.bfloat16), u8.view(torch.float32), u8.shape[1]


SUPPORTED_ARCHS = ("gfx942", "gfx950")

# The kernel reads fp8 in the arch's native encoding: e4m3fnuz on gfx942,
# OCP e4m3 on gfx950.
FNUZ_ARCHS = ("gfx942",)

# fp8 q is gfx950-only. gfx942 takes fp8_scalar (either dot precision) and
# fp8_dsv32_mla (bf16 dots). Callers probe FNUZ_DSV32_ARCHS for the latter.
FP8_ARCHS = ("gfx950",)
FP8_SCALAR_ARCHS = ("gfx942", "gfx950")
FNUZ_DSV32_ARCHS = ("gfx942",)

# The packed caches (fp8_dsv4_mla, fp8_g64) and the SWA+top-k two-loop do not
# run outside PACKED_ARCHS. An fp8_scalar two-loop would launch the kernel below
# rather than pa_decode_sparse, so sparse_mla_fwd rejects extra_kv first.
PACKED_ARCHS = ("gfx950",)


def _get_config(arch: str | None = None, fp8_dots: bool = False) -> dict:
    """The _sparse_mla launch config published for arch, the running one by default.

    BLOCK_K and num_warps are per arch because gfx950's tile does not fit
    gfx942's 64 KB of LDS. An arch may publish a separate _sparse_mla_fp8 entry
    for fp8 dots, whose one-byte tiles fit twice the BLOCK_K.
    """
    cfg_dir = resolve_config_dir("attention", "SPARSE_MLA", backend="gluon", arch=arch)
    configs = load_config_json(f"{cfg_dir}/DEFAULT.json")
    if fp8_dots and "_sparse_mla_fp8" in configs:
        return dict(configs["_sparse_mla_fp8"])
    return dict(configs["_sparse_mla"])


def _check_packed_arch(arch: str) -> None:
    """Packed caches and the two-loop are gfx950-only, whatever SUPPORTED_ARCHS says.

    An fp8_scalar two-loop never reaches pa_decode_sparse, so sparse_mla_fwd
    calls this before launching the kernel below.
    """
    if arch not in PACKED_ARCHS:
        if arch in FP8_ARCHS or (arch in FP8_SCALAR_ARCHS and arch in FNUZ_DSV32_ARCHS):
            flat = "bf16, fp8_scalar or fp8_dsv32_mla"
        elif arch in FP8_SCALAR_ARCHS:
            flat = "bf16 or fp8_scalar"
        elif arch in FNUZ_DSV32_ARCHS:
            flat = "bf16 or fp8_dsv32_mla"
        else:
            flat = "bf16"
        raise ValueError(
            f"the fp8_dsv4_mla and fp8_g64 caches and the SWA+top-k two-loop are "
            f"{'/'.join(PACKED_ARCHS)}-only and have no implementation on {arch}. "
            f"Use the flat {flat} cache there."
        )


def _check_fp8_arch(arch: str, fmt: str, q_dtype: torch.dtype) -> None:
    """fp8 q and caches only where the kernel decodes them.

    A cache arrives as bytes, usually behind a uint8 view, so its encoding is
    taken to be the arch's native one (see FNUZ_ARCHS).
    """
    if arch in FP8_ARCHS:
        return
    caches = ["bf16"]
    if arch in FP8_SCALAR_ARCHS:
        caches.append("fp8_scalar")
    if arch in FNUZ_DSV32_ARCHS:
        caches.append("fp8_dsv32_mla")
    got = [
        what
        for what, is_fp8 in (
            (f"q is {q_dtype}", q_dtype.itemsize == 1),
            (f"the cache is {fmt}", fmt not in caches),
        )
        if is_fp8
    ]
    if got:
        raise ValueError(
            f"sparse_mla_fwd takes bf16 q and a {' or '.join(caches)} cache on "
            f"{arch}, but {' and '.join(got)}."
        )


# Row pitch padding, and the scratch the kernel takes beyond the tiles, in tile
# elements, with the async path off, which is every gfx942 launch. bf16 tiles
# pad by 8; fp8 tiles (fp8 dots) are one byte per element and pad by 16. A
# nonzero KV_LDS_PAD replaces the pad on the KV tile alone.
_LDS_PAD = 8
_LDS_PAD_FP8 = 16
_LDS_SCRATCH_PER_BLOCK_K = 16


def _check_lds_budget(
    arch, block_k, kv_lora_rank, qk_rope_head_dim, kv_lds_pad, fp8_dots=False
):
    """Reject a geometry whose tiles cannot fit, naming what would.

    kv_lds_pad is the launch's KV_LDS_PAD, so prefill is checked at the wider
    pitch it stages at. Left to the launcher this surfaces as an opaque
    OutOfResources. gfx942 is the only arch checked: its config already takes
    the smaller of the two published tiles, so a latent too wide to fit has
    nowhere left to go. gfx950 is left to the launcher, as before.
    """
    if arch != "gfx942":
        return
    budget = arch_info._LDS_CAP_BYTES[arch]
    elt, pad = (1, _LDS_PAD_FP8) if fp8_dots else (2, _LDS_PAD)
    rope = block_k * (qk_rope_head_dim + pad) if qk_rope_head_dim else 0
    need = elt * (
        block_k * (kv_lora_rank + (kv_lds_pad or pad))
        + rope
        + _LDS_SCRATCH_PER_BLOCK_K * block_k
    )
    if need > budget:
        raise ValueError(
            f"kv_lora_rank={kv_lora_rank} with qk_rope_head_dim="
            f"{qk_rope_head_dim} needs {need} B of LDS at BLOCK_K={block_k}, "
            f"over {arch}'s {budget} B. This geometry needs gfx950's 160 KB."
        )


def _mla_num_splits(
    num_queries: int, heads_blocks: int, avg_topk: float, block_k: int = 64
) -> int:
    """Split-K count for the sparse-MLA decode.

    Below one workgroup per CU, split to fill the machine but never past 8.
    """
    num_sms = get_num_sms()
    base_wg = max(1, num_queries * heads_blocks)
    cta_cap = max(1, (2 * num_sms) // base_wg)
    tiles = max(1, math.ceil(avg_topk / block_k))
    if base_wg >= num_sms:
        return max(1, min(cta_cap, tiles // 16))
    return max(1, min(cta_cap, tiles, 8))


def _async_launch_config(
    fp8_dots: bool,
    has_invalid: bool,
    num_queries: int,
    heads_blocks: int,
    num_splits: int,
    avg_topk: float,
    use_buffer_load: bool,
    uni_tile: bool = True,
    has_extra: bool = False,
    block_k: int = 64,
) -> tuple[bool, int, int]:
    """-> (ASYNC_LDS, BLOCK_K, waves_per_eu) for this launch.

    BLOCK_K follows what the grid supplies, not the token count: given enough
    workgroups to fill four waves/SIMD (prefill) the small tile takes that
    occupancy; otherwise (decode, where split-K caps the grid near two
    workgroups/CU) the large tile wins instead, by halving the cross-warp softmax
    exchange rate per token.
    """
    ASYNC_LDS_DEFAULT = True
    enabled = (
        ASYNC_LDS_DEFAULT
        and fp8_dots
        and uni_tile
        and not has_invalid
        and not has_extra
        # The async tiles below are sized for gfx950's LDS.
        and arch_info.get_arch() != "gfx942"
    )
    workgroups = num_queries * heads_blocks * max(1, num_splits)
    num_sms = get_num_sms()
    if enabled and workgroups >= 4 * num_sms:
        return True, 64, 4
    waves_per_eu = 2
    if use_buffer_load and workgroups <= num_sms:
        waves_per_eu = 1
    return enabled, (128 if enabled else block_k), waves_per_eu


def _resolve_dot_precision(dot_precision: str, fmt: str, arch: str) -> bool:
    if dot_precision not in ("bf16", "fp8"):
        raise ValueError(
            f"dot_precision must be 'bf16' or 'fp8', got {dot_precision!r}"
        )
    if dot_precision == "bf16":
        return False
    if arch not in FP8_SCALAR_ARCHS:
        raise ValueError(
            f"dot_precision='fp8' is not supported on {arch}. Use "
            "dot_precision='bf16'."
        )
    if fmt == "fp8_dsv32_mla":
        raise ValueError(
            "dot_precision='fp8' does not support the fp8_dsv32_mla cache."
            "Use dot_precision='bf16'."
        )
    if fmt == "bf16":
        raise ValueError("dot_precision='fp8' needs an fp8 cache.")
    return True


_DSV4_ROW = 448 + 2 * 64 + 8  # 584 B: fp8 nope | bf16 rope | 8 B UE8M0 trailer


def _dsv32_row(kv_lora_rank, qk_rope_head_dim):
    return kv_lora_rank + 4 * (kv_lora_rank // 128) + 2 * qk_rope_head_dim


def _classify_flat(kv, width, slots, kv_scale, what):
    """Flat pool rows are one QK row per slot; dtype and kv_scale pick the tag."""
    if kv.dtype == torch.bfloat16:
        return "bf16"  # kv_scale, if any, is ignored
    arch = arch_info.get_arch()
    native = torch.float8_e4m3fnuz if arch in FNUZ_ARCHS else torch.float8_e4m3fn
    if kv.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz) and kv.dtype != native:
        raise ValueError(
            f"{what}: {kv.dtype} is not {arch}'s fp8; the kernel reads {native}"
        )
    if kv.dtype not in (native, torch.uint8):
        raise ValueError(
            f"{what}: unsupported cache dtype {kv.dtype}; a flat fp8 cache is "
            f"{native} or a uint8 view of it"
        )
    if kv_scale is None:
        raise ValueError(
            f"{what}: a flat fp8 cache needs kv_scale, [1] f32 (fp8_scalar) or "
            f"[slots, D // 64] f32 (fp8_g64)"
        )
    if kv_scale.dtype != torch.float32:
        raise ValueError(f"{what}: kv_scale must be f32, got {kv_scale.dtype}")
    if kv_scale.numel() == 1:
        return "fp8_scalar"
    if width % 64 or tuple(kv_scale.shape) != (slots, width // 64):
        raise ValueError(
            f"{what}: kv_scale {tuple(kv_scale.shape)} is neither [1] (fp8_scalar) "
            f"nor [slots, D // 64] = [{slots}, {width // 64}] (fp8_g64)"
        )
    return "fp8_g64"


def _classify_cache(q, kv, kv_lora_rank, qk_rope_head_dim, kv_scale, what="kv_buffer"):
    """kv -> one of the kernel's format tags, or raise.

    Record width, dtype and the kv_scale shape are the only things that tell the
    formats apart, so whatever they do not pin down is rejected here instead of
    being decoded as the wrong layout. Host metadata only: safe under graph
    capture.
    """
    d_qk = q.shape[-1]
    if kv.device != q.device:
        raise ValueError(f"{what} is on {kv.device}, q is on {q.device}")
    if kv.ndim == 4 and (kv.shape[1] != 1 or kv.shape[2] != 1):
        raise ValueError(
            f"{what}: a 4-D cache must be [slots, 1, 1, R], got {tuple(kv.shape)}"
        )
    if kv.ndim in (2, 4):
        width = kv.shape[-1]
        if width != d_qk:
            raise ValueError(
                f"{what}: flat cache rows are {width} wide but q is {d_qk}; a flat "
                f"pool stores one QK row (kv_lora_rank + qk_rope_head_dim) per slot"
            )
        return _classify_flat(kv, width, kv.shape[0], kv_scale, what)
    if kv.ndim == 3:
        nb, block, width = kv.shape
        if width == d_qk:
            # [nb, block, R]: a flat pool stored in blocks. Same rules, except the
            # per-64 scale vector is only defined for the 2-D pool.
            fmt = _classify_flat(kv, width, nb * block, kv_scale, what)
            if fmt == "fp8_g64":
                raise ValueError(f"{what}: fp8_g64 needs a 2-D [slots, D] pool")
            return fmt
        if kv_scale is not None:
            raise ValueError(
                f"{what}: packed caches carry their own scales; kv_scale must be None"
            )
        one_byte = kv.element_size() == 1
        if one_byte and width == _DSV4_ROW:
            return "fp8_dsv4_mla"
        dsv32 = _dsv32_row(kv_lora_rank, qk_rope_head_dim)
        if one_byte and qk_rope_head_dim > 0 and width == dsv32:
            return "fp8_dsv32_mla"
        raise ValueError(
            f"{what}: unrecognized 3-D cache, {width}-wide {kv.dtype} records for q "
            f"width {d_qk}. Expected {d_qk} (bf16 or fp8_scalar block pool), "
            f"{_DSV4_ROW} uint8 (fp8_dsv4_mla) or {dsv32} uint8 (fp8_dsv32_mla with "
            f"kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim})"
        )
    raise ValueError(f"{what} must be 2-D, 3-D or 4-D, got {kv.ndim}-D")


def _check_geometry(fmt, d_qk, kv_lora_rank, qk_rope_head_dim):
    if kv_lora_rank <= 0 or qk_rope_head_dim < 0:
        raise ValueError(
            f"kv_lora_rank must be > 0 and qk_rope_head_dim >= 0, got "
            f"{kv_lora_rank} / {qk_rope_head_dim}"
        )
    if fmt == "fp8_dsv4_mla":
        if d_qk != 512:
            raise ValueError(
                f"fp8_dsv4_mla needs q width 512 (448 nope + 64 rope), got {d_qk}"
            )
        return
    if fmt == "fp8_g64":
        return  # the whole row is the head; geometry args are not read
    # The kernel's LDS tiles and Gluon tensors are kv_lora_rank / qk_rope_head_dim wide.
    for name, dim in (
        ("kv_lora_rank", kv_lora_rank),
        ("qk_rope_head_dim", qk_rope_head_dim),
    ):
        if dim & (dim - 1):
            raise ValueError(f"{name} must be a power of two, got {dim}")
    if d_qk != kv_lora_rank + qk_rope_head_dim:
        hint = (
            " A bf16 or fp8_scalar cache carries no rope information: pass "
            "qk_rope_head_dim=0 for rope-inside-the-row or rope-free models."
            if fmt in ("bf16", "fp8_scalar")
            else ""
        )
        raise ValueError(
            f"q width {d_qk} != kv_lora_rank {kv_lora_rank} + qk_rope_head_dim "
            f"{qk_rope_head_dim}.{hint}"
        )
    if fmt == "fp8_dsv32_mla" and kv_lora_rank % 128:
        raise ValueError(
            f"fp8_dsv32_mla stores one scale per 128 latent columns; kv_lora_rank "
            f"{kv_lora_rank} is not a multiple of 128"
        )


def _check_index_stream(indptr, indices, num_queries, device, what=""):
    """Both are flat integer tensors, so only the length of indptr can catch a
    swapped pair. No device reads."""
    for name, t in ((f"{what}kv_indptr", indptr), (f"{what}kv_indices", indices)):
        if not torch.is_tensor(t):
            raise ValueError(f"{name} must be a tensor, got {type(t).__name__}")
        if t.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be int32 (int64 accepted), got {t.dtype}")
        if t.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got {tuple(t.shape)}")
        if t.device != device:
            raise ValueError(f"{name} is on {t.device}, q is on {device}")
    if indptr.numel() != num_queries + 1:
        raise ValueError(
            f"{what}kv_indptr must have C + 1 = {num_queries + 1} entries, got "
            f"{indptr.numel()}. kv_indptr and kv_indices are both flat int32; "
            "check their order."
        )


def _forward_paged(
    q,
    kv,
    kv_indptr,
    kv_indices,
    softmax_scale,
    kv_scale,
    kv_splits,
    skip_reduce,
    has_invalid,
    dot_precision,
    q_scale,
    out,
    return_lse,
    attn_sink,
    extra_kv,
    extra_indptr,
    extra_indices,
    inv_rope_positions,
    inv_rope_cos_sin_cache,
    out_mxfp8,
):
    """dsv4 and the SWA+top-k two-loop, until the two launchers merge."""
    from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse

    _check_packed_arch(arch_info.get_arch())
    unsupported = [
        name
        for name, asked in (
            ("dot_precision='fp8'", dot_precision != "bf16"),
            ("return_lse", return_lse),
        )
        if asked
    ]
    if unsupported:
        raise ValueError(
            f"{', '.join(unsupported)} is not supported for dsv4 / two-loop "
            "caches yet."
        )
    res = pa_decode_sparse(
        q,
        kv,
        kv_indices,
        kv_indptr,
        attn_sink,
        softmax_scale,
        kv_scales=kv_scale,
        kv_splits=kv_splits,
        has_invalid=has_invalid,
        skip_reduce=skip_reduce,
        extra_cache=extra_kv,
        extra_indices=extra_indices,
        extra_indptr=extra_indptr,
        out=out,
        inv_rope_positions=inv_rope_positions,
        inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
        out_mxfp8=out_mxfp8,
    )
    return res if isinstance(res, tuple) else (res, None)


@functools.cache
def _k3_no_sink(num_heads, device):
    """Sink of -1e30: it adds 0 to the softmax and does not make NaN like -inf."""
    return torch.full((num_heads,), -1e30, dtype=torch.float32, device=device)


@functools.cache
def _k3_zero_indptr(num_queries, device):
    """A kv_indptr for the reduce launch, which reads but does not use it."""
    return torch.zeros(num_queries + 1, dtype=torch.int32, device=device)


_K3_LAZY_TH = 8.0
_K3_Q_IN_KERNEL = True
_K3_BF16_PARTIALS = False  # optional: bf16 acc partials, not bit-exact


@functools.cache
def _k3_splits(row_programs, row_tiles):
    """KV split count for the one-wave direct kernel (4 resident workgroups per
    CU): rounds x tiles per split, plus the fp32 partials / reduce per split and
    a penalty for filling more than half the machine. Fitted on an MI455 decode
    sweep (1-768 rows, 512-2048 keys, 12/24 heads): 2.6% mean regret."""
    p = 4 * get_num_sms()
    t = max(1, row_tiles)
    return min(
        (
            s
            for s in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)
            if s == 1 or 2 * s <= t
        ),
        key=lambda s: -(-row_programs * s // p) * t / s
        + (10 * s * row_programs + 8 * max(0, row_programs * s - p / 2)) / p,
    )


def _k3_plan(num_queries, num_heads, row_tiles):
    """(BLOCK_H, KV split count) of a launch."""
    block_h = 16 if num_heads <= 16 or (num_heads <= 32 and num_queries <= 8) else 32
    return block_h, _k3_splits(num_queries * -(-num_heads // block_h), row_tiles)


def _forward_k3_640(
    q,
    kv,
    kv_indptr,
    kv_indices,
    softmax_scale,
    *,
    kv_splits=None,
    skip_reduce=False,
    has_invalid=False,
    out=None,
    attn_sink=None,
    return_lse=False,
    keys_per_row=None,
    req_topk=None,
):
    """fp8_k3_mla_640 attention on gfx1250, one kernel for prefill and decode."""
    arch = arch_info.get_arch()
    if not arch.startswith("gfx1250"):
        raise ValueError(f"fp8_k3_mla_640 is gfx1250-only, got {arch}")
    nope, rope, rec = K3_MLA_640_NOPE, K3_MLA_640_ROPE, K3_MLA_640_REC
    # bf16 q, whole or as (q_nope, q_pe), is quantized inside the attention
    # kernel: the record's bits without the pack launch.
    q_pe = None
    if isinstance(q, (tuple, list)):
        q, q_pe = q
    elif q.dtype == torch.bfloat16 and q.shape[-1] == nope + rope:
        q, q_pe = q[..., :nope], q[..., nope:]
    if q_pe is not None:
        if (
            q.dtype != torch.bfloat16
            or q_pe.dtype != torch.bfloat16
            or q.shape[-1] != nope
            or q_pe.shape != (*q.shape[:-1], rope)
            or q.stride(-1) != 1
            or q_pe.stride(-1) != 1
        ):
            raise ValueError(
                f"fp8_k3_mla_640 bf16 q is [N, H, {nope}] with q_pe [N, H, {rope}], "
                "unit last stride"
            )
        if not _K3_Q_IN_KERNEL:
            q, q_pe = k3_mla_640_q_pack(q, q_pe), None
    elif q.dtype != torch.uint8 or q.shape[-1] != rec or not q.is_contiguous():
        raise ValueError(
            f"fp8_k3_mla_640 takes q as bf16 [N, H, {nope + rope}], as bf16 "
            f"(q_nope, q_pe) or as packed contiguous uint8 [N, H, {rec}], got "
            f"{q.dtype} {tuple(q.shape)}"
        )
    num_queries, num_heads, _ = q.shape
    cache = _k3_mla_640_cache(kv, "kv_buffer")
    num_blocks, block_size, _ = cache.shape
    if block_size & (block_size - 1):
        raise ValueError(f"kv_buffer block size {block_size} must be a power of two")
    blk_rows = cache.stride(0) // rec
    rows = (num_blocks - 1) * blk_rows + block_size
    fp8 = torch.float8_e4m3fn
    kv_nope = cache[..., :nope].view(fp8)
    q_nope = q if q_pe is not None else q[..., :nope].view(fp8)
    out = _check_out(out, q, nope)
    if return_lse and (skip_reduce or attn_sink is not None):
        raise ValueError(
            "fp8_k3_mla_640 return_lse is the keys' LSE after the combine: it "
            "takes neither skip_reduce nor attn_sink"
        )
    lse = None
    if return_lse:
        lse = torch.empty(
            (num_queries, num_heads), dtype=torch.float32, device=q.device
        )
    if attn_sink is None:
        attn_sink = _k3_no_sink(num_heads, q.device)
    else:
        attn_sink = attn_sink.reshape(-1).to(torch.float32).contiguous()
    kv_indptr = _as_int32_contiguous_1d(kv_indptr)
    if req_topk is None:
        kv_indices = _as_int32_contiguous_1d(kv_indices)
        req_id = block_table = kv_indptr
        topk_stride = bt_stride = max_blocks = 0
    else:
        kv_indices, req_id, block_table = req_topk
        for name, x in zip(("topk", "req_id", "block_table"), req_topk):
            if x.dtype != torch.int32 or x.stride(-1) != 1:
                raise ValueError(f"req_topk {name} must be int32, unit last stride")
        if kv_indices.shape[0] != num_queries or req_id.shape[0] < num_queries:
            raise ValueError("req_topk topk and req_id must cover the C rows")
        topk_stride, bt_stride = kv_indices.stride(0), block_table.stride(0)
        max_blocks = block_table.shape[1]
        keys_per_row = keys_per_row or kv_indices.shape[1]

    # 16/32-head workgroups over 32-key tiles. Tiny decode is latency-bound:
    # two 16-head workgroups per row finish sooner than one 32-head one.
    block_k = 32
    if keys_per_row is None:
        keys_per_row = -(-kv_indices.shape[0] // max(1, num_queries))
    row_tiles = max(0, int(keys_per_row)) // block_k
    block_h, plan_splits = _k3_plan(num_queries, num_heads, row_tiles)
    heads_blocks = -(-num_heads // block_h)
    h_padded = heads_blocks * block_h
    if kv_splits is None:
        kv_splits = plan_splits
    # A second wave per workgroup gathers half of each tile and computes half
    # of PV (same bits): twice the gathers in flight, while the waves fit.
    num_warps = 2 if 2 * num_queries * heads_blocks * kv_splits <= 4 * get_num_sms() else 1
    if kv_splits == 1:
        part_m = part_l = part_acc = out
        pm_strides, pa_strides = (0, 0, 0), (0, 0, 0, 0)
    else:
        # The reduce reads a power-of-two slab of splits; the direct kernel may
        # launch any count (the reduce masks the rest off).
        s_pad = 1 << (kv_splits - 1).bit_length()
        part_m = torch.empty(
            (num_queries, s_pad, h_padded), dtype=torch.float32, device=q.device
        )
        part_l = torch.empty_like(part_m)
        part_acc = torch.empty(
            (num_queries, s_pad, h_padded, nope),
            dtype=torch.bfloat16 if _K3_BF16_PARTIALS else torch.float32,
            device=q.device,
        )
        pm_strides, pa_strides = part_m.stride(), part_acc.stride()
    _pa_decode_sparse_fp8_gfx1250[(num_queries, heads_blocks, kv_splits)](
        q_nope,
        kv_nope,
        kv_indices,
        kv_indptr,
        part_m,
        part_l,
        part_acc,
        attn_sink,
        out,
        lse if kv_splits == 1 else None,
        rows,
        blk_rows,
        num_blocks * block_size,
        req_id,
        block_table,
        bt_stride,
        max_blocks,
        topk_stride,
        q.stride(0),
        q.stride(1),
        *pm_strides,
        *pa_strides,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_heads,
        kv_splits,
        float(softmax_scale),
        BLOCK_H=block_h,
        BLOCK_K=block_k,
        MAIN_BLOCK_SIZE=block_size,
        HAS_INVALID=bool(has_invalid),
        HAS_LSE=return_lse and kv_splits == 1,
        NBUF=3,
        LAZY_TH=_K3_LAZY_TH,
        IDENT_ROWS=blk_rows == block_size,
        REQ_TOPK=req_topk is not None,
        num_warps=num_warps,
        q_pe_ptr=q_pe,
        qpe_stride_t=0 if q_pe is None else q_pe.stride(0),
        qpe_stride_h=0 if q_pe is None else q_pe.stride(1),
        Q_BF16=q_pe is not None,
        waves_per_eu=1,
        num_ctas=1,
    )
    if kv_splits == 1:
        return (out, lse) if return_lse else out
    if skip_reduce:
        return part_acc[:, :kv_splits], part_m[:, :kv_splits], part_l[:, :kv_splits]
    red_split = 2 if num_queries <= 16 else 1  # small T: more, shorter loads
    red_d = nope // red_split
    _pa_decode_sparse_reduce_gfx1250[(num_queries, num_heads, red_split)](
        part_m,
        part_l,
        part_acc,
        attn_sink,
        kv_indptr,
        kv_indptr,  # extra_indptr: unused
        out,
        *pm_strides,
        *pm_strides,
        *pa_strides,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_heads,
        nope,
        s_pad,
        BLOCK_H=1,
        BLOCK_D=red_d,
        BLOCK_K=block_k,
        HAS_EXTRA=False,
        lse_ptr=lse,
        HAS_LSE=return_lse,
        ALL_SPLITS=True,
        live_splits=kv_splits,
        num_warps=max(1, min(4 if s_pad >= 16 else 1, red_d // 32)),
        waves_per_eu=4,
    )
    return (out, lse) if return_lse else out


def k3_mla_reduce_v_up_gate(partials, w_uv, out, gate=None, attn_sink=None):
    """fp8_k3_mla_640 split partials (sparse_mla_fwd(..., skip_reduce=True)) ->
    out [C, H * V] = (reduce(partials) @ W_UV) * sigmoid(gate), one launch, the
    same bits as the split reduce, the W_UV batched_gemm_bf16 and
    fused_sigmoid_mul. w_uv is [H, 512, V] bf16; gate and out are [C, H * V]
    bf16 with a unit last stride."""
    acc, m, l = partials
    num_queries, live, num_heads = m.shape
    num_heads_w, lat, v = w_uv.shape
    if num_heads_w != num_heads and num_heads_w > num_heads:
        raise ValueError("w_uv heads must match the partials' heads")
    num_heads = num_heads_w
    if lat != K3_MLA_640_NOPE or not w_uv.is_contiguous() or w_uv.dtype != torch.bfloat16:
        raise ValueError("w_uv must be a contiguous bf16 [H, 512, V]")
    for x in (out,) if gate is None else (out, gate):
        if x.shape != (num_queries, num_heads * v) or x.stride(1) != 1:
            raise ValueError("gate / out must be [C, H * V] with a unit last stride")
    if m.stride(2) != 1 or acc.stride(2) != acc.shape[3] or acc.stride(3) != 1:
        raise ValueError("partials must come from sparse_mla_fwd(skip_reduce=True)")
    if attn_sink is None:
        attn_sink = _k3_no_sink(num_heads, m.device)
    s_pad = 1 << (live - 1).bit_length()
    if 8 < num_queries <= 16 or num_queries > 64:
        # Measured slower fused here (16 rows: 32-split slabs; > 64 rows: the
        # row loop): the same three steps as separate launches.
        lat = torch.empty(num_queries, num_heads, lat, dtype=torch.bfloat16, device=m.device)
        nope = K3_MLA_640_NOPE
        red_split = 2 if num_queries <= 16 else 1  # as _forward_k3_640
        _pa_decode_sparse_reduce_gfx1250[(num_queries, num_heads, red_split)](
            m, l, acc, attn_sink,
            *(_k3_zero_indptr(num_queries, m.device),) * 2,  # unused: ALL_SPLITS
            lat, m.stride(0), m.stride(1), m.stride(2), m.stride(0), m.stride(1),
            m.stride(2), *acc.stride(), *lat.stride(), num_heads, nope, s_pad,
            BLOCK_H=1, BLOCK_D=nope // red_split, BLOCK_K=32, HAS_EXTRA=False,
            lse_ptr=None, HAS_LSE=False, ALL_SPLITS=True, live_splits=live,
            num_warps=4 if s_pad >= 16 else 1, waves_per_eu=4,
        )  # fmt: skip
        from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16
        from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul

        batched_gemm_bf16(
            lat.transpose(0, 1), w_uv.transpose(1, 2), dtype=torch.bfloat16,
            YQ=out.view(num_queries, num_heads, v).transpose(0, 1),
        )  # fmt: skip
        return out if gate is None else fused_sigmoid_mul(out, gate)
    block_n = 64
    rows = 1 if num_queries <= 8 else min(8, num_queries // 8)  # rows share W_UV
    _k3_reduce_v_up_gate[(triton.cdiv(num_queries, rows), num_heads, triton.cdiv(v, block_n))](
        m,
        l,
        acc,
        attn_sink,
        w_uv,
        out if gate is None else gate,
        out,
        num_queries,
        live,
        m.stride(0),
        m.stride(1),
        acc.stride(0),
        acc.stride(1),
        0 if gate is None else gate.stride(0),
        out.stride(0),
        H=num_heads,
        V=v,
        S_PAD=s_pad,
        ROWS=rows,
        BLOCK_N=block_n,
        HAS_GATE=gate is not None,
        num_warps=4,
    )
    return out


def _fp8_paged_map(cache, base_ptr, row):
    """(row offset, block stride in rows, log2 block size) of a [nb, block, row]
    fp8 cache read from base_ptr, slot s being row offset + (s // block) * stride
    + s % block. None if _sparse_mla_fp8 cannot address it: an offset or page
    pitch that is not whole rows, or a block size that is not a power of two."""
    off = cache.data_ptr() - base_ptr
    block = cache.shape[1]
    if off % row or cache.stride(0) % row or block & (block - 1):
        return None
    return off // row, cache.stride(0) // row, block.bit_length() - 1


def _fp8_plan(num_queries, num_heads, avg_topk, two_loops):
    """(heads per program, split count) for _sparse_mla_fp8."""
    num_cus = get_num_sms()
    # 64 heads once that alone fills the CUs. Not for the two-loop kernel at 64
    # heads: it spills there and 32 is faster.
    if (
        num_heads % 64 == 0
        and num_queries * (num_heads // 64) >= num_cus
        and not (two_loops and num_heads == 64)
    ):
        return 64, 1
    # Short rows: fewer heads per program beats splitting, whose partials cost
    # more than the extra gathers.
    if math.ceil(avg_topk / 64) < 16:
        for g in (32, 16, 8):
            if num_heads % g == 0 and num_queries * (num_heads // g) >= num_cus // 2:
                return g, 1
    g = min(32, num_heads)
    return g, _mla_num_splits(num_queries, num_heads // g, avg_topk)


def _sparse_mla_fwd_gfx950_fp8(
    q,
    q_scale,
    kv_buffer,
    cache,
    block_size,
    kv_scale,
    kv_indptr,
    kv_indices,
    softmax_scale,
    out,
    *,
    kv_splits,
    attn_sink,
    return_lse,
    extra_kv,
    extra_kv_scale,
    extra_indptr,
    extra_indices,
    inv_rope_positions,
    inv_rope_cos_sin_cache,
    out_mxfp8,
):
    """gfx950's kernel for a per-tensor fp8 cache with fp8 dots
    (_gluon_kernels/gfx950/attention/sparse_mla_fp8.py) and, when split, the
    generic merge. Returns (out, lse or None), or None if the kernel cannot
    address the caches. cache and block_size come from _cache_pointers.

    A flat pool is one list of row ids, a paged one maps slot ids to rows. With
    extra_kv (SWA cache as kv_buffer, the compressed top-k cache as
    extra_kv), both caches in one allocation under one scale are read as one list
    in one loop, from the lower of the two; otherwise in two loops, each from its
    own cache. Host metadata only (storage pointers, strides, scale identity):
    safe under graph capture."""
    C, H, row = q.shape
    if cache.numel() == 0 or (extra_kv is not None and extra_kv.numel() == 0):
        return None  # an empty key list still gathers row 0
    kv, x_kv, x_ks = cache, None, None
    main = extra = (None, None, 0)
    if extra_kv is not None:
        main_u8 = kv_buffer.view(torch.uint8)
        x_u8 = extra_kv.view(torch.uint8)
        one_alloc = (
            main_u8.untyped_storage().data_ptr() == x_u8.untyped_storage().data_ptr()
        )
        one_scale = extra_kv_scale.data_ptr() == kv_scale.data_ptr()
        # mapping tricks so both indices can read from the same kv pool, if it is shared
        if one_alloc and one_scale:
            # one u8 view over both caches, from the lower one: the base of both
            lo = min(main_u8, x_u8, key=torch.Tensor.data_ptr)
            end = max(t.data_ptr() + max_addressable_bytes(t) for t in (main_u8, x_u8))
            kv = lo.new_empty(0).set_(
                lo.untyped_storage(),
                lo.data_ptr() - lo.untyped_storage().data_ptr(),
                (end - lo.data_ptr(),),
            )
            main = _fp8_paged_map(main_u8, kv.data_ptr(), row)
            extra = _fp8_paged_map(x_u8, kv.data_ptr(), row)
        else:
            kv, x_kv = main_u8, x_u8
            main = _fp8_paged_map(main_u8, main_u8.data_ptr(), row)
            extra = _fp8_paged_map(x_u8, x_u8.data_ptr(), row)
            if not one_scale:
                x_ks = extra_kv_scale
    elif block_size > 1:
        main = _fp8_paged_map(cache, cache.data_ptr(), row)
    elif cache.stride(0) != row or cache.stride(1) != 1:
        return None
    if main is None or extra is None:
        return None

    _check_epilogue(q, out, inv_rope_positions, inv_rope_cos_sin_cache, out_mxfp8)
    inv_rope = inv_rope_positions is not None
    mxfp8 = out_mxfp8 is not None
    # the output epilogue's arguments, shared with the merge
    epilogue = {
        "pos_ptr": inv_rope_positions,
        "cos_sin_ptr": inv_rope_cos_sin_cache,
        "cs_stride": inv_rope_cos_sin_cache.stride(0) if inv_rope else 0,
        "out_scale_ptr": out_mxfp8[1] if mxfp8 else None,
        "os_stride0": out_mxfp8[1].stride(0) if mxfp8 else 0,
    }
    if mxfp8:
        out = out_mxfp8[0].view(C, H, 512)
    else:
        out = _check_out(out, q, 512)
    lse = (
        torch.empty((C, H), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )

    avg_topk = kv_indices.numel() / max(1, C)
    if extra_kv is not None:
        avg_topk += extra_indices.numel() / max(1, C)
    block_h, num_splits = _fp8_plan(C, H, avg_topk, x_kv is not None)
    if kv_splits is not None:
        num_splits = max(1, int(kv_splits))
    split = num_splits > 1
    P = _launch_splits(num_splits)
    if split:
        part_m = torch.empty((C, P, H), dtype=torch.float32, device=q.device)
        part_l = torch.empty_like(part_m)
        part_acc = torch.empty((C, P, H, 512), dtype=torch.bfloat16, device=q.device)
    else:
        part_m = part_l = part_acc = None
    # A row's head blocks run back to back on one XCD (Program.initialize), so
    # the later blocks' gathers hit its L2.
    head_blocks = H // block_h
    xcds = get_num_xcds()
    if head_blocks > 1:
        grid = (triton.cdiv(C, xcds) * xcds * head_blocks, 1, P)
    else:
        grid = (C, 1, P)
    # buffer loads take signed 32-bit offsets; a cache past them gathers in 64 bit
    addr64 = any(
        max_addressable_bytes(t) >= 2**31 - 1 for t in (kv, x_kv) if t is not None
    )
    q_bf16 = q.dtype == torch.bfloat16
    rope = row - 512
    _sparse_mla_fp8[grid](
        q_ptr=q if q_bf16 else q.view(torch.uint8),
        kv_ptr=kv,
        out_ptr=None if split else out,
        indptr_ptr=kv_indptr,
        idx_ptr=kv_indices,
        sink_ptr=attn_sink,
        q_scale_ptr=None if q_bf16 else q_scale,
        ks_ptr=kv_scale,
        lse_ptr=None if split else lse,
        part_m_ptr=part_m,
        part_l_ptr=part_l,
        part_acc_ptr=part_acc,
        x_indptr_ptr=extra_indptr,
        x_idx_ptr=extra_indices,
        main_row0=main[0],
        main_stride=main[1],
        extra_row0=extra[0],
        extra_stride=extra[1],
        x_kv_ptr=x_kv,
        x_ks_ptr=x_ks,
        num_queries=C,
        num_heads=H,
        sm_scale=softmax_scale,
        num_splits=num_splits,
        q_stride0=q.stride(0),
        q_stride1=q.stride(1),
        out_stride0=out.stride(0),
        out_stride1=out.stride(1),
        BLOCK_H=block_h,
        ROPE_TAIL=rope,
        # how far (log2) a score may beat the running max before the max moves;
        # most tiles then skip the accumulator rescale. 0 is the exact max.
        LAZY_LOG2=8,
        ADDR64=addr64,
        MAIN_BLOCK_LOG2=main[2],
        EXTRA_BLOCK_LOG2=extra[2],
        HEAD_BLOCKS=head_blocks,
        NUM_XCDS=xcds,
        **epilogue,
        # the RoPE tile needs key waves: 64 heads take 8 waves there
        num_warps=8 if (rope and block_h == 64) else 4,
        waves_per_eu=2,
        # no AGPRs: Triton 3.9's LLVM infers it, 3.8's splits the budget in two
        llvm_fn_attrs="amdgpu-agpr-alloc=0",
        enable_fp_fusion=True,
    )
    if split:
        _sparse_mla_reduce_gfx950[(C, H)](
            part_m,
            part_l,
            part_acc,
            attn_sink,
            out,
            out.stride(0),
            out.stride(1),
            part_m.stride(0),
            part_m.stride(1),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            H,
            HAS_SINK=attn_sink is not None,
            HEAD_SIZE=512,
            BLOCK_M=1,
            NUM_SPLITS=P,
            HEAD_ALIGNED=True,
            ADAPTIVE_SPLITS=True,
            lse_ptr=lse,
            HAS_LSE=lse is not None,
            **epilogue,
            ROPE_DIM=64,
            INV_ROPE=inv_rope,
            OUT_MXFP8=mxfp8,
            # a 2-split tile spans two warps; more would hold duplicate lanes
            num_warps=min(4, P),
            enable_fp_fusion=True,
        )
    return out, lse


def sparse_mla_fwd(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    softmax_scale: float,
    *,
    kv_scale: torch.Tensor | None = None,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    kv_splits: int | None = None,
    skip_reduce: bool = False,
    has_invalid: bool = False,
    dot_precision: str = "bf16",
    q_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    attn_sink: torch.Tensor | None = None,
    extra_kv: torch.Tensor | None = None,
    extra_indptr: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_kv_scale: torch.Tensor | None = None,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
    out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    kv_format: str | None = None,
    keys_per_row: int | None = None,
    req_topk: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sparse (top-k gathered) MLA attention.

    Everything after softmax_scale is keyword-only: kv_indptr and kv_indices are
    both flat int32, so a positional mix-up would type-check and return garbage.

    Supported KV cache formats. The format is inferred from kv_buffer's shape,
    dtype and kv_scale; each row gives what the caller has to pass. R is the
    QK width, kv_lora_rank + qk_rope_head_dim. fp8 is read in the arch's native
    encoding: e4m3fnuz on gfx942, OCP e4m3 on gfx950. gfx942 takes fp8_scalar
    under either dot precision and fp8_dsv32_mla under bf16 dots. fp8 q and the
    other fp8 formats are gfx950-only.

        format         kv_buffer                     kv_scale        geometry args
        bf16           [slots, R], [nb, block, R],   None            as the model
                       [slots, 1, 1, R]; bf16
        fp8_scalar     same shapes, fp8 or uint8     [1] f32         as the model
                       (GLM-5.x; the only format
                       that runs dot_precision="fp8")
        fp8_g64        [slots, D] fp8 or uint8       [slots, D//64]  kv_lora_rank=D,
                       (uniform pool, rope inside)   f32             qk_rope_head_dim=0
        fp8_dsv32_mla  [nb, block, 656] uint8        None            512 / 64
                       (DeepSeek-V3.2, Kimi-K3; vLLM
                       fp8_ds_mla: 512 fp8 | 4 f32
                       per-128 | 64 bf16 rope)
        fp8_dsv4_mla   [nb, block, 584] uint8        None            ignored
                       (DeepSeek-V4; vLLM fp8_ds_mla:
                       448 fp8 | 64 bf16 rope + 8 B
                       UE8M0 trailer per block)
        fp8_k3_mla_640 [nb, block, 640] or [rows,    None            512 / 64
                       640] uint8 (Kimi-K3.1, gfx1250
                       only: 512 fp8 | 64 fp8 rope |
                       18 B E8M0 | pad). Never
                       inferred: pass kv_format.

    Geometry, set by qk_rope_head_dim: separated rope (DeepSeek-V3.2,
    GLM-5.1/5.2), where the query is the latent plus an appended rope and V is
    the latent; rope-free (GLM-5.3-Flash), qk_rope_head_dim=0, where the query
    is the latent alone. DeepSeek-V4 keeps its rope inside the 512-wide row
    (448 nope + 64 rope) with V the whole row; that layout is fixed by the cache
    format, so the geometry args (kv_lora_rank and qk_rope_head_dim) are not
    read for it. A bf16 pool carries no rope information, so a rope-inside or
    rope-free model on a bf16 cache must pass qk_rope_head_dim=0.

    Args:
        q: [C, H, kv_lora_rank + qk_rope_head_dim] queries, one row per
            query token (prefill and decode alike).
        qk_rope_head_dim: width of the appended rope. 0 means rope-free, and
            the QK contraction becomes a single dot over kv_lora_rank.
        kv_buffer: the KV pool, one of the formats in the table above.
        kv_indptr: [C + 1] int32 prefix sum of per-query index counts.
        kv_indices: flat int32 GLOBAL slot ids into the pool.
        softmax_scale: the layer's softmax scale.
        kv_scale: f32 cache scale, shape per the table; the packed formats
            carry their own scales and take None.
        kv_splits: split-K override; default follows the occupancy policy.
        skip_reduce: with split-K active, return (part_acc, part_m, part_l)
            instead of launching the combine.
        has_invalid: index stream carries -1 sentinels (masked out). Default
            False.
        attn_sink: optional [H] f32 per-head sink: exp(sink) joins the softmax
            denominator (and the LSE) as a virtual key. None means no sink,
            which is not the same as a zero sink.
        extra_kv, extra_indptr, extra_indices: a second segment attended in the
            same pass, for the SWA-window + top-k two-loop. All three together,
            and gfx950-only, including when both segments are fp8_scalar. Either
            both segments are fp8_scalar block caches (each with its own [1] f32
            scale; either dot_precision) or both are fp8_dsv4_mla / bf16 block
            caches (bf16 dots).
        extra_kv_scale: the extra segment's [1] f32 scale when it is
            fp8_scalar; defaults to kv_scale.
        dot_precision: what the QK and PV matrix-core ops run in.

            "bf16" (default): the KV tile is dequantized to bf16 on its way
                into LDS and both dots are bf16. Works with every cache format
                the arch takes: all of them on gfx950, and bf16, fp8_scalar and
                fp8_dsv32_mla on gfx942.
            "fp8": the cache's own code points go to the fp8 matrix core with no
                dequant, and the per-tensor scale folds outside the tile loop.
                tensor scale fp8 kv cache only; gfx942 and gfx950.

            q is adapted to the choice. bf16 q is quantized in the kernel
            prologue, one scale per (query, head-block) tile (per head on gfx950's
            fp8_scalar kernel); fp8 q is passed
            straight through, and fp8 q under "bf16" dots is widened in-kernel.

        q_scale: scalar f32, required when q arrives already fp8 (the scale it
            was quantized with; the aiter asm convention). Ignored for bf16 q,
            which the kernel quantizes itself when dot_precision="fp8".
        out: optional [C, H, >= kv_lora_rank] bf16 destination.
        return_lse: also return the natural-log log-sum-exp, [C, H] f32, for
            merging partials across context-parallel ranks. A fully masked row
            reports -inf.
        inv_rope_positions, inv_rope_cos_sin_cache: [C] positions and [P, 64]
            f32 (cos | sin). The trailing 64 lanes of each output row are
            rotated back (inverse GPT-J RoPE) before the store. DeepSeek-V4
            caches only (fp8_dsv4_mla, fp8_g64, the two-loop), whose rope lives
            inside the row, and gfx950's 512-wide fp8_scalar with fp8 dots.
        out_mxfp8: (data [C, H * D] e4m3, scale [C, H * D // 32] uint8 E8M0) in
            place of out, for the same caches: the output is stored
            MXFP8-quantized, one scale per 32 lanes, and data viewed as
            [C, H, D] is returned. It matches vLLM's inverse-RoPE + MXFP8
            pass on the bf16 rows up to rounding.

        kv_format: None infers the format as above. "fp8_k3_mla_640" names the
            Kimi-K3.1 record, whose shape alone would be ambiguous. q is then
            bf16 [C, H, 576] or the bf16 pair (q_nope [C, H, 512], q_pe [C, H,
            64]), both quantized inside the kernel with k3_mla_640_q_pack's
            bits, or the packed uint8 [C, H, 640] of k3_mla_640_q_pack; kv_indices are record rows, block * block_size +
            pos. One kernel serves decode and prefill; kv_splits=1 is the
            single pass. Takes kv_splits, skip_reduce, has_invalid, attn_sink,
            out, return_lse and keys_per_row; the other options are rejected.
            return_lse is the LSE of the row's valid keys, exactly -inf (with
            out 0) when it has none, and excludes skip_reduce and attn_sink.
        keys_per_row: fp8_k3_mla_640 only. How many keys a row typically
            attends, for choosing the split count when kv_splits is None. The
            default, len(kv_indices) / C, over-splits when the list is
            allocated for more keys than the rows hold (a DCP rank: pass about
            top_k / dcp). A plain int; no device tensor is read for it.
        req_topk: fp8_k3_mla_640 only, (topk [C, W], req_id [C], block_table
            [num_reqs, max_blocks]), all int32: fuses vLLM's
            convert_req_index_to_global_index. Entry k < kv_indptr[c + 1] -
            kv_indptr[c] of row c is the position topk[c, k] in request
            req_id[c], read from block block_table[req_id[c], pos // block_size]
            of kv_buffer; a negative position, or one past the table, reads
            row 0 as the ROCm convert's 0 does, or with has_invalid is masked as
            its -1 would be. kv_indices is then unused.

    Returns:
        (out, lse), out is
        [C, H, kv_lora_rank] bf16 (the latent V), lse is None unless return_lse.
    """
    q_pair, q = q, q[0] if isinstance(q, (tuple, list)) else q
    if q.ndim != 3:
        raise ValueError(f"expected q=[C, H, d_qk], got {tuple(q.shape)}")
    num_queries, num_heads, d_qk = q.shape
    if q_pair is not q and kv_format != "fp8_k3_mla_640":
        raise ValueError("q as (q_nope, q_pe) is an fp8_k3_mla_640 option")
    if kv_format == "fp8_k3_mla_640":
        rejected = {
            "kv_scale": kv_scale,
            "q_scale": q_scale,
            "extra_kv": extra_kv,
            "inv_rope_positions": inv_rope_positions,
            "out_mxfp8": out_mxfp8,
            "dot_precision": None if dot_precision == "bf16" else dot_precision,
        }
        rejected = [k for k, v in rejected.items() if v is not None]
        if rejected or (kv_lora_rank, qk_rope_head_dim) != (512, 64):
            raise ValueError(f"fp8_k3_mla_640 is 512 / 64 and does not take {rejected}")
        indices = kv_indices if req_topk is None else kv_indptr
        _check_index_stream(kv_indptr, indices, num_queries, q.device)
        res = _forward_k3_640(
            q_pair,
            kv_buffer,
            kv_indptr,
            kv_indices,
            softmax_scale,
            kv_splits=kv_splits,
            skip_reduce=skip_reduce,
            has_invalid=has_invalid,
            out=out,
            attn_sink=attn_sink,
            return_lse=return_lse,
            keys_per_row=keys_per_row,
            req_topk=req_topk,
        )
        return res if isinstance(res, tuple) else (res, None)
    if kv_format is not None:
        raise ValueError(f"unknown kv_format {kv_format!r}")
    if keys_per_row is not None or req_topk is not None:
        raise ValueError("keys_per_row and req_topk are fp8_k3_mla_640 options")
    fmt = _classify_cache(q, kv_buffer, kv_lora_rank, qk_rope_head_dim, kv_scale)
    _LOGGER.info(
        "SPARSE_MLA_FWD: q=%s kv_buffer=%s %s kv_indices=%s fmt=%s",
        tuple(q.shape),
        tuple(kv_buffer.shape),
        kv_buffer.dtype,
        tuple(kv_indices.shape),
        fmt,
    )
    _check_geometry(fmt, d_qk, kv_lora_rank, qk_rope_head_dim)
    _check_index_stream(kv_indptr, kv_indices, num_queries, q.device)
    if attn_sink is not None and attn_sink.numel() != num_heads:
        raise ValueError(
            f"attn_sink must have one entry per head ({num_heads}), got "
            f"{tuple(attn_sink.shape)}"
        )
    extra = (extra_kv, extra_indptr, extra_indices)
    has_extra = all(a is not None for a in extra)
    if any(a is not None for a in extra) and not has_extra:
        raise ValueError("extra_kv, extra_indptr and extra_indices go together")
    if has_extra and arch_info.get_arch() not in PACKED_ARCHS:
        # fp8_scalar extra never reaches _forward_paged and would launch the
        # kernel below. The two-loop stays gfx950-only for every cache format.
        _check_packed_arch(arch_info.get_arch())
    if has_extra:
        # The SWA-window + top-k two-loop: both segments are block caches the
        # dsv4 decoder reads. A flat main pool would silently drop the extra one.
        if kv_buffer.ndim != 3 or fmt not in ("fp8_dsv4_mla", "bf16", "fp8_scalar"):
            raise ValueError(
                "the two-loop needs a 3-D block cache (fp8_dsv4_mla, bf16 or "
                f"fp8_scalar) as kv_buffer, got {fmt}"
            )
        if fmt == "fp8_scalar":
            if extra_kv_scale is None:
                extra_kv_scale = kv_scale
            extra_fmt = _classify_cache(
                q,
                extra_kv,
                kv_lora_rank,
                qk_rope_head_dim,
                extra_kv_scale,
                what="extra_kv",
            )
            if extra_kv.ndim != 3 or extra_fmt != "fp8_scalar":
                raise ValueError(
                    "an fp8_scalar kv_buffer needs a 3-D fp8_scalar extra_kv, got "
                    f"{extra_fmt}"
                )
        else:
            extra_fmt = _classify_cache(
                q, extra_kv, kv_lora_rank, qk_rope_head_dim, None, what="extra_kv"
            )
            if extra_kv.ndim != 3 or extra_fmt not in ("fp8_dsv4_mla", "bf16"):
                raise ValueError(
                    f"extra_kv must be a 3-D fp8_dsv4_mla or bf16 block cache, got "
                    f"{extra_fmt}"
                )
        _check_index_stream(
            extra_indptr, extra_indices, num_queries, q.device, what="extra_"
        )
    if fmt in ("fp8_dsv4_mla", "fp8_g64") or (has_extra and fmt != "fp8_scalar"):
        return _forward_paged(
            q,
            kv_buffer,
            kv_indptr,
            kv_indices,
            softmax_scale,
            kv_scale,
            kv_splits,
            skip_reduce,
            has_invalid,
            dot_precision,
            q_scale,
            out,
            return_lse,
            attn_sink,
            extra_kv,
            extra_indptr,
            extra_indices,
            inv_rope_positions,
            inv_rope_cos_sin_cache,
            out_mxfp8,
        )
    arch = arch_info.get_arch()
    assert arch in SUPPORTED_ARCHS, f"sparse_mla_fwd does not support {arch}"
    _check_fp8_arch(arch, fmt, q.dtype)
    q_is_fp8 = q.dtype == torch.float8_e4m3fn
    if q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(
            f"q must be bf16 or float8_e4m3fn, got {q.dtype}"
            + (
                " (fnuz is a different encoding from what the matrix core reads)"
                if "fnuz" in str(q.dtype)
                else ""
            )
        )
    if q_is_fp8:
        # Caller-quantized q, tensor scale
        if q_scale is None:
            raise ValueError("fp8 q needs q_scale (the scale it was quantized with)")
        if q_scale.numel() != 1:
            raise ValueError(
                f"q_scale must be a single per-tensor value, got "
                f"{tuple(q_scale.shape)}; per-head q scales are not supported"
            )
        q_scale = q_scale.reshape(1).to(torch.float32).contiguous()
    cache, alt, scl, block_size = _cache_pointers(fmt, kv_buffer, d_qk, kv_scale)
    if has_extra:
        x_cache, x_alt, x_scl, x_block_size = _cache_pointers(
            fmt, extra_kv, d_qk, extra_kv_scale
        )
        extra_indices = _as_int32_contiguous_1d(extra_indices)
        extra_indptr = _as_int32_contiguous_1d(extra_indptr)
    fp8_dots = _resolve_dot_precision(dot_precision, fmt, arch)
    if not q_is_fp8:
        # q_scale describes an fp8 q's encoding. With bf16 q the kernel quantizes
        # per (query, head-block) tile when the dots are fp8, so a caller-supplied
        # scale has nothing to apply to; callers pass layer._q_scale regardless.
        q_scale = None
    kv_indices = _as_int32_contiguous_1d(kv_indices)
    kv_indptr = _as_int32_contiguous_1d(kv_indptr)
    has_sink = attn_sink is not None
    if has_sink:
        attn_sink = attn_sink.reshape(-1).to(torch.float32).contiguous()
    else:
        # The kernel still wants a live pointer for the compile-time-elided slot.
        attn_sink = torch.empty(1, device=q.device, dtype=torch.float32)

    epilogue = inv_rope_positions is not None or out_mxfp8 is not None
    # gfx950's fp8 kernel, where it can address the caches. -1 sentinels and
    # skip_reduce run the generic one, and the epilogue needs the rope inside the
    # row.

    # Custom kernel for better performance
    if (
        arch == "gfx950"
        and fmt == "fp8_scalar"
        and fp8_dots
        and not skip_reduce
        and not has_invalid
        and kv_lora_rank == 512
        and qk_rope_head_dim in (0, 64)
        and num_heads in (8, 16, 32, 64, 128)
        and not (epilogue and qk_rope_head_dim)
    ):
        res = _sparse_mla_fwd_gfx950_fp8(
            q,
            q_scale,
            kv_buffer,
            cache,
            block_size,
            kv_scale,
            kv_indptr,
            kv_indices,
            softmax_scale,
            out,
            kv_splits=kv_splits,
            attn_sink=attn_sink if has_sink else None,
            return_lse=return_lse,
            extra_kv=extra_kv,
            extra_kv_scale=extra_kv_scale,
            extra_indptr=extra_indptr,
            extra_indices=extra_indices,
            inv_rope_positions=inv_rope_positions,
            inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
            out_mxfp8=out_mxfp8,
        )
        if res is not None:
            return res
    if epilogue:
        raise ValueError(
            "the inverse-RoPE / MXFP8 output epilogue needs a DeepSeek-V4 cache, "
            "or a 512-wide fp8_scalar one with dot_precision='fp8' on gfx950, got "
            f"{fmt}"
        )

    # Tuned launch config (gfx950 / MI355). H < 16 runs natively at
    # BLOCK_M = next_pow2(H) instead of padding heads
    block_m = 16 if num_heads >= 16 else max(8, 1 << (num_heads - 1).bit_length())
    cfg = _get_config(fp8_dots=fp8_dots)
    block_k = cfg["BLOCK_K"]
    num_warps = cfg["num_warps"]

    def _rows(c, bs):
        return c.shape[0] * bs if c.ndim >= 2 else c.shape[0]

    num_rows = _rows(cache, block_size)
    avg_main = kv_indices.numel() / max(1, num_queries)
    avg_extra = extra_indices.numel() / max(1, num_queries) if has_extra else 0.0
    avg_topk = avg_main + avg_extra
    if not has_extra:
        # The extra segment's slots alias the main one (HAS_EXTRA=False).
        x_cache, x_alt, x_scl, x_block_size = cache, alt, scl, block_size
        extra_indices, extra_indptr = kv_indices, kv_indptr
    x_num_rows = _rows(x_cache, x_block_size)

    # Alignment hint for cs0 so row gathers can vectorize.
    cs0_align = 1
    for a in (16, 8, 4, 2):
        if int(cache.stride(0)) % a == 0 and int(x_cache.stride(0)) % a == 0:
            cs0_align = a
            break
    # buffer_load carries a signed 32-bit offset
    MAX_BYTES = 2**31 - 1
    use_buffer_load = max_addressable_bytes(cache) < MAX_BYTES
    x_use_buffer_load = max_addressable_bytes(x_cache) < MAX_BYTES
    idx_use_buffer_load = (
        max_addressable_bytes(kv_indices) < MAX_BYTES
        and max_addressable_bytes(extra_indices) < MAX_BYTES
    )

    head_aligned = num_heads % block_m == 0
    heads_blocks = (num_heads + block_m - 1) // block_m
    out = _check_out(out, q, kv_lora_rank)
    if return_lse and skip_reduce:
        raise ValueError("return_lse needs the combine, so skip_reduce cannot be set")
    # A live pointer either way, like attn_sink below.
    lse = (
        torch.empty((num_queries, num_heads), dtype=torch.float32, device=q.device)
        if return_lse
        else torch.empty(1, dtype=torch.float32, device=q.device)
    )

    if kv_splits is not None:
        num_splits = max(1, int(kv_splits))
    else:
        num_splits = _mla_num_splits(num_queries, heads_blocks, avg_topk, block_k)
    main_splits = num_splits
    if has_extra and avg_main > 0:
        # Splitting the SWA window past its tile count only makes masked tiles.
        main_splits = max(1, min(num_splits, math.ceil(avg_main / block_k)))
    # skip_reduce hands the partials to the caller, so only our own reduce pads.
    grid_splits = num_splits if skip_reduce else _launch_splits(num_splits)

    if num_splits > 1:
        part_m = torch.empty(
            (num_queries, grid_splits, num_heads), dtype=torch.float32, device=q.device
        )
        part_l = torch.empty_like(part_m)
        # bf16 partials halve the split-K HBM traffic; skip_reduce hands the
        # partials back to the caller and keeps f32.
        part_acc = torch.empty(
            (num_queries, grid_splits, num_heads, kv_lora_rank),
            dtype=torch.float32 if skip_reduce else torch.bfloat16,
            device=q.device,
        )
        pm_stride0, pm_stride_s = part_m.stride(0), part_m.stride(1)
        pa_stride0, pa_stride_s, pa_stride_h = (
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
        )
    else:
        part_m = part_l = part_acc = out  # unused placeholders (never dereferenced)
        pm_stride0 = pm_stride_s = pa_stride0 = pa_stride_s = pa_stride_h = 0

    # Dequant chunking. The gather layout puts 32 of a wave's 64 lanes along a row
    # (16 B each, 512 B) and the other 32 on a second row; col_reps is how many
    # such spans each lane holds, which is what makes a column split a free
    # register rename.
    col_reps = kv_lora_rank // 512
    chunk_axis = 1 if col_reps >= 4 else 0
    nope_chunk = max(1, block_k // 4) if chunk_axis == 0 else min(128, kv_lora_rank)
    async_lds_on, block_k, waves_per_eu = _async_launch_config(
        fp8_dots,
        has_invalid,
        num_queries,
        heads_blocks,
        num_splits,
        avg_topk,
        use_buffer_load,
        uni_tile=True,
        has_extra=has_extra,
        block_k=block_k,
    )
    # bf16-staged tiles only; fp8 dots stage raw fp8 in their own layout, and
    # gfx950's rope-free walk (16x16x32, STAGED_K32) pads its own tile.
    own_pad = arch == "gfx950" and not qk_rope_head_dim
    kv_lds_pad = (
        16 if num_queries >= _PREFILL_MIN_ROWS and not fp8_dots and not own_pad else 0
    )
    _check_lds_budget(
        arch, block_k, kv_lora_rank, qk_rope_head_dim, kv_lds_pad, fp8_dots
    )

    # The 32/64-head programs and the decode XCD remap below are tuned on gfx950.
    staged = fmt == "fp8_scalar" or (fmt == "bf16" and qk_rope_head_dim == 0)
    if arch == "gfx950" and staged and num_heads in (32, 64) and not async_lds_on:
        # 32- or 64-head programs (_staged_block_m).
        block_m = _staged_block_m(
            num_heads, num_queries, num_splits, max(avg_main, avg_extra) / block_k
        )
        if block_m > 16:
            num_warps = 8
            head_aligned = num_heads % block_m == 0
            heads_blocks = (num_heads + block_m - 1) // block_m

    # Q is read once per query without split-K, and re-read by every split
    q_cache = ".cg" if num_splits == 1 else ""
    # Decode keeps neighbouring rows on one XCD: a spec-decode request's rows read
    # nearly the same KV rows and share its L2. Prefill rows gain nothing from it.
    xcd_remap = (
        get_num_xcds() if arch == "gfx950" and num_queries < _PREFILL_MIN_ROWS else 0
    )
    grid = (num_queries, grid_splits, heads_blocks)
    _sparse_mla_gfx950[grid](
        q,
        cache,
        alt,
        kv_indices,
        kv_indptr,
        x_cache,  # extra_* segment; aliases main when HAS_EXTRA=False
        x_alt,
        extra_indices,
        extra_indptr,
        attn_sink,
        out,
        part_m,
        part_l,
        part_acc,
        scl,  # f32 side-channel: k_scale ("fp8_scalar") / f32 view ("fp8_dsv32_mla")
        x_scl,  # extra segment's, unread when HAS_EXTRA=False
        float(softmax_scale),
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        cache.stride(0),
        x_cache.stride(0),
        num_rows,
        x_num_rows,
        pm_stride0,
        pm_stride_s,
        pa_stride0,
        pa_stride_s,
        pa_stride_h,
        num_heads,
        HAS_EXTRA=has_extra,
        HAS_SINK=has_sink,
        MAIN_FMT=fmt,
        EXTRA_FMT=fmt,
        MAIN_BLOCK_SIZE=block_size,
        EXTRA_BLOCK_SIZE=x_block_size,
        CS0_ALIGN=cs0_align,
        NOPE_DIM=kv_lora_rank,
        ROPE_DIM=qk_rope_head_dim,
        HEAD_SIZE=kv_lora_rank,
        ROPE_SEPARATE=qk_rope_head_dim > 0,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        num_splits=num_splits,
        SPLIT_K=num_splits > 1,
        HEAD_ALIGNED=head_aligned,
        NOPE_CHUNK=nope_chunk,
        CHUNK_AXIS=chunk_axis,
        PART_STORE_CACHE="",
        UNI_TILE=True,
        GRID_ORDER="qsh",
        Q_CACHE=q_cache,
        XCD_REMAP=xcd_remap,
        main_num_splits=main_splits,
        ADAPTIVE_SPLITS=num_splits > 1,
        DEQ="none",
        MAIN_USE_BUFFER_LOAD=use_buffer_load,
        EXTRA_USE_BUFFER_LOAD=x_use_buffer_load,
        IDX_BUFFER_LOAD=idx_use_buffer_load,
        HAS_INVALID=has_invalid,
        FP8_MFMA=fp8_dots,
        FP8_FNUZ=arch in FNUZ_ARCHS,
        ASYNC_LDS=async_lds_on,
        GATHER_CACHE="",
        KV_LDS_PAD=kv_lds_pad,
        q_scl_ptr=q_scale,
        Q_FP8=q_is_fp8,
        lse_ptr=lse,
        HAS_LSE=return_lse,
        num_warps=num_warps,
        waves_per_eu=waves_per_eu,
        enable_fp_fusion=True,
    )

    if num_splits == 1:
        return out, (lse if return_lse else None)
    if skip_reduce:
        return part_acc, part_m, part_l

    # One head per reduce workgroup
    rgrid = (num_queries, num_heads)
    _sparse_mla_reduce_gfx950[rgrid](
        part_m,
        part_l,
        part_acc,
        attn_sink,
        out,
        out.stride(0),
        out.stride(1),
        pm_stride0,
        pm_stride_s,
        pa_stride0,
        pa_stride_s,
        pa_stride_h,
        num_heads,
        HAS_SINK=has_sink,
        HEAD_SIZE=kv_lora_rank,
        BLOCK_M=1,
        NUM_SPLITS=grid_splits,
        HEAD_ALIGNED=True,
        ADAPTIVE_SPLITS=num_splits > 1,
        lse_ptr=lse,
        HAS_LSE=return_lse,
        # A 2-split tile spans two warps; more warps would hold duplicate lanes.
        num_warps=min(4, grid_splits),
        enable_fp_fusion=True,
    )
    return out, (lse if return_lse else None)
