# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Causal prefill attention of bf16 queries over a paged FP8 (e4m3) KV cache on BF16 MFMAs (gfx950): 8 query heads
per KV head, head dim 128, 32-token pages; the cached prefix and the new tokens in one launch.

Inputs: bf16 queries ``[T, 8, 128]`` (packed sequences, ``cu_seqlens_q``), the layer's cache ``[pages, 1, 32, 256]``
(per token K then V, e4m3 or uint8, any page stride below 2 GiB), int32 block table and KV lengths, fp32 per-tensor
K/V descales, and optionally the new tokens' own bf16 K/V ``k_new`` / ``v_new`` ``[T, 1, 128]`` (any token stride).
Query ``i`` of a sequence with ``n`` new tokens and KV length ``L`` attends keys ``0 .. L - n + i``. With ``k_new`` / ``v_new`` the new
tokens' keys and values are those bf16 values and only the prefix ``0 .. L - n - 1`` is read from the cache; without
them they are read back from the cache. Cached K/V are converted e4m3 -> bf16 exactly, QK and PV run on BF16 MFMAs with
fp32 accumulation, P is rounded to bf16, the softmax is fp32; with split-K the partials are combined in fp32.

Split-K over the KV range is chosen per call by ``plan_splits`` (a makespan model over the non-empty q-blocks of the
batch, after the one of ``flash_attn_func_fp8_gfx950``). Kernels: ``kernels/fp8kv_prefill_gfx950``. Ported from the
amd-kernels package ``attention/fp8kv_prefill_bf16mfma_gqa8_d128_p32``; the device code is unchanged.
"""

import functools

import torch

from .kernels.fp8kv_prefill_gfx950.op_combine import dualwave_splitk_workspace_elems

H, HKV, D, PAGE = 8, 1, 128, 32
BLOCK_M, BLOCK_N = 256, 64
SPLITS = (1, 2, 4, 8)
# Lazy rescale: the running max moves only when a tile max exceeds it by more than 2^8 (P stays below 2^8 in bf16).
RESCALE_LOG2 = 8.0
_FIXED_TILES = 6.0  # per-workgroup fixed cost in KV-tile units
_SPLIT_MARGIN = 0.9
_MIN_TILES_PER_SPLIT = 8
_KV_DTYPES = (torch.uint8, torch.float8_e4m3fn)
_INT32_LIMIT = 1 << 31  # the page stride in bytes is an Int32 kernel argument

__all__ = [
    "block_table_min_width",
    "flydsl_fp8kv_prefill",
    "flydsl_fp8kv_prefill_warm_up",
    "fp8kv_prefill_supported",
    "plan_splits",
    "v_image_bytes",
    "workspace_elems",
]


@functools.cache
def _module(splits: int, new_kv: bool, device_index: int, kv_dtype: torch.dtype):
    # The launcher keeps one compiled handle, traced at its first call and then reused with only pointers, scalars and
    # the stream changing. One module per (device, KV dtype) keeps each handle on the device and cache dtype it was
    # traced for; the host checks fix every other tensor's dtype, rank and unit-stride axis.
    from .kernels.fp8kv_prefill_gfx950.kernel import build_fp8kv_prefill_bf16mfma_module

    del device_index, kv_dtype
    return build_fp8kv_prefill_bf16mfma_module(
        num_heads=H,
        head_dim=D,
        num_kv_heads=HKV,
        rescale_threshold=RESCALE_LOG2,
        num_kv_splits=splits,
        block_m=BLOCK_M,
        new_kv=new_kv,
    )


@functools.cache
def _cu_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _on_gfx950(t) -> bool:
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if not t.is_cuda:
        return False
    try:
        return get_gfx_runtime() == "gfx950"
    except (KeyError, RuntimeError):  # an architecture aiter does not know
        return False


def plan_splits(
    num_seqs: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    cus: int = 256,
    total_q: int | None = None,
) -> int:
    """KV splits per (sequence, q-block, head): minimise rounds(s) * (fixed + tiles / s) over ``SPLITS``.

    ``total_q`` (the packed token count, known on the host) bounds the non-empty q-blocks of a ragged batch: the
    grid's q-blocks past a short sequence's end exit at once, so only ceil(total_q / BLOCK_M) + seqs - 1 of them
    occupy CUs."""
    blocks = -(-max_seqlen_q // BLOCK_M) * num_seqs
    if total_q is not None:
        blocks = min(blocks, -(-total_q // BLOCK_M) + num_seqs - 1)
    wgs = H * blocks
    tiles = -(-max_seqlen_kv // BLOCK_N)

    def makespan(s):
        return -(-wgs * s // cus) * (_FIXED_TILES + -(-tiles // s))

    usable = [s for s in SPLITS if s == 1 or tiles // s >= _MIN_TILES_PER_SPLIT]
    best = min(usable, key=makespan)
    return best if best == 1 or makespan(best) <= _SPLIT_MARGIN * makespan(1) else 1


def workspace_elems(num_seqs: int, max_seqlen_q: int, splits: int) -> int:
    """fp32 elements of the split-K workspace (0 without split-K)."""
    return (
        dualwave_splitk_workspace_elems(num_seqs, H, max_seqlen_q, splits, head_dim=D)
        if splits > 1
        else 0
    )


def v_image_bytes(num_tokens: int, num_seqs: int) -> int:
    """Bytes of the new tokens' V-image scratch (one 16 KiB image per 64-token tile of each sequence)."""
    return (num_tokens // BLOCK_N + num_seqs + 1) * BLOCK_N * D * 2


def _q_ok(q) -> bool:
    return (
        q.dtype == torch.bfloat16
        and q.dim() == 3
        and tuple(q.shape[1:]) == (H, D)
        and q.is_contiguous()
    )


def _kv_ok(kv_cache) -> bool:
    return (
        kv_cache.dtype in _KV_DTYPES
        and kv_cache.dim() == 4
        and kv_cache.shape[0] >= 1
        and tuple(kv_cache.shape[1:]) == (HKV, PAGE, 2 * D)
        and kv_cache.stride()[2:] == (2 * D, 1)
        and kv_cache.stride(0) * kv_cache.element_size() < _INT32_LIMIT
    )


def _new_ok(t, num_tokens: int) -> bool:
    return (
        t.dtype == torch.bfloat16
        and tuple(t.shape) == (num_tokens, HKV, D)
        and t.stride(-1) == 1
    )


def _meta_ok(t, n: int) -> bool:
    return (
        t.dtype == torch.int32 and t.dim() == 1 and t.numel() == n and t.is_contiguous()
    )


def _block_table_ok(t) -> bool:
    # page ids are read as aligned 16-byte groups of 4: rows must start on 16 bytes
    return (
        t.dtype == torch.int32
        and t.dim() == 2
        and t.stride(1) == 1
        and t.stride(0) % 4 == 0
        and t.data_ptr() % 16 == 0
    )


def block_table_min_width(max_seqlen_kv: int) -> int:
    """Columns the block table needs for KV lengths up to ``max_seqlen_kv``: the kernel reads page ids in aligned quads
    (four entries per load), so a sequence of ``p`` pages reads entries up to ``round_up(p, 4) - 1``.
    """
    pages = -(-max(max_seqlen_kv, 1) // PAGE)
    return -(-pages // 4) * 4


def _scratch_ok(t, dtype) -> bool:
    return t.dtype == dtype and t.dim() == 1 and t.is_contiguous()


def _check_inputs(
    q,
    kv_cache,
    block_table,
    cu_seqlens_q,
    seq_lens,
    out,
    descales,
    k_new,
    v_new,
    workspace,
    v_image,
):
    """Host-side contract check (no device reads); raises ValueError before launch."""
    dev = q.device
    if not _on_gfx950(q):
        raise ValueError("flydsl_fp8kv_prefill runs on gfx950 only")
    if not _q_ok(q):
        raise ValueError(f"q must be a contiguous bf16 [T, {H}, {D}] tensor")
    if out.dtype != torch.bfloat16 or out.shape != q.shape or not out.is_contiguous():
        raise ValueError("out must be a contiguous bf16 tensor shaped like q")
    if not _kv_ok(kv_cache):
        raise ValueError(
            f"kv_cache must be e4m3 / uint8 [pages, {HKV}, {PAGE}, {2 * D}] with dense token rows and a page stride "
            "below 2 GiB"
        )
    if not _block_table_ok(block_table):
        raise ValueError(
            "block_table must be int32 [seqs, max_pages] with unit column stride, a row stride that is a "
            "multiple of 4 and a 16-byte aligned start"
        )
    num_seqs = block_table.shape[0]
    for name, t, n in (
        ("cu_seqlens_q", cu_seqlens_q, num_seqs + 1),
        ("seq_lens", seq_lens, num_seqs),
    ):
        if not _meta_ok(t, n):
            raise ValueError(
                f"{name} must be a contiguous int32 tensor of {n} elements"
            )
    for name, t in descales:
        if not torch.is_tensor(t) or t.dtype != torch.float32 or t.numel() != 1:
            raise ValueError(f"{name} must be a one-element fp32 tensor")
    if k_new is not None:
        for name, t in (("k_new", k_new), ("v_new", v_new)):
            if not _new_ok(t, q.shape[0]):
                raise ValueError(
                    f"{name} must be bf16 [T, {HKV}, {D}] with unit stride on the head dim"
                )
    for name, t, dtype in (
        ("workspace", workspace, torch.float32),
        ("v_image", v_image, torch.uint8),
    ):
        if t is not None and not _scratch_ok(t, dtype):
            raise ValueError(f"{name} must be a contiguous 1-D {dtype} tensor")
    tensors = [kv_cache, block_table, cu_seqlens_q, seq_lens, out]
    tensors += [t for _, t in descales]
    tensors += [t for t in (k_new, v_new, workspace, v_image) if t is not None]
    if any(t.device != dev for t in tensors):
        raise ValueError("every tensor must be on q's device")


def fp8kv_prefill_supported(
    q,
    kv_cache,
    k_new=None,
    v_new=None,
    block_table=None,
    cu_seqlens_q=None,
    seq_lens=None,
) -> bool:
    """Cheap gate (no device reads), with the predicates ``flydsl_fp8kv_prefill`` checks: contiguous bf16
    ``[T, 8, 128]`` queries on gfx950 over an e4m3 / uint8 ``[pages, 1, 32, 256]`` cache with dense token rows on the
    same device; ``k_new`` and ``v_new`` both or neither; the metadata, when given, int32 as the op takes it. True
    means the op accepts these tensors (descales, ``out`` and scratch are the caller's to supply as documented).
    """
    if not (_on_gfx950(q) and _q_ok(q) and _kv_ok(kv_cache)):
        return False
    if kv_cache.device != q.device or (k_new is None) != (v_new is None):
        return False
    if k_new is not None and not all(
        _new_ok(t, q.shape[0]) and t.device == q.device for t in (k_new, v_new)
    ):
        return False
    if block_table is not None:
        if not _block_table_ok(block_table) or block_table.device != q.device:
            return False
        num_seqs = block_table.shape[0]
        for t, n in ((cu_seqlens_q, num_seqs + 1), (seq_lens, num_seqs)):
            if t is not None and (not _meta_ok(t, n) or t.device != q.device):
                return False
    return True


def flydsl_fp8kv_prefill(
    q,
    kv_cache,
    block_table,
    cu_seqlens_q,
    seq_lens,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    out,
    q_descale,
    k_descale,
    v_descale,
    softmax_scale: float,
    *,
    k_new=None,
    v_new=None,
    splits: int | None = None,
    workspace=None,
    v_image=None,
):
    """Causal prefill attention of new tokens over their sequence's cached prefix and themselves.

    Args:
        q: ``[T, 8, 128]`` bf16 queries of every sequence, packed (``cu_seqlens_q``), contiguous.
        kv_cache: the layer's cache ``[pages, 1, 32, 256]`` (per token K then V, e4m3 or uint8); dense token rows,
            any page stride below 2 GiB.
        block_table: ``[seqs, max_pages]`` int32 with unit column stride. Its row count is the batch size: pass
            exactly one row per sequence (slice a table padded to a graph batch to the live sequences). It needs
            at least ``block_table_min_width(max_seqlen_kv)`` columns (the page count rounded up to 4: page ids are
            read four at a time); entries past a sequence's last page are read but not used. Its row stride must
            be a multiple of 4 and its data 16-byte aligned (each group of 4 ids is one aligned 16-byte load).
        cu_seqlens_q: ``[seqs + 1]`` int32. seq_lens: ``[seqs]`` int32 KV length (prefix + new tokens).
        max_seqlen_q / max_seqlen_kv: host bounds of the batch. They size the grid and pick the split count, and must
            be at least the largest new-token count and KV length: the rows of a sequence longer than
            ``max_seqlen_q`` are not written (nothing checks this on the device).
        out: ``[T, 8, 128]`` bf16, contiguous.
        q_descale: None (the queries are bf16). k_descale / v_descale: one-element fp32 tensors; k_descale scales
            the cached keys' logits, v_descale the cached values (not ``k_new`` / ``v_new``).
        k_new / v_new: the new tokens' bf16 K and V ``[T, 1, 128]`` (any token stride, packed like q): the
            new tokens attend to these, and only the prefix (positions below ``seq_len - new``) comes from the
            cache. None: the new tokens' K/V are read back from the cache (e4m3).
        splits: KV splits (1, 2, 4 or 8); None picks ``plan_splits(..., total_q=T)``.
        workspace / v_image: optional preallocated scratch on q's device: split-K ``workspace`` a contiguous 1-D fp32
            tensor of at least ``workspace_elems`` elements, ``v_image`` a contiguous 1-D uint8 tensor of at least
            ``v_image_bytes`` bytes. A smaller buffer is replaced by a new allocation.

    Every tensor is on q's device. No device-to-host reads: the call can be captured in a CUDA graph (pass
    ``workspace`` / ``v_image`` then). An empty batch (no sequences or no tokens) returns ``out`` without a launch;
    ``max_seqlen_q`` must be at least 1 and at most ``max_seqlen_kv`` otherwise.
    """
    if q_descale is not None:
        raise ValueError("bf16 queries take no q_descale")
    new_kv = k_new is not None
    if new_kv != (v_new is not None):
        raise ValueError("k_new and v_new go together")
    if splits is not None and splits not in SPLITS:
        raise ValueError(f"splits must be one of {SPLITS}")
    _check_inputs(
        q,
        kv_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        out,
        (("k_descale", k_descale), ("v_descale", v_descale)),
        k_new,
        v_new,
        workspace,
        v_image,
    )
    num_seqs = block_table.shape[0]
    if q.shape[0] == 0:
        return out  # nothing to compute: no launch
    if num_seqs == 0:
        raise ValueError("q has tokens but block_table has no rows")
    if max_seqlen_q < 1 or max_seqlen_kv < max_seqlen_q:
        raise ValueError(
            "need 1 <= max_seqlen_q <= max_seqlen_kv (KV lengths include the new tokens)"
        )
    if block_table.shape[1] < block_table_min_width(max_seqlen_kv):
        raise ValueError(
            f"block_table needs at least {block_table_min_width(max_seqlen_kv)} columns for max_seqlen_kv="
            f"{max_seqlen_kv}: the kernel reads page ids in aligned groups of 4"
        )
    index = q.device.index
    if splits is None:
        splits = plan_splits(
            num_seqs, max_seqlen_q, max_seqlen_kv, _cu_count(index), total_q=q.shape[0]
        )
    mod = _module(splits, new_kv, index, kv_cache.dtype)
    if splits > 1:
        n = workspace_elems(num_seqs, max_seqlen_q, splits)
        if workspace is None or workspace.numel() < n:
            workspace = torch.empty(n, dtype=torch.float32, device=q.device)
    extra = {}
    if new_kv:
        n = v_image_bytes(q.shape[0], num_seqs)
        if v_image is None or v_image.numel() < n:
            v_image = torch.empty(n, dtype=torch.uint8, device=q.device)
        extra = {
            "k_new": k_new.select(1, 0),
            "v_new": v_new.select(1, 0),
            "v_img": v_image,
        }
    # the kernel reads the cache base and page stride only: a one-page view keeps the C-ABI shapes small
    base = kv_cache[:1].reshape(-1)
    k_descale, v_descale = k_descale.reshape(1), v_descale.reshape(1)
    mod(
        q.reshape(-1),
        base,
        block_table,
        out.reshape(-1),
        num_seqs,
        max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q,
        seq_lens_kv=seq_lens,
        page_stride=kv_cache.stride(0) * kv_cache.element_size(),
        softmax_scale=softmax_scale,
        # Placeholder: the launcher's ABI has a QDescale pointer, which the bf16-query kernel never reads.
        q_descale=k_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        workspace=workspace,
        stream=torch.cuda.current_stream(q.device),
        **extra,
    )
    return out


def flydsl_fp8kv_prefill_warm_up(device, kv_dtype: torch.dtype = torch.uint8) -> None:
    """Compile every variant (split counts, with and without bf16 new K/V) for caches of ``kv_dtype`` with one call
    each, e.g. before graph capture."""
    dev = torch.device(device)
    lq = 512
    # One block-table entry per page of the whole sequence: the k_new=None calls read all lq tokens from the cache.
    kv = torch.zeros(lq // PAGE, 1, PAGE, 2 * D, dtype=torch.uint8, device=dev)
    kv = kv.view(kv_dtype)
    bt = torch.arange(lq // PAGE, dtype=torch.int32, device=dev).view(1, -1)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    q = torch.zeros(lq, H, D, dtype=torch.bfloat16, device=dev)
    kn = torch.zeros(lq, 1, D, dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, lq], dtype=torch.int32, device=dev)
    sl = torch.tensor([lq], dtype=torch.int32, device=dev)
    out = torch.empty(lq, H, D, dtype=torch.bfloat16, device=dev)
    for s in SPLITS:
        for new in (None, kn):
            flydsl_fp8kv_prefill(
                q,
                kv,
                bt,
                cu,
                sl,
                lq,
                lq,
                out,
                None,
                one,
                one,
                D**-0.5,
                k_new=new,
                v_new=new,
                splits=s,
            )
