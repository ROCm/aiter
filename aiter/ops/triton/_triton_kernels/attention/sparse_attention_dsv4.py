import torch
import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.tuned_config_utils import autotune_configs

# =====================================================================
# Utility
# =====================================================================


def _get_lds_limit():
    """Return the per-CU LDS limit in bytes for the current GPU.

    gfx942 (MI300X): 64 KB = 65536 bytes
    gfx950 (MI355X): 160 KB = 163840 bytes
    """
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        gcn_arch = getattr(prop, "gcnArchName", "")
        if "gfx950" in gcn_arch:
            return 163840
    return 65536


_LDS_LIMIT = _get_lds_limit()


# ---------------------------------------------------------------------------
# Ragged-index preparation kernels
# ---------------------------------------------------------------------------


@triton.jit
def _pack_dense_prefix_to_ragged_kernel(
    indices_ptr,
    lengths_ptr,
    indptr_ptr,
    out_ptr,
    indices_stride0,
    num_rows_limit,
    row_width,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    row_len = tl.load(lengths_ptr + row_idx)
    if block_idx * BLOCK_SIZE >= row_len:
        return

    mask = offsets < row_len
    vals = tl.load(
        indices_ptr + row_idx * indices_stride0 + offsets,
        mask=mask & (offsets < row_width),
        other=-1,
    ).to(tl.int32)
    if num_rows_limit >= 0:
        vals = tl.where((vals >= 0) & (vals < num_rows_limit), vals, -1)

    out_start = tl.load(indptr_ptr + row_idx)
    tl.store(out_ptr + out_start + offsets, vals, mask=mask)


@triton.jit
def _compute_topk_lens_kernel(
    topk_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    topk,
    is_valid_token_ptr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    is_valid_token = tl.load(is_valid_token_ptr + token_idx)

    count = tl.zeros((), dtype=tl.int32)
    for i in range(0, topk, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        mask = offset < topk
        local_idx = tl.load(
            topk_indices_ptr + token_idx * topk_indices_stride + offset,
            mask=mask,
            other=-1,
        )
        count += tl.sum((local_idx >= 0).to(tl.int32), axis=0)

    tl.store(topk_lens_ptr + token_idx, tl.where(is_valid_token, count, 0))


@triton.jit
def _pack_global_topk_ragged_kernel(
    global_topk_ragged_ptr,
    topk_indptr_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    token_to_req_indices_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    topk,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    offset = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    out_start = tl.load(topk_indptr_ptr + token_idx)
    out_end = tl.load(topk_indptr_ptr + token_idx + 1)
    out_len = out_end - out_start
    if block_idx * BLOCK_SIZE >= out_len:
        return

    req_idx = tl.load(token_to_req_indices_ptr + token_idx)
    mask = (offset < out_len) & (offset < topk)
    local_idx = tl.load(
        topk_indices_ptr + token_idx * topk_indices_stride + offset,
        mask=mask,
        other=-1,
    )
    valid = mask & (local_idx >= 0)
    block_indices = local_idx // block_size
    block_numbers = tl.load(
        block_table_ptr + req_idx * block_table_stride + block_indices,
        mask=valid,
        other=0,
    )
    block_offsets = local_idx % block_size
    slot_ids = tl.where(valid, block_numbers * block_size + block_offsets, -1)
    tl.store(global_topk_ragged_ptr + out_start + offset, slot_ids, mask=mask)


@triton.jit
def _compute_combined_lens_kernel(
    combined_lens_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    num_workers = tl.num_programs(1)

    base = tl.load(query_start_loc_ptr)
    query_start = tl.load(query_start_loc_ptr + batch_idx) - base
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1) - base
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    start_pos = seq_len - query_len

    for token_idx in range(query_start + worker_id, query_end, num_workers):
        token_idx_in_query = token_idx - query_start
        pos = start_pos + token_idx_in_query
        topk_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K)
        swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
        tl.store(combined_lens_ptr + token_idx, topk_len + swa_len)


@triton.jit
def _combine_topk_swa_indices_ragged_kernel(
    combined_ragged_ptr,
    combined_indptr_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    M,
    N,
    topk_width,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    block_idx = tl.program_id(2)
    num_workers = tl.num_programs(1)

    base = tl.load(query_start_loc_ptr)
    query_start = tl.load(query_start_loc_ptr + batch_idx) - base
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1) - base
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    gather_len = tl.load(gather_lens_ptr + batch_idx)
    start_pos = seq_len - query_len
    gather_start = seq_len - gather_len

    for token_idx in range(query_start + worker_id, query_end, num_workers):
        token_idx_in_query = token_idx - query_start
        pos = start_pos + token_idx_in_query
        topk_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K)
        swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
        combined_len = topk_len + swa_len

        offset = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        if block_idx * BLOCK_SIZE < combined_len:
            out_start = tl.load(combined_indptr_ptr + token_idx)
            topk_mask = (offset < topk_len) & (offset < topk_width)
            topk_vals = tl.load(
                topk_indices_ptr + token_idx * topk_indices_stride + offset,
                mask=topk_mask,
                other=-1,
            )
            tl.store(
                combined_ragged_ptr + out_start + offset,
                topk_vals + M * batch_idx,
                mask=topk_mask,
            )

            swa_offset = offset - topk_len
            swa_mask = (offset >= topk_len) & (swa_offset < swa_len)
            tl.store(
                combined_ragged_ptr + out_start + offset,
                M * batch_idx + N + swa_offset + pos - swa_len + 1 - gather_start,
                mask=swa_mask,
            )


# ---------------------------------------------------------------------------
# Sparse attention kernels (prefill)
# ---------------------------------------------------------------------------


@triton.jit
def _exp(x, USE_EXP2: tl.constexpr):
    if USE_EXP2:
        return tl.math.exp2(x)
    return tl.exp(x)


def _prefill_prune_configs(configs, named_args, **kwargs):
    BLOCK_D = kwargs.get("BLOCK_D", named_args.get("BLOCK_D"))
    pruned = []
    for cfg in configs:
        bk = cfg.kwargs["BLOCK_K"]
        ns = cfg.num_stages
        kv_lds = BLOCK_D * bk * 2 * ns
        if kv_lds <= _LDS_LIMIT:
            pruned.append(cfg)
    if not pruned:
        pruned.append(configs[0])
    return pruned


def _get_prefill_autotune_configs():
    return [
        triton.Config(
            {
                "BLOCK_H": BLOCK_H,
                "BLOCK_K": BLOCK_K,
                "waves_per_eu": WPE,
                "matrix_instr_nonkdim": NKDIM,
            },
            num_warps=nw,
            num_stages=ns,
        )
        for BLOCK_H in [32, 64]
        for BLOCK_K in [16, 32, 64]
        for WPE in [
            0,
        ]
        for NKDIM in [16, 32]
        for nw in [4, 8]
        for ns in [1, 2]
    ]


_sparse_attn_prefill_kernel_repr = make_kernel_repr(
    "_sparse_attn_prefill_kernel",
    [
        "HAS_ATTN_SINK",
        "BLOCK_H",
        "BLOCK_D",
        "BLOCK_K",
        "USE_EXP2",
        "EVEN_H",
        "EVEN_D",
    ],
)


@triton.autotune(
    configs=autotune_configs("SPARSE_ATTENTION_DSV4", _get_prefill_autotune_configs()),
    key=["num_heads", "head_dim", "HAS_ATTN_SINK"],
    prune_configs_by={"early_config_prune": _prefill_prune_configs},
)
@triton.jit(repr=_sparse_attn_prefill_kernel_repr)
def _sparse_attn_prefill_kernel(
    q_ptr,  # [num_queries, num_heads, head_dim]
    kv_ptr,  # [num_kv, head_dim]
    kv_indices_ptr,  # [nnz]
    kv_indptr_ptr,  # [num_queries + 1]
    attn_sink_ptr,  # [num_heads]
    out_ptr,  # [num_queries, num_heads, head_dim]
    q_stride_t,
    q_stride_h,
    q_stride_d,
    kv_stride_n,
    kv_stride_d,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    num_heads,
    head_dim,
    num_kv,
    scale,
    HAS_ATTN_SINK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_EXP2: tl.constexpr = False,
    # num_heads % BLOCK_H == 0: no head mask.
    EVEN_H: tl.constexpr = False,
    # head_dim == BLOCK_D: no dim mask; the KV gather is masked by row only.
    EVEN_D: tl.constexpr = False,
):
    # 64-bit before the multiply, same reasoning as `slot_off` below: the
    # program id fits 32 bits, but `query_idx * q_stride_t` does not once
    # num_queries passes 32K, because q_stride_t is num_heads * head_dim
    # (128 * 512 = 65536) in the V4 layout. Unlike the pool read, the wrapped
    # offset lands outside the q/out allocations, so it page-faults.
    query_idx = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)

    head_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    dim_offsets = tl.arange(0, BLOCK_D)
    head_mask = head_offsets < num_heads
    dim_mask = dim_offsets < head_dim

    # Constant all-true masks fold away in the loads and the out store.
    if EVEN_H:
        head_mask = tl.full((BLOCK_H,), True, tl.int1)
    if EVEN_D:
        dim_mask = tl.full((BLOCK_D,), True, tl.int1)
    q = tl.load(
        q_ptr
        + query_idx * q_stride_t
        + head_offsets[:, None] * q_stride_h
        + dim_offsets[None, :] * q_stride_d,
        mask=head_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    if USE_EXP2:
        scale = scale * 1.4426950408889634  # log2(e): softmax runs in base 2
    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    kv_start = tl.load(kv_indptr_ptr + query_idx)
    kv_end = tl.load(kv_indptr_ptr + query_idx + 1)
    kv_len = kv_end - kv_start

    k_offsets = tl.arange(0, BLOCK_K)
    # Prefetch first tile's slot indices so the indirect int32 load can overlap
    # the next iteration's QK MFMA latency.
    slot = tl.load(
        kv_indices_ptr + kv_start + k_offsets, mask=k_offsets < kv_len, other=-1
    )
    for k_start in tl.range(0, kv_len, BLOCK_K):
        k_pos = k_start + k_offsets
        in_range = k_pos < kv_len
        valid = in_range & (slot >= 0) & (slot < num_kv)

        # 64-bit before the multiply, same as the decode kernel: an int32
        # slot index fits 32 bits but `slot *
        # kv_stride_n` does not once the unified V4 pool runs to ~150M rows.
        # The wrapped offset still lands inside the same allocation, so the
        # bad read is silent.
        slot_off = slot.to(tl.int64)

        kv_ptrs = (
            kv_ptr
            + slot_off[:, None] * kv_stride_n
            + dim_offsets[None, :] * kv_stride_d
        )
        # Invalid rows are never loaded: a zero softmax weight does not
        # neutralize a non-finite value in the PV dot (0 * NaN = NaN).
        if EVEN_D:
            kv = tl.load(kv_ptrs, mask=valid[:, None], other=0.0)
        else:
            kv = tl.load(kv_ptrs, mask=valid[:, None] & dim_mask[None, :], other=0.0)

        # Prefetch next tile's indices before heavy compute on current tile.
        next_k_pos = k_start + BLOCK_K + k_offsets
        slot = tl.load(
            kv_indices_ptr + kv_start + next_k_pos,
            mask=next_k_pos < kv_len,
            other=-1,
        )

        scores = tl.dot(q, tl.trans(kv)) * scale
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, float("-inf"))

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.where(m_new == float("-inf"), 0.0, _exp(m_i - m_new, USE_EXP2))
        p = tl.where(
            m_new[:, None] == float("-inf"),
            0.0,
            _exp(scores - m_new[:, None], USE_EXP2),
        )
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new
        l_i = l_new

    if HAS_ATTN_SINK:
        sink = tl.load(
            attn_sink_ptr + head_offsets, mask=head_mask, other=float("-inf")
        ).to(tl.float32)
        if USE_EXP2:
            sink = sink * 1.4426950408889634
        m_final = tl.maximum(m_i, sink)
        alpha = tl.where(m_final == float("-inf"), 0.0, _exp(m_i - m_final, USE_EXP2))
        exp_sink = tl.where(sink == float("-inf"), 0.0, _exp(sink - m_final, USE_EXP2))
        l_final = l_i * alpha + exp_sink
        denom = tl.maximum(l_final, 1.0e-30)
        out = tl.where(
            l_final[:, None] > 0.0,
            (acc * alpha[:, None]) / denom[:, None],
            0.0,
        )
    else:
        denom = tl.maximum(l_i, 1.0e-30)
        out = tl.where(l_i[:, None] > 0.0, acc / denom[:, None], 0.0)

    tl.store(
        out_ptr
        + query_idx * out_stride_t
        + head_offsets[:, None] * out_stride_h
        + dim_offsets[None, :] * out_stride_d,
        out,
        mask=head_mask[:, None] & dim_mask[None, :],
    )


# ---------------------------------------------------------------------------
# Two-source sparse prefill kernel (gfx942, 16 heads of 512)
# ---------------------------------------------------------------------------


@triton.jit
def _two_source_prefill_tile(
    q,
    kv_ptr,
    kv_indices_ptr,
    tile_start,
    tile_len,
    num_kv,
    m_i,
    l_i,
    acc,
    KV_STRIDE: tl.constexpr,
    QK_SCALE: tl.constexpr,
    HAS_INVALID: tl.constexpr,
    FULL_TILE: tl.constexpr,
):
    """Online-softmax update over the 16 slots at ``kv_indices[tile_start:]``.

    A full tile without ``HAS_INVALID`` loads its 16 rows unmasked. Otherwise
    lanes at or past ``tile_len`` and, with ``HAS_INVALID``, slots outside
    ``[0, num_kv)`` are never loaded and get zero weight.
    """
    k_offsets = tl.arange(0, 16)
    if FULL_TILE:
        slot = tl.load(kv_indices_ptr + tile_start + k_offsets)
    else:
        slot = tl.load(
            kv_indices_ptr + tile_start + k_offsets, mask=k_offsets < tile_len, other=-1
        )
    # 64-bit before the multiply: slot * KV_STRIDE passes 2^31 in a large pool.
    kv_ptrs = (
        kv_ptr + slot.to(tl.int64)[:, None] * KV_STRIDE + tl.arange(0, 512)[None, :]
    )
    if FULL_TILE and not HAS_INVALID:
        kv = tl.load(kv_ptrs)
        scores = tl.dot(q, tl.trans(kv)) * QK_SCALE
    else:
        valid = k_offsets < tile_len
        if HAS_INVALID:
            valid = valid & (slot >= 0) & (slot < num_kv)
        # Invalid rows are never loaded: 0 * NaN would still be NaN in the PV dot.
        kv = tl.load(kv_ptrs, mask=valid[:, None], other=0.0)
        scores = tl.where(
            valid[None, :],
            tl.dot(q, tl.trans(kv)) * QK_SCALE,
            -3.4028234663852886e38,
        )
    m_new = tl.maximum(m_i, tl.max(scores, axis=1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(scores - m_new[:, None])
    if HAS_INVALID or not FULL_TILE:
        # Before the first valid slot m_new is still the finite floor, where
        # masked lanes would otherwise get exp2(0) = 1.
        p = tl.where(valid[None, :], p, 0.0)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
    return m_new, l_i, acc


@triton.jit
def _two_source_prefill_segment(
    q,
    kv_ptr,
    kv_indices_ptr,
    kv_indptr_ptr,
    query_idx,
    num_kv,
    m_i,
    l_i,
    acc,
    KV_STRIDE: tl.constexpr,
    QK_SCALE: tl.constexpr,
    HAS_INVALID: tl.constexpr,
):
    """Fold one query's slots from one source: full 16-slot tiles, then the
    partial tail."""
    start = tl.load(kv_indptr_ptr + query_idx)
    length = tl.load(kv_indptr_ptr + query_idx + 1) - start
    full_len = (length // 16) * 16
    for offset in tl.range(0, full_len, 16):
        m_i, l_i, acc = _two_source_prefill_tile(
            q,
            kv_ptr,
            kv_indices_ptr,
            start + offset,
            16,
            num_kv,
            m_i,
            l_i,
            acc,
            KV_STRIDE,
            QK_SCALE,
            HAS_INVALID,
            True,
        )
    if length != full_len:
        m_i, l_i, acc = _two_source_prefill_tile(
            q,
            kv_ptr,
            kv_indices_ptr,
            start + full_len,
            length - full_len,
            num_kv,
            m_i,
            l_i,
            acc,
            KV_STRIDE,
            QK_SCALE,
            HAS_INVALID,
            False,
        )
    return m_i, l_i, acc


@triton.jit
def _sparse_attn_prefill_two_source_kernel(
    q_ptr,  # [num_queries, 16, 512], contiguous
    prefix_kv_ptr,  # [num_prefix_kv, 512], unit feature stride
    prefix_indices_ptr,  # [nnz_prefix] int32
    prefix_indptr_ptr,  # [num_queries + 1] int32
    extend_kv_ptr,  # [num_extend_kv, 512], unit feature stride
    extend_indices_ptr,  # [nnz_extend] int32
    extend_indptr_ptr,  # [num_queries + 1] int32
    attn_sink_ptr,  # [16]
    out_ptr,  # [num_queries, 16, 512], contiguous; may alias q_ptr
    num_prefix_kv,
    num_extend_kv,
    PREFIX_STRIDE: tl.constexpr,
    EXTEND_STRIDE: tl.constexpr,
    QK_SCALE: tl.constexpr,  # softmax scale * log2(e)
    HAS_INVALID: tl.constexpr,
):
    """Sparse prefill attention over a prefix and an extend KV source with a
    per-head sink, for 16 heads of 512 (DSv4.1-Flash at TP4).

    One program per query folds both slot lists through one online softmax in
    16-slot tiles. Each program reads its query rows before writing the same
    rows of ``out``, so ``out`` may be ``q``.
    """
    query_idx = tl.program_id(0)
    # 64-bit before the multiply: query_idx * 16 * 512 passes 2^31 at 256K queries.
    row = query_idx.to(tl.int64) * 8192
    tile = tl.arange(0, 16)[:, None] * 512 + tl.arange(0, 512)[None, :]
    q = tl.load(q_ptr + row + tile)
    m_i = tl.full((16,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, 512), tl.float32)
    m_i, l_i, acc = _two_source_prefill_segment(
        q,
        prefix_kv_ptr,
        prefix_indices_ptr,
        prefix_indptr_ptr,
        query_idx,
        num_prefix_kv,
        m_i,
        l_i,
        acc,
        PREFIX_STRIDE,
        QK_SCALE,
        HAS_INVALID,
    )
    m_i, l_i, acc = _two_source_prefill_segment(
        q,
        extend_kv_ptr,
        extend_indices_ptr,
        extend_indptr_ptr,
        query_idx,
        num_extend_kv,
        m_i,
        l_i,
        acc,
        EXTEND_STRIDE,
        QK_SCALE,
        HAS_INVALID,
    )
    sink = tl.load(attn_sink_ptr + tl.arange(0, 16)).to(tl.float32)
    sink = sink * 1.4426950408889634
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - m_final)
    l_final = l_i * alpha + tl.exp2(sink - m_final)
    out = acc * alpha[:, None] / tl.maximum(l_final[:, None], 1.0e-30)
    tl.store(out_ptr + row + tile, out)
