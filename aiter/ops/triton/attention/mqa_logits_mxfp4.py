"""gfx1250 MXFP4 MQA logits for the DSA indexer (32 heads x 128 dims): prefill over
contiguous keys and paged decode over a block-flat cache read at its page stride.

out[r, k] = sum_h relu(q[r, h] . k[k]) * weights[r, h], with q and k MXFP4 (e2m1
values, one e8m0 scale per 32) and the scales applied by the matrix core. The
kernels are the gfx1250 fp8 row-group ones with their MXFP4 K path.
"""

import functools

import torch
import triton

from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)

_ARCHS = ("gfx1250", "gfx1250-strict")
_PREFILL_NAME = "_gluon_mxfp4_mqa_logits_kernel"
# buffer stores re-base per row block: offsets below this stay 32-bit
_INT32_MAX = 2**31 - 1


@functools.cache
def _kernels():
    if arch_info.get_arch() not in _ARCHS:
        raise NotImplementedError("MXFP4 MQA logits: gfx1250 only")
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.fp8_mqa_logits import (
        _gluon_mqa_logits_rowsplit_kernel,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.mxfp4_mqa_logits import (
        _gluon_mxfp4_paged_mqa_logits_kernel,
    )

    return _gluon_mqa_logits_rowsplit_kernel, _gluon_mxfp4_paged_mqa_logits_kernel


@functools.cache
def _launch_table() -> dict:
    cfg_dir = resolve_config_dir("attention", "MXFP4_MQA_LOGITS", backend="gluon")
    return load_config_json(f"{cfg_dir}/DEFAULT.json")


def mxfp4_mqa_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_starts: torch.Tensor,
    cu_ends: torch.Tensor,
    clean_logits: bool = True,
    out: torch.Tensor | None = None,
    max_window: int | None = None,
) -> torch.Tensor:
    """
    Prefill indexer logits over contiguous MXFP4 keys.

    q:           [seq_len, 32, 64] uint8, packed e2m1, unit stride over the last dim
    q_scale:     [seq_len, 32, 4] uint8 e8m0, contiguous
    kv:          [seq_len_kv, 64] uint8, packed e2m1, unit column stride
    kv_scale:    [seq_len_kv, 4] uint8 e8m0, contiguous
    weights:     [seq_len, 32] float32
    cu_starts:   [seq_len] int32, first key of each row
    cu_ends:     [seq_len] int32, end (exclusive) of each row's keys
    clean_logits: if True, entries outside [cu_starts[i], cu_ends[i]) are -inf, else
                  unspecified
    out:         optional [seq_len, seq_len_kv] float32 with a unit column stride
    max_window:  optional host bound on cu_ends - cu_starts; sizes the KV split only

    Returns out, or a new [seq_len, seq_len_kv] float32 tensor (rows padded to 256).
    """
    rowsplit, _ = _kernels()
    seq_len, num_heads, head_bytes = q.shape
    seq_len_kv = kv.shape[0]
    if (
        (num_heads, head_bytes) != (32, 64)
        or q.dtype != torch.uint8
        or q.stride(2) != 1
        or kv.dtype != torch.uint8
        or tuple(kv.shape) != (seq_len_kv, 64)
        or kv.stride(1) != 1
        or q_scale.dtype != torch.uint8
        or tuple(q_scale.shape) != (seq_len, 32, 4)
        or not q_scale.is_contiguous()
        or kv_scale.dtype != torch.uint8
        or tuple(kv_scale.shape) != (seq_len_kv, 4)
        or not kv_scale.is_contiguous()
    ):
        raise ValueError(
            "mxfp4_mqa_logits: q [seq_len, 32, 64] / kv [seq_len_kv, 64] uint8 e2m1, "
            "contiguous q_scale [seq_len, 32, 4] / kv_scale [seq_len_kv, 4] uint8 e8m0"
        )
    if out is None:
        cols = triton.cdiv(seq_len_kv, 256) * 256
        out = torch.empty(seq_len, cols, dtype=torch.float32, device=q.device)
        out = out[:, :seq_len_kv]
    elif (
        out.dtype != torch.float32
        or tuple(out.shape) != (seq_len, seq_len_kv)
        or out.stride(1) != 1
    ):
        raise ValueError(f"out must be [{seq_len}, {seq_len_kv}] float32, unit stride")
    if clean_logits:
        out.fill_(float("-inf"))
    if seq_len == 0:
        return out
    cfg = select_leq_config(_launch_table()["prefill"], seq_len_kv, prefix="KV_LEQ_")
    if seq_len < cfg["SMALL_ROWS"]:
        cfg = {**cfg, **cfg["small"]}
    rows_per_block = cfg["BM"] * cfg["NUM_WARPS"]
    n_blocks = triton.cdiv(seq_len, rows_per_block)
    # a hint well below the KV length: size the splits for one window
    span = seq_len_kv
    if max_window is not None and 2 * (max_window + rows_per_block) <= span:
        span = max(1, max_window + rows_per_block)
    kv_tiles = triton.cdiv(span, cfg["BLOCK_KV"])
    # 4-key stores need 16-byte aligned rows
    key_vec = cfg["KEY_VEC"]
    if out.stride(0) % 16 or out.data_ptr() % 16:
        key_vec = min(key_vec, 2)
    while cfg["BLOCK_KV"] % (cfg["SUB_N"] * key_vec):
        key_vec //= 2
    # wide K tiles read up to key_vec - 1 rows past the last key: only inside kv's storage
    extra = -seq_len_kv % key_vec
    end = kv.storage_offset() + (seq_len_kv + extra) * kv.stride(0)
    k_wide = (
        bool(cfg["K_WIDE"])
        and key_vec > 1
        and kv.stride(0) == 64
        and end <= kv.untyped_storage().nbytes()
    )
    splits = max(
        1,
        min(
            triton.cdiv(cfg["TARGET_PROGRAMS"], n_blocks),
            triton.cdiv(kv_tiles, cfg["MIN_TILES_PER_SPLIT"]),
        ),
    )
    # few row blocks: equal splits down to one tile, up to MIN_PROGRAMS
    boost = min(triton.cdiv(cfg["MIN_PROGRAMS"], n_blocks), kv_tiles)
    if boost > splits:
        splits = triton.cdiv(kv_tiles, triton.cdiv(kv_tiles, boost))
    mma = bool(cfg["HEADSUM_MMA"])
    rowsplit[(n_blocks, splits)](
        q,
        kv,
        kv_scale.view(torch.int32).reshape(-1),
        weights,
        cu_starts,
        cu_ends,
        out,
        None,
        seq_len=seq_len,
        seq_len_kv=seq_len_kv,
        stride_q_s=q.stride(0),
        stride_q_h=q.stride(1),
        stride_kv_s=kv.stride(0),
        stride_w_s=weights.stride(0),
        stride_w_h=weights.stride(1),
        stride_logits_s=out.stride(0),
        num_kv_splits=splits,
        split_num=1,
        split_den=splits,
        BM=cfg["BM"],
        NUM_WARPS=cfg["NUM_WARPS"],
        BLOCK_KV=cfg["BLOCK_KV"],
        SUB_N=cfg["SUB_N"],
        NUM_BUFFERS=cfg["NUM_BUFFERS"],
        HEADSUM_MMA=mma,
        USE_BUFFER_STORE=rows_per_block * out.stride(0) + seq_len_kv <= _INT32_MAX,
        EXACT_ROWS=clean_logits,
        KEY_VEC=key_vec,
        K_EARLY=mma and bool(cfg["K_EARLY"]),
        K_WIDE=k_wide,
        q_scales_ptr=q_scale,
        KV_FP4=True,
        KERNEL_NAME=_PREFILL_NAME,
        num_warps=cfg["NUM_WARPS"],
        waves_per_eu=cfg["waves_per_eu"],
    )
    return out


def mxfp4_paged_mqa_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    out: torch.Tensor | None = None,
    keys: tuple | None = None,
) -> torch.Tensor:
    """
    Decode / MTP-verify indexer logits over a paged MXFP4 cache.

    q:            [B, next_n, 32, 64] uint8 packed e2m1, contiguous per request
    q_scale:      [B, next_n, 32, 4] uint8 e8m0, contiguous
    kv_cache:     [num_blocks, block_size, 1, 68] uint8; per page block_size x 64 e2m1
                  bytes, then block_size x 4 e8m0 bytes. Pages may be any stride apart
                  (a layer's pages inside a larger block-major pool)
    weights:      [B * next_n, 32] float32, contiguous
    context_lens: [B] int32 (row n of request b sees ctx - next_n + n + 1 keys), or
                  [B, next_n] / [B * next_n] int32, the keys each row sees
    block_tables: [B, max_blocks] int32
    out:          optional [B * next_n, >= max_model_len] float32, unit column stride
    keys:         optional (k, norm_weight, norm_bias, eps, slots): also LayerNorm + MXFP4
                  quantize the raw bf16 keys k [B * next_n, >= 128] (unit column stride)
                  into their int64 cache slots [<= B * next_n] (negative: none), as
                  vLLM's indexer prologue does, before scoring: row n of request b's key
                  sits at its last visible position (page size 64, natural layout)

    Returns out (or a new [B * next_n, max_model_len] float32 tensor) holding the
    logits of the keys each row sees; other entries are untouched.
    """
    _, paged = _kernels()
    batch, next_n, num_heads, head_bytes = q.shape
    num_blocks, block_size = kv_cache.shape[:2]
    if (
        (num_heads, head_bytes) != (32, 64)
        or q.dtype != torch.uint8
        or q_scale.dtype != torch.uint8
        or tuple(q_scale.shape) != (batch, next_n, 32, 4)
        or not q_scale.is_contiguous()
        or kv_cache.dtype != torch.uint8
        or kv_cache.shape[-1] != 68
    ):
        raise ValueError(
            "mxfp4_paged_mqa_logits: q [B, next_n, 32, 64] uint8, contiguous q_scale "
            "[B, next_n, 32, 4] uint8, kv_cache [num_blocks, block_size, 1, 68] uint8"
        )
    if next_n > 8 or block_size % 32:
        raise NotImplementedError(
            "mxfp4_paged_mqa_logits: next_n <= 8, block_size % 32"
        )
    if out is None:
        out = torch.empty(
            batch * next_n, max_model_len, dtype=torch.float32, device=q.device
        )
    cache = kv_cache.reshape(num_blocks, -1)
    ctx = context_lens.reshape(-1)
    cfg = select_leq_config(_launch_table()["paged"], next_n, prefix="NEXT_N_LEQ_")
    # a request's rows a program, BM of them a warp
    bm = min(cfg["BM"], next_n)
    nw = max(1, triton.next_power_of_2(next_n) // bm)
    splits = max(
        1,
        min(
            triton.cdiv(cfg["TARGET_PROGRAMS"], batch),
            triton.cdiv(max(1, max_model_len), block_size),
        ),
    )
    key_args = {}
    if keys is not None:
        k, norm_w, norm_b, eps, slots = keys
        if (
            block_size != 64
            or k.dtype != torch.bfloat16
            or k.stride(1) != 1
            or k.shape[0] != batch * next_n
            or k.shape[1] < 128
            or slots.dtype != torch.int64
            or slots.numel() > batch * next_n
            or (slots.numel() and slots.stride(0) != 1)
            or norm_w.dtype != torch.float32
            or norm_b.dtype != torch.float32
        ):
            raise ValueError("mxfp4_paged_mqa_logits: keys (k bf16, fp32 norm, int64 slots)")
        key_args = dict(
            key_ptr=k,
            stride_key=k.stride(0),
            norm_w_ptr=norm_w,
            norm_b_ptr=norm_b,
            eps=eps,
            slot_ptr=slots,
            num_keys=slots.numel(),
            KEYS=True,
        )
    paged[(batch, splits)](
        q,
        cache,
        weights,
        ctx,
        block_tables,
        out,
        q_scale,
        stride_q_b=q.stride(0),
        stride_blk=cache.stride(0),
        stride_bt=block_tables.stride(0),
        stride_logits=out.stride(0),
        max_blocks=block_tables.shape[1],
        num_blocks=num_blocks,
        max_model_len=max_model_len,
        num_kv_splits=splits,
        NEXT_N=next_n,
        CTX_PER_ROW=ctx.numel() == batch * next_n and next_n > 1,
        PAGE=block_size,
        BM=bm,
        NUM_WARPS=nw,
        SUB_N=cfg["SUB_N"],
        NUM_BUFFERS=cfg["NUM_BUFFERS"],
        num_warps=nw,
        **key_args,
    )
    return out
