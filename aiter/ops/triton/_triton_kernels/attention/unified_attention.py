# The kernels in this file are adapted from vLLM:
# https://github.com/vllm-project/vllm/blob/main/vllm/attention/ops/triton_unified_attention.py
import torch
import triton
import triton.language as tl
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.common_utils import strip_annotate
from aiter.ops.triton.utils.types import e4m3_dtype

float8_info = torch.finfo(e4m3_dtype)


@triton.jit
def fast_exp(x):
    RCP_LN2: tl.constexpr = 1.4426950408889634
    return tl.math.exp2(x * RCP_LN2)


@triton.jit
def cdiv_fn(x, y):
    return (x + y - 1) // y


@triton.jit
def apply_softcap(S, x):
    Sdiv = S / x
    p1 = tl.math.exp2(Sdiv)
    p2 = tl.math.exp2(-Sdiv)
    return x * (p1 - p2) / (p1 + p2)


@triton.jit
def find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
    use_q_block_mode: tl.constexpr,
):
    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid).to(tl.int32)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val

        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid

    return left - 1


@triton.jit
def batch_segment_tokens(lens, seq_lens_ptr, num_seqs, split_budget, SEQ_BLOCK):
    """segment_tokens for the batch; lens holds the first SEQ_BLOCK lengths.

    int32 is enough: the launcher keeps num_seqs * max_seqlen_k + split_budget
    below 2**31.
    """
    total = tl.sum(lens)
    for s0 in range(SEQ_BLOCK, num_seqs, SEQ_BLOCK):
        total += tl.sum(load_seq_lens(seq_lens_ptr, num_seqs, s0, SEQ_BLOCK))
    return tl.maximum(cdiv_fn(total, split_budget), 1)


@triton.jit
def seq_num_segments(seq_len, segment_tokens, NUM_SEGMENTS_PER_SEQ):
    return tl.minimum(tl.maximum(seq_len // segment_tokens, 1), NUM_SEGMENTS_PER_SEQ)


@triton.jit
def load_seq_lens(seq_lens_ptr, num_seqs, s0, SEQ_BLOCK: tl.constexpr):
    offs = s0 + tl.arange(0, SEQ_BLOCK)
    # callers pass int32 or int64 lengths; the split math runs in int32
    return tl.load(seq_lens_ptr + offs, mask=offs < num_seqs, other=0).to(tl.int32)


@triton.jit
def decode_recipient(
    seq_lens_ptr,
    num_seqs,
    start,
    GROUP: tl.constexpr,
    THRESHOLD: tl.constexpr,
    TAIL: tl.constexpr,
):
    """Only one row may exceed half the threshold, and it must exceed the full threshold."""
    code = 0
    for lane in tl.static_range(GROUP):
        if TAIL:
            length = tl.load(
                seq_lens_ptr + start + lane, mask=start + lane < num_seqs, other=0
            )
        else:
            length = tl.load(seq_lens_ptr + start + lane)
        code += tl.where(length > THRESHOLD // 2, GROUP + lane, 0)
    if (code >= GROUP) & (code < 2 * GROUP):
        winner = start + code - GROUP
        longest = tl.load(seq_lens_ptr + winner).to(tl.int32)
        return tl.where(longest > THRESHOLD, winner, -1), longest
    return -1, 0


@triton.jit
def find_work_item(
    item,
    seq_lens_ptr,
    num_seqs,
    split_budget,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    SEQ_BLOCK: tl.constexpr,
):
    """Map a flat work item to (sequence, segment, its KV length, segment_tokens).

    The sequence index is num_seqs for an item past the batch's last segment.
    """
    lens = load_seq_lens(seq_lens_ptr, num_seqs, 0, SEQ_BLOCK)
    segment_tokens = batch_segment_tokens(
        lens, seq_lens_ptr, num_seqs, split_budget, SEQ_BLOCK
    )
    # one reduction per chunk: [sequences before | items before] in the high
    # word (both below 2**16 for the batches the launcher admits), the owning
    # sequence's KV length in the low word
    found = tl.zeros([], dtype=tl.int64)
    items = 0
    for s0 in range(0, num_seqs, SEQ_BLOCK):
        if s0 > 0:
            lens = load_seq_lens(seq_lens_ptr, num_seqs, s0, SEQ_BLOCK)
        valid = s0 + tl.arange(0, SEQ_BLOCK) < num_seqs
        segs = seq_num_segments(lens, segment_tokens, NUM_SEGMENTS_PER_SEQ)
        segs = tl.where(valid, segs, 0)
        end = items + tl.cumsum(segs, 0)
        # an empty lane past num_seqs is not a sequence before the item
        before = (end <= item) & valid
        owner = (end > item) & (end - segs <= item) & valid
        word = tl.where(before, (segs + 65536).to(tl.int64) << 32, 0)
        found += tl.sum(word + tl.where(owner, lens, 0).to(tl.int64))
        if s0 + SEQ_BLOCK < num_seqs:
            items += tl.sum(segs)
    high = (found >> 32).to(tl.int32)
    return high >> 16, item - (high & 65535), found.to(tl.int32), segment_tokens


@triton.jit
def split_window_tiles(seq_len, query_len, TILE_SIZE, SLIDING_WINDOW: tl.constexpr):
    """First tile and tile count a sliding-window split carves for one sequence.

    No row sees a key before row 0's first, seq_len - query_len - SLIDING_WINDOW
    + 1, so the split covers only [tile_lo, cdiv(seq_len, TILE_SIZE)). The 3d
    kernels and reduce_segments must carve alike.
    """
    tile_lo = tl.maximum(seq_len - query_len - SLIDING_WINDOW + 1, 0) // TILE_SIZE
    return tile_lo, cdiv_fn(seq_len, TILE_SIZE) - tile_lo


_kernel_unified_attention_2d_repr = make_kernel_repr(
    "kernel_unified_attention_2d",
    [
        "num_query_heads",
        "num_queries_per_kv",
        "BLOCK_SIZE",
        "TILE_SIZE",
        "HEAD_SIZE",
        "HEAD_SIZE_PADDED",
        "V_HEAD_SIZE",
        "V_HEAD_SIZE_PADDED",
        "USE_ALIBI_SLOPES",
        "USE_QQ_BIAS",
        "USE_SOFTCAP",
        "USE_SINKS",
        "SLIDING_WINDOW",
        "BIDIRECTIONAL_QUERY_BLOCK",
        "BLOCK_Q",
        "BLOCK_M",
        "ALL_DECODE",
        "SHUFFLED_KV_CACHE",
        "SPLIT_UNMASKED_LOOP",
        "K_WIDTH",
        "HEAD_SIZE_LO",
        "HEAD_SIZE_HI",
    ],
)


kernel_unified_attention_3d_repr = make_kernel_repr(
    "kernel_unified_attention_3d",
    [
        "num_query_heads",
        "num_queries_per_kv",
        "BLOCK_SIZE",
        "TILE_SIZE",
        "HEAD_SIZE",
        "V_HEAD_SIZE",
        "NUM_SEGMENTS_PER_SEQ",
        "num_warps",
        "waves_per_eu",
        "num_stages",
        "ALL_DECODE",
        "SHUFFLED_KV_CACHE",
        "IS_Q_FP8",
        "IS_KV_FP8",
        "PACK_TWO_KV_HEADS",
        "LENGTH_AWARE_SPLIT",
        "DECODE_SEGMENTS",
        "DECODE_THRESHOLD",
        "DECODE_TAIL",
        "SEQ_BLOCK",
        "ITEM_RUN",
        "HEAD_SIZE_LO",
        "HEAD_SIZE_HI",
    ],
)


def _kernel_unified_attention_repr(specialization):
    # keep the 2d / 3d kernel names
    if specialization.constants.get("GRID_3D", False):
        return kernel_unified_attention_3d_repr(specialization)
    return _kernel_unified_attention_2d_repr(specialization)


@aggregate
@strip_annotate
class AttentionConfig:
    """Compile-time sizes and feature flags of the unified attention kernel."""

    NUM_QUERY_HEADS: tl.constexpr
    NUM_QUERIES_PER_KV: tl.constexpr
    BLOCK_SIZE: tl.constexpr
    TILE_SIZE: tl.constexpr
    HEAD_SIZE_PADDED: tl.constexpr
    V_HEAD_SIZE_PADDED: tl.constexpr
    BLOCK_Q: tl.constexpr
    BLOCK_M: tl.constexpr
    USE_ALIBI_SLOPES: tl.constexpr
    USE_QQ_BIAS: tl.constexpr
    USE_SOFTCAP: tl.constexpr
    USE_SINKS: tl.constexpr
    SLIDING_WINDOW: tl.constexpr
    BIDIRECTIONAL_QUERY_BLOCK: tl.constexpr
    ALL_DECODE: tl.constexpr
    SHUFFLED_KV_CACHE: tl.constexpr
    SPLIT_UNMASKED_LOOP: tl.constexpr
    K_WIDTH: tl.constexpr
    SLOT_SIZE: tl.constexpr
    NUM_SLOTS: tl.constexpr
    NUM_SEGMENTS_PER_SEQ: tl.constexpr
    GRID_3D: tl.constexpr
    RCP_LN2: tl.constexpr
    KV_CACHE_MODIFIER: tl.constexpr
    stride_k_cache_3: tl.constexpr
    stride_v_cache_3: tl.constexpr
    HEAD_SIZE_LO: tl.constexpr
    HEAD_SIZE_HI: tl.constexpr

    @triton.constexpr_function
    def __init__(
        self,
        NUM_QUERY_HEADS,
        NUM_QUERIES_PER_KV,
        BLOCK_SIZE,
        TILE_SIZE,
        HEAD_SIZE_PADDED,
        V_HEAD_SIZE_PADDED,
        BLOCK_Q,
        BLOCK_M,
        USE_ALIBI_SLOPES,
        USE_QQ_BIAS,
        USE_SOFTCAP,
        USE_SINKS,
        SLIDING_WINDOW,
        BIDIRECTIONAL_QUERY_BLOCK,
        ALL_DECODE,
        SHUFFLED_KV_CACHE,
        SPLIT_UNMASKED_LOOP,
        K_WIDTH,
        NUM_SEGMENTS_PER_SEQ,
        GRID_3D,
        stride_k_cache_3,
        stride_v_cache_3,
        HEAD_SIZE_LO,
        HEAD_SIZE_HI,
    ):
        self.NUM_QUERY_HEADS = tl.constexpr(NUM_QUERY_HEADS)
        self.NUM_QUERIES_PER_KV = tl.constexpr(NUM_QUERIES_PER_KV)
        self.BLOCK_SIZE = tl.constexpr(BLOCK_SIZE)
        self.TILE_SIZE = tl.constexpr(TILE_SIZE)
        self.HEAD_SIZE_PADDED = tl.constexpr(HEAD_SIZE_PADDED)
        self.V_HEAD_SIZE_PADDED = tl.constexpr(V_HEAD_SIZE_PADDED)
        self.BLOCK_Q = tl.constexpr(BLOCK_Q)
        self.BLOCK_M = tl.constexpr(BLOCK_M)
        self.USE_ALIBI_SLOPES = tl.constexpr(USE_ALIBI_SLOPES)
        self.USE_QQ_BIAS = tl.constexpr(USE_QQ_BIAS)
        self.USE_SOFTCAP = tl.constexpr(USE_SOFTCAP)
        self.USE_SINKS = tl.constexpr(USE_SINKS)
        self.SLIDING_WINDOW = tl.constexpr(SLIDING_WINDOW)
        self.BIDIRECTIONAL_QUERY_BLOCK = tl.constexpr(BIDIRECTIONAL_QUERY_BLOCK)
        self.ALL_DECODE = tl.constexpr(ALL_DECODE)
        self.SHUFFLED_KV_CACHE = tl.constexpr(SHUFFLED_KV_CACHE)
        self.SPLIT_UNMASKED_LOOP = tl.constexpr(SPLIT_UNMASKED_LOOP)
        self.K_WIDTH = tl.constexpr(K_WIDTH)
        # a shuffled tile is NUM_SLOTS slots of SLOT_SIZE keys, each within one page
        self.SLOT_SIZE = tl.constexpr(min(TILE_SIZE, BLOCK_SIZE))
        self.NUM_SLOTS = tl.constexpr(TILE_SIZE // min(TILE_SIZE, BLOCK_SIZE))
        self.NUM_SEGMENTS_PER_SEQ = tl.constexpr(NUM_SEGMENTS_PER_SEQ)
        self.GRID_3D = tl.constexpr(GRID_3D)
        # needed to use exp2 (exp2 -> exp conversion)
        self.RCP_LN2 = tl.constexpr(1.4426950408889634)
        self.KV_CACHE_MODIFIER = tl.constexpr(".cg" if ALL_DECODE else "")
        self.stride_k_cache_3 = tl.constexpr(stride_k_cache_3)
        self.stride_v_cache_3 = tl.constexpr(stride_v_cache_3)
        # Q.K as two dots, over HEAD_SIZE_LO and HEAD_SIZE_HI columns, instead of
        # one over HEAD_SIZE_PADDED; 0 = one dot (plain KV cache only)
        self.HEAD_SIZE_LO = tl.constexpr(HEAD_SIZE_LO)
        self.HEAD_SIZE_HI = tl.constexpr(HEAD_SIZE_HI)


@triton.constexpr_function
def _as_field(x):
    # __init__ gets compile-time values (int args of 1, None, folded scales) unwrapped
    return x if isinstance(x, tl.tensor) else tl.constexpr(x)


@aggregate
@strip_annotate
class TileLoad:
    """Offsets of one K or V tile; mask is None when nothing is masked."""

    offset: tl.tensor
    mask: tl.tensor | tl.constexpr

    @triton.constexpr_function
    def __init__(self, offset, mask):
        self.offset = offset
        self.mask = _as_field(mask)


@aggregate
@strip_annotate
class KVLoader:
    """Loads K/V tiles of one sequence from the paged cache.

    Plain: K/V = [num_blks, blk_size, num_kv_heads, head_size].
    Shuffled: K = [num_blks, num_kv_heads, head_size // W, blk_size, W],
    V = [num_blks, num_kv_heads, blk_size // W, head_size, W], read a page at a
    time and un-shuffled in registers.

    prepare_k_load / prepare_v_load build the offsets and masks; load_k / load_v
    only read them, so the loop can order the four steps as it likes.
    """

    cfg: AttentionConfig

    key_cache_ptr: tl.tensor
    value_cache_ptr: tl.tensor
    block_tables_ptr: tl.tensor
    block_table_offset: tl.tensor  # this sequence's row
    kv_head_idx: tl.tensor
    stride_k_cache_0: tl.tensor | tl.constexpr
    stride_k_cache_1: tl.tensor | tl.constexpr
    stride_k_cache_2: tl.tensor | tl.constexpr
    stride_v_cache_0: tl.tensor | tl.constexpr
    stride_v_cache_1: tl.tensor | tl.constexpr
    stride_v_cache_2: tl.tensor | tl.constexpr
    offs_t: tl.tensor
    offs_d: tl.tensor
    offs_vd: tl.tensor
    offs_shfl: tl.tensor | tl.constexpr
    dim_mask: tl.tensor
    v_dim_mask: tl.tensor
    max_seq_prefix_len: tl.tensor
    last_block_idx: tl.tensor

    @triton.constexpr_function
    def __init__(
        self,
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr,
        block_table_offset,
        kv_head_idx,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        offs_t,
        offs_d,
        offs_vd,
        offs_shfl,
        dim_mask,
        v_dim_mask,
        max_seq_prefix_len,
        last_block_idx,
    ):
        self.cfg = cfg
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.block_tables_ptr = block_tables_ptr
        self.block_table_offset = block_table_offset
        self.kv_head_idx = kv_head_idx
        self.stride_k_cache_0 = _as_field(stride_k_cache_0)
        self.stride_k_cache_1 = _as_field(stride_k_cache_1)
        self.stride_k_cache_2 = _as_field(stride_k_cache_2)
        self.stride_v_cache_0 = _as_field(stride_v_cache_0)
        self.stride_v_cache_1 = _as_field(stride_v_cache_1)
        self.stride_v_cache_2 = _as_field(stride_v_cache_2)
        self.offs_t = offs_t
        self.offs_d = offs_d
        self.offs_vd = offs_vd
        self.offs_shfl = _as_field(offs_shfl)
        self.dim_mask = dim_mask
        self.v_dim_mask = v_dim_mask
        self.max_seq_prefix_len = max_seq_prefix_len
        self.last_block_idx = last_block_idx

    @triton.jit
    def tile_mask(self, seq_offset, MASKED: tl.constexpr):
        # None when every key is in range
        mask = None
        if MASKED and not self.cfg.SHUFFLED_KV_CACHE:
            # to reduce the masking effect when not needed
            if self.cfg.TILE_SIZE == self.cfg.BLOCK_SIZE:
                mask = tl.full((1,), 1, dtype=tl.int1)
            else:
                mask = seq_offset < self.max_seq_prefix_len
        return mask

    @triton.jit
    def value_mask(self, seq_offset, tile_mask, MASKED: tl.constexpr):
        # In the 2d kernel, V past the sequence end loads as 0: its weight is 0,
        # but 0 * NaN from an unused page slot would still reach the output. The
        # 3d kernel keeps the key mask: with this one, Triton hits an LLVM
        # assertion when it compiles some of its variants.
        mask = tile_mask
        if MASKED and not self.cfg.SHUFFLED_KV_CACHE and not self.cfg.GRID_3D:
            mask = seq_offset < self.max_seq_prefix_len
        return mask

    @triton.jit
    def slot_start(self, j):
        cfg = self.cfg
        return j * cfg.TILE_SIZE + tl.arange(0, cfg.NUM_SLOTS) * cfg.SLOT_SIZE

    @triton.jit
    def slot_mask(self, j):
        # also keeps the block table read inside this sequence
        return self.slot_start(j) < self.max_seq_prefix_len

    @triton.jit
    def block_ids(self, j, seq_offset):
        """Physical page of every key (plain), of the tile (one-page shuffled) or
        of every slot (other shuffled tiles)."""
        cfg = self.cfg
        row_ptr = self.block_tables_ptr + self.block_table_offset
        if not cfg.SHUFFLED_KV_CACHE:
            # The last tile can run past the sequence; keep its block-table reads inside the table.
            block_idx = tl.load(
                row_ptr + tl.minimum(seq_offset // cfg.BLOCK_SIZE, self.last_block_idx)
            )
        elif cfg.TILE_SIZE == cfg.BLOCK_SIZE:
            block_idx = tl.load(row_ptr + j)
        elif cfg.NUM_SLOTS > 1:
            block_idx = tl.load(
                row_ptr + self.slot_start(j) // cfg.BLOCK_SIZE,
                mask=self.slot_mask(j),
                other=0,
            )
        else:
            block_idx = tl.load(row_ptr + self.slot_start(j) // cfg.BLOCK_SIZE)
        return block_idx.to(tl.int64)

    @triton.jit
    def prepare_k_load(self, j, seq_offset, block_idx, tile_mask):
        cfg = self.cfg
        if not cfg.SHUFFLED_KV_CACHE:
            offset = (
                block_idx[None, :] * self.stride_k_cache_0
                + self.kv_head_idx * self.stride_k_cache_2
                + self.offs_d[:, None] * cfg.stride_k_cache_3
                + (seq_offset % cfg.BLOCK_SIZE)[None, :] * self.stride_k_cache_1
            )
        elif cfg.TILE_SIZE == cfg.BLOCK_SIZE:
            offset = (
                block_idx * self.stride_k_cache_0
                + self.kv_head_idx * self.stride_k_cache_1
                + self.offs_shfl
            )
        elif cfg.NUM_SLOTS > 1:
            # whole pages, flattened in the one-page [HEAD_SIZE // W, TILE, W] order
            W: tl.constexpr = cfg.K_WIDTH
            offset = (
                (
                    block_idx * self.stride_k_cache_0
                    + self.kv_head_idx * self.stride_k_cache_1
                )[None, :, None]
                + tl.arange(0, cfg.HEAD_SIZE_PADDED // W)[:, None, None]
                * (cfg.BLOCK_SIZE * W)
                + tl.arange(0, cfg.BLOCK_SIZE * W)[None, None, :]
            ).reshape(cfg.TILE_SIZE * cfg.HEAD_SIZE_PADDED)
        else:
            # part of one page
            W: tl.constexpr = cfg.K_WIDTH
            in_page = self.slot_start(j) % cfg.BLOCK_SIZE
            offset = (
                block_idx * self.stride_k_cache_0
                + self.kv_head_idx * self.stride_k_cache_1
                + in_page * W
            )[:, None, None] + (
                tl.arange(0, cfg.HEAD_SIZE_PADDED // W)[None, :, None]
                * (cfg.BLOCK_SIZE * W)
                + tl.arange(0, cfg.SLOT_SIZE * W)[None, None, :]
            )

        # None when nothing needs masking
        mask = None
        if not cfg.SHUFFLED_KV_CACHE:
            if tile_mask is None:
                mask = self.dim_mask[:, None]
            else:
                mask = self.dim_mask[:, None] & tile_mask[None, :]
        elif cfg.NUM_SLOTS > 1:
            mask = tl.broadcast_to(
                self.slot_mask(j)[None, :, None],
                (
                    cfg.HEAD_SIZE_PADDED // cfg.K_WIDTH,
                    cfg.NUM_SLOTS,
                    cfg.BLOCK_SIZE * cfg.K_WIDTH,
                ),
            ).reshape(cfg.TILE_SIZE * cfg.HEAD_SIZE_PADDED)
        return TileLoad(offset, mask)

    @triton.jit
    def prepare_k_hi_load(self, seq_offset, block_idx, tile_mask):
        """Columns [HEAD_SIZE_LO, HEAD_SIZE) of a K tile; prepare_k_load covers
        the first HEAD_SIZE_LO (offs_d). Plain cache only."""
        cfg = self.cfg
        offs_d_hi = cfg.HEAD_SIZE_LO + tl.arange(0, cfg.HEAD_SIZE_HI)
        offset = (
            block_idx[None, :] * self.stride_k_cache_0
            + self.kv_head_idx * self.stride_k_cache_2
            + offs_d_hi[:, None] * cfg.stride_k_cache_3
            + (seq_offset % cfg.BLOCK_SIZE)[None, :] * self.stride_k_cache_1
        )
        mask = None
        if tile_mask is not None:
            mask = tile_mask[None, :]
        return TileLoad(offset, mask)

    @triton.jit
    def prepare_v_load(self, j, seq_offset, block_idx, tile_mask):
        cfg = self.cfg
        if not cfg.SHUFFLED_KV_CACHE:
            offset = (
                block_idx[:, None] * self.stride_v_cache_0
                + self.kv_head_idx * self.stride_v_cache_2
                + self.offs_vd[None, :] * cfg.stride_v_cache_3
                + (seq_offset % cfg.BLOCK_SIZE)[:, None] * self.stride_v_cache_1
            )
        elif cfg.TILE_SIZE == cfg.BLOCK_SIZE:
            offset = (
                block_idx * self.stride_v_cache_0
                + self.kv_head_idx * self.stride_v_cache_1
                + self.offs_shfl
            )
        elif cfg.NUM_SLOTS > 1:
            # whole pages; concatenated they are already the one-page order
            offset = (
                (
                    block_idx * self.stride_v_cache_0
                    + self.kv_head_idx * self.stride_v_cache_1
                )[:, None]
                + tl.arange(0, cfg.BLOCK_SIZE * cfg.HEAD_SIZE_PADDED)[None, :]
            ).reshape(cfg.TILE_SIZE * cfg.HEAD_SIZE_PADDED)
        else:
            # part of one page: one contiguous run
            in_page = self.slot_start(j) % cfg.BLOCK_SIZE
            offset = (
                block_idx * self.stride_v_cache_0
                + self.kv_head_idx * self.stride_v_cache_1
                + (in_page // cfg.K_WIDTH) * self.stride_v_cache_2
            )[:, None] + tl.arange(0, cfg.SLOT_SIZE * cfg.HEAD_SIZE_PADDED)[None, :]

        # None when nothing needs masking
        mask = None
        if not cfg.SHUFFLED_KV_CACHE:
            if tile_mask is None:
                mask = self.v_dim_mask[None, :]
            else:
                mask = self.v_dim_mask[None, :] & tile_mask[:, None]
        elif cfg.NUM_SLOTS > 1:
            mask = tl.broadcast_to(
                self.slot_mask(j)[:, None],
                (cfg.NUM_SLOTS, cfg.BLOCK_SIZE * cfg.HEAD_SIZE_PADDED),
            ).reshape(cfg.TILE_SIZE * cfg.HEAD_SIZE_PADDED)
        return TileLoad(offset, mask)

    @triton.jit
    def load_k(self, k_load, target_dtype: tl.constexpr):
        """K : (HEAD_SIZE_PADDED, TILE_SIZE)"""
        cfg = self.cfg
        ptrs = self.key_cache_ptr + k_load.offset
        if k_load.mask is None:
            K = tl.load(ptrs, cache_modifier=cfg.KV_CACHE_MODIFIER)
        else:
            K = tl.load(
                ptrs, mask=k_load.mask, other=0.0, cache_modifier=cfg.KV_CACHE_MODIFIER
            )
        K = K.to(target_dtype)

        if cfg.SHUFFLED_KV_CACHE:
            K = (
                K.reshape(
                    cfg.HEAD_SIZE_PADDED // cfg.K_WIDTH,
                    cfg.TILE_SIZE,
                    cfg.K_WIDTH,
                )
                .permute(1, 0, 2)
                .reshape(cfg.TILE_SIZE, cfg.HEAD_SIZE_PADDED)
                .trans(1, 0)
            )
        return K

    @triton.jit
    def load_v(self, v_load, target_dtype: tl.constexpr):
        """V : (TILE_SIZE, V_HEAD_SIZE_PADDED)"""
        cfg = self.cfg
        ptrs = self.value_cache_ptr + v_load.offset
        if v_load.mask is None:
            V = tl.load(ptrs, cache_modifier=cfg.KV_CACHE_MODIFIER)
        else:
            V = tl.load(
                ptrs, mask=v_load.mask, other=0.0, cache_modifier=cfg.KV_CACHE_MODIFIER
            )
        V = V.to(target_dtype)

        if cfg.SHUFFLED_KV_CACHE:
            V = (
                V.reshape(
                    cfg.TILE_SIZE // cfg.K_WIDTH,
                    cfg.HEAD_SIZE_PADDED,
                    cfg.K_WIDTH,
                )
                .permute(0, 2, 1)
                .reshape(cfg.TILE_SIZE, cfg.HEAD_SIZE_PADDED)
            )
        return V


@aggregate
@strip_annotate
class AttentionProgram:
    """Per-program state: query block, masks, scales and the KV tile range
    [tile_start, tile_end); unmasked_tile_end is only set with SPLIT_UNMASKED_LOOP."""

    cfg: AttentionConfig

    q: tl.tensor
    q_hi: tl.tensor | tl.constexpr  # Q[:, HEAD_SIZE_LO:], None without the split
    query_pos: tl.tensor
    query_offset_0: tl.tensor
    query_offset_1: tl.tensor
    query_mask_0: tl.tensor
    query_mask_1: tl.tensor
    offs_vd: tl.tensor
    v_dim_mask: tl.tensor
    context_len: tl.tensor
    max_seq_prefix_len: tl.tensor
    tile_start: tl.tensor | tl.constexpr
    tile_end: tl.tensor
    unmasked_tile_end: tl.tensor | tl.constexpr
    qk_scale: tl.tensor | tl.constexpr
    softcap: tl.tensor | tl.constexpr
    v_descale: tl.tensor | tl.constexpr
    alibi_slope: tl.tensor | tl.constexpr
    qq_bias_row_ptrs: tl.tensor | tl.constexpr
    qq_bias_stride_0: tl.tensor | tl.constexpr

    @triton.constexpr_function
    def __init__(
        self,
        cfg,
        q,
        q_hi,
        query_pos,
        query_offset_0,
        query_offset_1,
        query_mask_0,
        query_mask_1,
        offs_vd,
        v_dim_mask,
        context_len,
        max_seq_prefix_len,
        tile_start,
        tile_end,
        unmasked_tile_end,
        qk_scale,
        softcap,
        v_descale,
        alibi_slope,
        qq_bias_row_ptrs,
        qq_bias_stride_0,
    ):
        self.cfg = cfg
        self.q = q
        self.q_hi = _as_field(q_hi)
        self.query_pos = query_pos
        self.query_offset_0 = query_offset_0
        self.query_offset_1 = query_offset_1
        self.query_mask_0 = query_mask_0
        self.query_mask_1 = query_mask_1
        self.offs_vd = offs_vd
        self.v_dim_mask = v_dim_mask
        self.context_len = context_len
        self.max_seq_prefix_len = max_seq_prefix_len
        self.tile_start = _as_field(tile_start)
        self.tile_end = tile_end
        self.unmasked_tile_end = _as_field(unmasked_tile_end)
        self.qk_scale = _as_field(qk_scale)
        self.softcap = _as_field(softcap)
        self.v_descale = _as_field(v_descale)
        self.alibi_slope = _as_field(alibi_slope)
        self.qq_bias_row_ptrs = _as_field(qq_bias_row_ptrs)
        self.qq_bias_stride_0 = _as_field(qq_bias_stride_0)

    @triton.jit
    def initialize(
        cfg,
        q,
        q_hi,
        query_pos,
        query_offset_0,
        query_offset_1,
        query_mask_0,
        query_mask_1,
        offs_vd,
        v_dim_mask,
        seq_len,
        q_block_local_idx,
        cur_batch_query_len,
        segm_tile_start,
        tiles_per_segment,
        scale: tl.constexpr,
        softcap,
        q_descale_ptr,
        k_descale_ptr,
        v_descale_ptr,
        alibi_slopes_ptr,
        qq_bias_ptr,
        qq_bias_stride_0,
    ):
        # context length for this particular sequences
        context_len = seq_len - cur_batch_query_len

        # alibi slope for this head
        alibi_slope = None
        if cfg.USE_ALIBI_SLOPES:
            alibi_slope = tl.load(
                alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0
            )

        # query-query attention bias
        qq_bias_row_ptrs = None
        if cfg.USE_QQ_BIAS:
            qq_bias_row_ptrs = (
                qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0
            )  # shape: [BLOCK_M]

        # compute the length of the longest sequence prefix spanned by any
        # query token in the current q_block (q_block_local_idx)
        max_seq_prefix_len = (
            context_len
            + q_block_local_idx * cfg.BLOCK_Q
            + (cfg.BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV
            + 1
        )

        # adjust for potential padding in the last q_block by considering the
        # actual sequence length
        max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)
        if cfg.BIDIRECTIONAL_QUERY_BLOCK:
            max_seq_prefix_len = seq_len

        # calculate the number of tiles that need to be processed to
        # cover the longest sequence prefix (due to causal masking, tiles beyond
        # this prefix can be skipped)
        num_tiles = cdiv_fn(max_seq_prefix_len, cfg.TILE_SIZE)

        # sliding window: skip the tiles outside the window
        tile_start = 0
        tile_end = num_tiles
        if cfg.SLIDING_WINDOW > 0:
            # Query rows covered by this Q-block
            qpos_lo = q_block_local_idx * cfg.BLOCK_Q
            qpos_hi = tl.minimum(
                qpos_lo + (cfg.BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV,
                cur_batch_query_len - 1,
            )
            # For sliding window, each query position q can only attend to
            # keys in the range [q_abs - SLIDING_WINDOW + 1, q_abs]
            # where q_abs = context_len + q
            # The union of allowed key positions for this Q-block is:
            # [context_len + qpos_lo - SLIDING_WINDOW + 1, context_len + qpos_hi]
            first_allowed_key = context_len + qpos_lo - cfg.SLIDING_WINDOW + 1
            if cfg.BIDIRECTIONAL_QUERY_BLOCK:
                first_allowed_key = tl.minimum(first_allowed_key, context_len)
            last_allowed_key = (
                seq_len - 1 if cfg.BIDIRECTIONAL_QUERY_BLOCK else context_len + qpos_hi
            )
            # Convert to tile indices and clamp
            tile_start = tl.maximum(0, first_allowed_key // cfg.TILE_SIZE)
            tile_end = tl.minimum((last_allowed_key // cfg.TILE_SIZE) + 1, num_tiles)

        # split-KV: reduce_segments rebuilds the same partition (with a sliding
        # window, of the window's tiles only; see split_window_tiles)
        if cfg.NUM_SEGMENTS_PER_SEQ > 1:
            if cfg.SLIDING_WINDOW > 0:
                tile_start = tl.maximum(tile_start, segm_tile_start)
            else:
                tile_start = segm_tile_start
            tile_end = tl.minimum(segm_tile_start + tiles_per_segment, tile_end)

        # qk_scale = scale * RCP_LN2 (log_2 e) so that we can use exp2 later;
        # a local float keeps the product in fp32
        RCP_LN2 = 1.4426950408889634
        qk_scale = scale * RCP_LN2
        if q_descale_ptr is not None:
            qk_scale = qk_scale * tl.load(q_descale_ptr)
        k_descale = None
        v_descale = None
        if k_descale_ptr is not None:
            k_descale = tl.load(k_descale_ptr)
        if v_descale_ptr is not None:
            v_descale = tl.load(v_descale_ptr)
        if k_descale is not None:
            qk_scale = qk_scale * k_descale

        unmasked_tile_end = tile_start
        if cfg.SPLIT_UNMASKED_LOOP:
            # every query of the block sees the whole tile below this key
            min_query_key_limit = context_len + q_block_local_idx * cfg.BLOCK_Q + 1
            unmasked_tile_end = tl.minimum(
                min_query_key_limit // cfg.TILE_SIZE, tile_end
            )
            unmasked_tile_end = tl.maximum(unmasked_tile_end, tile_start)

        return AttentionProgram(
            cfg,
            q,
            q_hi,
            query_pos,
            query_offset_0,
            query_offset_1,
            query_mask_0,
            query_mask_1,
            offs_vd,
            v_dim_mask,
            context_len,
            max_seq_prefix_len,
            tile_start,
            tile_end,
            unmasked_tile_end,
            qk_scale,
            softcap,
            v_descale,
            alibi_slope,
            qq_bias_row_ptrs,
            qq_bias_stride_0,
        )

    @triton.jit
    def compute_qk(self, K, K_hi):
        # S : (BLOCK_M, TILE_SIZE)
        S = tl.dot(self.q, K)
        if self.cfg.HEAD_SIZE_LO > 0:
            S = tl.dot(self.q_hi, K_hi, acc=S)
        S = self.qk_scale * S

        if self.cfg.USE_SOFTCAP:
            # softcap here uses exp2 and consumes RCP_LN2 conversion.
            # multiply by RCP_LN2 again to be used in later exp2
            S = apply_softcap(S, self.softcap) * self.cfg.RCP_LN2
        return S

    @triton.jit
    def causal_mask(self, seq_offset):
        # distance of each key behind its query; negative keys are in the future
        key_dist = self.context_len + self.query_pos[:, None] - seq_offset[None, :]
        if self.cfg.SLIDING_WINDOW > 0:
            # one unsigned compare covers both 0 <= key_dist and key_dist < window
            seq_mask = key_dist.to(tl.uint32, bitcast=True) < self.cfg.SLIDING_WINDOW
        else:
            seq_mask = key_dist >= 0
        if self.cfg.BIDIRECTIONAL_QUERY_BLOCK:
            seq_mask |= (seq_offset[None, :] >= self.context_len) & (
                seq_offset[None, :] < self.max_seq_prefix_len
            )
        return seq_mask

    @triton.jit
    def apply_mask_qk(self, S, seq_offset, seq_mask):
        return tl.where(
            self.query_mask_1[:, None] & self.query_mask_0[:, None] & seq_mask,
            S,
            float("-inf"),
        )

    @triton.jit
    def apply_score_bias(self, S, seq_offset):
        if self.cfg.USE_ALIBI_SLOPES:
            # prescale w. RCP_LN2 for later exp2
            S += (
                self.alibi_slope[:, None]
                * (seq_offset - self.context_len)
                * self.cfg.RCP_LN2
            )

        if self.cfg.USE_QQ_BIAS:
            # compute key positions relative to query section
            key_rel_pos = seq_offset - self.context_len  # shape: [BLOCK_SIZE]
            # load bias only for keys that correspond to queries
            is_query_key = key_rel_pos >= 0 and key_rel_pos < self.qq_bias_stride_0
            qq_bias = tl.load(
                self.qq_bias_row_ptrs + key_rel_pos[None, :],
                # avoid OOB for context keys and for padded query rows
                mask=self.query_mask_0[:, None] & is_query_key[None, :],
                other=0.0,
            )
            # prescale w. RCP_LN2 for later exp2
            S += qq_bias * self.cfg.RCP_LN2
        return S

    @triton.jit
    def softmax_update(self, S, M, L, acc):
        return softmax_update(S, M, L, acc)

    @triton.jit
    def compute_pv(self, P, V, acc):
        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        return tl.dot(P.to(V.dtype), V, acc=acc)

    @triton.jit
    def store_output(
        self,
        acc,
        L,
        output_ptr,
        output_stride_0,
        output_stride_1,
        out_scale_ptr,
        FP8_MIN: tl.constexpr,
        FP8_MAX: tl.constexpr,
    ):
        # This helps the compiler do Newton Raphson on l_i vs on acc which is much larger.
        if self.v_descale is not None:
            one_over_L = self.v_descale / L[:, None]
        else:
            one_over_L = 1.0 / L[:, None]
        acc = acc * one_over_L
        if out_scale_ptr is not None:
            acc = acc / tl.load(out_scale_ptr)

        if output_ptr.type.element_ty.is_fp8():
            acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

        output_offset = (
            self.query_offset_0[:, None] * output_stride_0
            + self.query_offset_1[:, None] * output_stride_1
            + self.offs_vd[None, :]
        )

        tl.store(
            output_ptr + output_offset,
            acc,
            mask=self.v_dim_mask[None, :]
            & self.query_mask_0[:, None]
            & self.query_mask_1[:, None],
        )

    @triton.jit
    def store_partial(
        self,
        acc,
        M,
        L,
        segm_output_ptr,
        segm_max_ptr,
        segm_expsum_ptr,
        segm_idx,
        LENGTH_AWARE_SPLIT: tl.constexpr = False,
        num_tokens=1,
    ):
        """Split-KV partials for reduce_segments, which also applies out_scale:
        segm_output: [num_tokens, num_query_heads, NUM_SEGMENTS_PER_SEQ, V_HEAD_SIZE_PADDED]
        segm_max / segm_expsum: [num_tokens, num_query_heads, NUM_SEGMENTS_PER_SEQ]
        With LENGTH_AWARE_SPLIT the same buffers are slot-major,
        [NUM_SEGMENTS_PER_SEQ, num_tokens, num_query_heads(, V_HEAD_SIZE_PADDED)].
        """
        store_partial(
            self.cfg,
            acc,
            M,
            L,
            segm_output_ptr,
            segm_max_ptr,
            segm_expsum_ptr,
            segm_idx,
            self.v_descale,
            self.query_offset_0,
            self.query_offset_1,
            self.offs_vd,
            self.v_dim_mask,
            self.query_mask_0,
            self.query_mask_1,
            LENGTH_AWARE_SPLIT,
            num_tokens,
        )


@triton.jit
def softmax_update(S, M, L, acc):
    # compute running maximum
    # m_j : (BLOCK_M,)
    m_j = tl.maximum(M, tl.max(S, axis=1))

    # A sliding window can mask all keys of a row in a tile. Subtract 0 to avoid
    # NaN, but keep the max at -inf so that the masked tile changes no state.
    m_safe = tl.where(m_j > float("-inf"), m_j, 0.0)

    # P : (BLOCK_M, TILE_SIZE)
    P = tl.math.exp2(S - m_safe[:, None])

    # l_j : (BLOCK_M,)
    l_j = tl.sum(P, axis=1)

    # alpha : (BLOCK_M, )
    alpha = tl.math.exp2(M - m_safe)

    # acc : (BLOCK_M, HEAD_SIZE_PADDED)
    acc = acc * alpha[:, None]

    # update constants
    L = L * alpha + l_j
    M = m_j
    return P, M, L, acc


@triton.jit
def store_partial(
    cfg,
    acc,
    M,
    L,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    segm_idx,
    v_descale,
    query_offset_0,
    query_offset_1,
    offs_vd,
    v_dim_mask,
    query_mask_0,
    query_mask_1,
    LENGTH_AWARE_SPLIT: tl.constexpr = False,
    num_tokens=1,
):
    if v_descale is not None:
        acc = acc * v_descale

    if LENGTH_AWARE_SPLIT:
        # slot-major partials [segment, token, head]: the slots a batch uses fill
        # one dense region instead of the head of every token's slot block
        segm_offset = (
            segm_idx.to(tl.int64) * num_tokens + query_offset_0
        ) * cfg.NUM_QUERY_HEADS + query_offset_1
        segm_output_offset = (
            segm_offset[:, None] * cfg.V_HEAD_SIZE_PADDED + offs_vd[None, :]
        )
    else:
        segm_output_offset = (
            query_offset_0[:, None].to(tl.int64)
            * (cfg.NUM_QUERY_HEADS * cfg.NUM_SEGMENTS_PER_SEQ * cfg.V_HEAD_SIZE_PADDED)
            + query_offset_1[:, None]
            * (cfg.NUM_SEGMENTS_PER_SEQ * cfg.V_HEAD_SIZE_PADDED)
            + segm_idx * cfg.V_HEAD_SIZE_PADDED
            + offs_vd[None, :]
        )
    tl.store(
        segm_output_ptr + segm_output_offset,
        acc,
        mask=v_dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
    )
    if not LENGTH_AWARE_SPLIT:
        segm_offset = (
            query_offset_0.to(tl.int64)
            * (cfg.NUM_QUERY_HEADS * cfg.NUM_SEGMENTS_PER_SEQ)
            + query_offset_1 * cfg.NUM_SEGMENTS_PER_SEQ
            + segm_idx
        )
    row_mask = query_mask_0 & query_mask_1
    # a row with no visible key here must not set the row max in reduce_segments
    M = tl.where(L > 0.0, M, float("-inf"))
    tl.store(segm_max_ptr + segm_offset, M, mask=row_mask)
    tl.store(segm_expsum_ptr + segm_offset, L, mask=row_mask)


@triton.jit
def initial_row_max(cfg, sink_ptr, query_offset_1, query_mask_1, segm_idx):
    M = tl.full([cfg.BLOCK_M], float("-inf"), dtype=tl.float32)
    # only the first segment counts the sink
    if cfg.USE_SINKS and (cfg.NUM_SEGMENTS_PER_SEQ == 1 or segm_idx == 0):
        # Prescale with RCP_LN2, needed for exp2
        M = (
            tl.load(
                sink_ptr + query_offset_1,
                mask=query_mask_1,
                other=float("-inf"),
            ).to(dtype=tl.float32)
            * cfg.RCP_LN2
        )
    return M


@triton.jit
def attention_loop(
    pgm, kv_loader, M, L, acc, tile_start, tile_end, MASKED: tl.constexpr
):
    """Online softmax over tiles [tile_start, tile_end)."""
    cfg = pgm.cfg
    for j in range(tile_start, tile_end):
        seq_offset = j * cfg.TILE_SIZE + kv_loader.offs_t
        block_idx = kv_loader.block_ids(j, seq_offset)
        tile_mask = kv_loader.tile_mask(seq_offset, MASKED)
        k_load = kv_loader.prepare_k_load(j, seq_offset, block_idx, tile_mask)
        k_hi_load = None
        if cfg.HEAD_SIZE_LO > 0:
            k_hi_load = kv_loader.prepare_k_hi_load(seq_offset, block_idx, tile_mask)
        v_load = kv_loader.prepare_v_load(
            j,
            seq_offset,
            block_idx,
            kv_loader.value_mask(seq_offset, tile_mask, MASKED),
        )
        K = kv_loader.load_k(k_load, pgm.q.dtype)
        K_hi = None
        if cfg.HEAD_SIZE_LO > 0:
            K_hi = kv_loader.load_k(k_hi_load, pgm.q.dtype)
        V = kv_loader.load_v(v_load, pgm.q.dtype)
        # position-only, so it can overlap the QK dot
        if MASKED:
            seq_mask = pgm.causal_mask(seq_offset)
        S = pgm.compute_qk(K, K_hi)
        if MASKED:
            S = pgm.apply_mask_qk(S, seq_offset, seq_mask)
        S = pgm.apply_score_bias(S, seq_offset)
        P, M, L, acc = pgm.softmax_update(S, M, L, acc)
        acc = pgm.compute_pv(P, V, acc)
    return M, L, acc


@triton.jit(repr=_kernel_unified_attention_repr)
def kernel_unified_attention(
    output_ptr,  # [num_tokens, num_query_heads, head_size], None when split
    segm_output_ptr,
    # [num_tokens, num_query_heads, num_segments, head_size], None unless split
    segm_max_ptr,  # [num_tokens, num_query_heads, num_segments]
    segm_expsum_ptr,  # [num_tokens, num_query_heads, num_segments]
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    value_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    alibi_slopes_ptr,  # [num_query_heads]
    qq_bias_ptr,  # [num_query_tokens, num_query_tokens]
    scale: tl.constexpr,  # float32
    q_descale_ptr,  # float32
    k_descale_ptr,  # float32
    v_descale_ptr,  # float32
    out_scale_ptr,  # float32
    softcap,  # float32
    num_query_heads: tl.constexpr,  # int
    num_queries_per_kv: tl.constexpr,  # int
    block_table_stride: tl.int64,  # int
    query_stride_0: tl.int64,  # int
    query_stride_1: tl.int64,  # int, should be equal to head_size
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int, should be equal to head_size
    qq_bias_stride_0: tl.int64,  # int
    BLOCK_SIZE: tl.constexpr,  # int
    TILE_SIZE: tl.constexpr,  # int must be power of 2
    HEAD_SIZE: tl.constexpr,  # int
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    V_HEAD_SIZE: tl.constexpr,  # int, value head size (may differ from HEAD_SIZE)
    V_HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    USE_ALIBI_SLOPES: tl.constexpr,  # bool
    USE_QQ_BIAS: tl.constexpr,  # bool
    USE_SOFTCAP: tl.constexpr,  # bool
    USE_SINKS: tl.constexpr,  # bool
    SLIDING_WINDOW: tl.constexpr,  # int
    BIDIRECTIONAL_QUERY_BLOCK: tl.constexpr,  # bool
    stride_k_cache_0: tl.int64,  # int
    stride_k_cache_1: tl.int64,  # int
    stride_k_cache_2: tl.int64,  # int
    stride_k_cache_3: tl.constexpr,  # int
    stride_v_cache_0: tl.int64,  # int
    stride_v_cache_1: tl.int64,  # int
    stride_v_cache_2: tl.int64,  # int
    stride_v_cache_3: tl.constexpr,  # int
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,  # int
    FP8_MIN: tl.constexpr = float8_info.min,
    FP8_MAX: tl.constexpr = float8_info.max,
    ALL_DECODE: tl.constexpr = False,  # bool
    SHUFFLED_KV_CACHE: tl.constexpr = False,  # bool
    SPLIT_UNMASKED_LOOP: tl.constexpr = False,  # bool
    K_WIDTH: tl.constexpr = 0,  # int
    # Split-KV (3d grid)
    GRID_3D: tl.constexpr = False,  # bool, (q_block, kv_head, segment) grid
    NUM_SEGMENTS_PER_SEQ: tl.constexpr = 1,  # int
    PACK_TWO_KV_HEADS: tl.constexpr = False,
    # only used to name the 3d kernel
    num_warps: tl.constexpr = 4,  # int
    waves_per_eu: tl.constexpr = 0,  # int
    num_stages: tl.constexpr = 2,  # int
    IS_Q_FP8: tl.constexpr = False,  # bool
    IS_KV_FP8: tl.constexpr = False,  # bool
    # Length-aware split-KV (3d grid only)
    split_budget=1,  # int, segments per KV head the batch shares (LENGTH_AWARE_SPLIT)
    LENGTH_AWARE_SPLIT: tl.constexpr = False,  # bool, grid axis 0 = work items x heads
    SEQ_BLOCK: tl.constexpr = 0,  # int, seq_lens read per step (LENGTH_AWARE_SPLIT)
    ITEM_RUN: tl.constexpr = 1,  # int, work items per KV head in a row (LENGTH_AWARE_SPLIT)
    num_tokens=1,  # int, query tokens: the partials' slot stride (LENGTH_AWARE_SPLIT)
    DECODE_SEGMENTS: tl.constexpr = 0,
    DECODE_THRESHOLD: tl.constexpr = 0,
    DECODE_TAIL: tl.constexpr = False,
    decode_widths_ptr=None,
    HEAD_SIZE_LO: tl.constexpr = 0,  # int, first QK head chunk; 0 = one padded chunk
    HEAD_SIZE_HI: tl.constexpr = 0,  # int, HEAD_SIZE - HEAD_SIZE_LO
):
    """Paged causal attention, one program per (query block, kv head[, segment]).

    GRID_3D=False: grid (num_kv_heads, num_q_blocks).
    GRID_3D=True: grid (num_q_blocks, num_kv_heads, NUM_SEGMENTS_PER_SEQ); with more
    than one segment the program writes fp32 partials for reduce_segments.
    """
    # SPLIT_UNMASKED_LOOP does not support SHUFFLED_KV_CACHE or SLIDING_WINDOW.
    tl.static_assert(
        not (SPLIT_UNMASKED_LOOP and SHUFFLED_KV_CACHE),
        "SPLIT_UNMASKED_LOOP does not support SHUFFLED_KV_CACHE",
    )
    tl.static_assert(
        not (SPLIT_UNMASKED_LOOP and SLIDING_WINDOW > 0),
        "SPLIT_UNMASKED_LOOP does not support sliding-window attention",
    )
    tl.static_assert(
        GRID_3D or NUM_SEGMENTS_PER_SEQ == 1,
        "NUM_SEGMENTS_PER_SEQ > 1 needs the 3d grid",
    )
    tl.static_assert(
        not LENGTH_AWARE_SPLIT or (GRID_3D and NUM_SEGMENTS_PER_SEQ > 1),
        "LENGTH_AWARE_SPLIT needs the 3d grid and more than one segment",
    )
    tl.static_assert(
        not SHUFFLED_KV_CACHE
        or (TILE_SIZE % K_WIDTH == 0 and BLOCK_SIZE % K_WIDTH == 0),
        "SHUFFLED_KV_CACHE needs TILE_SIZE and BLOCK_SIZE to be multiples of K_WIDTH",
    )
    tl.static_assert(
        not (HEAD_SIZE_LO > 0 and SHUFFLED_KV_CACHE),
        "HEAD_SIZE_LO is incompatible with SHUFFLED_KV_CACHE",
    )
    tl.static_assert(
        HEAD_SIZE_LO == 0 or HEAD_SIZE_LO + HEAD_SIZE_HI == HEAD_SIZE,
        "HEAD_SIZE_LO + HEAD_SIZE_HI must equal HEAD_SIZE",
    )
    tl.static_assert(
        HEAD_SIZE_LO == 0
        or (
            (HEAD_SIZE_LO & (HEAD_SIZE_LO - 1)) == 0
            and (HEAD_SIZE_HI & (HEAD_SIZE_HI - 1)) == 0
        ),
        "HEAD_SIZE_LO and HEAD_SIZE_HI must be powers of 2",
    )

    tl.static_assert(
        not PACK_TWO_KV_HEADS
        or (
            GRID_3D
            and ALL_DECODE
            and not LENGTH_AWARE_SPLIT
            and not DECODE_SEGMENTS
            and NUM_SEGMENTS_PER_SEQ > 1
            and BLOCK_M == 16
            and num_queries_per_kv == 8
            and HEAD_SIZE == V_HEAD_SIZE == 64
            and BLOCK_SIZE == TILE_SIZE == 64
        )
    )
    if PACK_TWO_KV_HEADS:
        q_block_global_idx = tl.program_id(1)
        kv_head_idx = tl.program_id(0) * 2
        segm_idx = tl.program_id(2)
    elif GRID_3D:
        q_block_global_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        segm_idx = tl.program_id(2)
    else:
        kv_head_idx = tl.program_id(0)
        q_block_global_idx = tl.program_id(1)
        segm_idx = 0

    cfg = AttentionConfig(
        num_query_heads,
        num_queries_per_kv,
        BLOCK_SIZE,
        TILE_SIZE,
        HEAD_SIZE_PADDED,
        V_HEAD_SIZE_PADDED,
        BLOCK_Q,
        BLOCK_M,
        USE_ALIBI_SLOPES,
        USE_QQ_BIAS,
        USE_SOFTCAP,
        USE_SINKS,
        SLIDING_WINDOW,
        BIDIRECTIONAL_QUERY_BLOCK,
        ALL_DECODE,
        SHUFFLED_KV_CACHE,
        SPLIT_UNMASKED_LOOP,
        K_WIDTH,
        NUM_SEGMENTS_PER_SEQ,
        GRID_3D,
        stride_k_cache_3,
        stride_v_cache_3,
        HEAD_SIZE_LO,
        HEAD_SIZE_HI,
    )

    if DECODE_SEGMENTS:
        HALF: tl.constexpr = DECODE_SEGMENTS // 2
        GROUP: tl.constexpr = NUM_SEGMENTS_PER_SEQ // HALF
        tl.static_assert(GRID_3D and ALL_DECODE and not LENGTH_AWARE_SPLIT)
        tl.static_assert(HALF * GROUP == NUM_SEGMENTS_PER_SEQ)
        start = q_block_global_idx // GROUP * GROUP
        winner, longest = decode_recipient(
            seq_lens_ptr, num_seqs, start, GROUP, DECODE_THRESHOLD, DECODE_TAIL
        )
        seq_idx = q_block_global_idx
        if DECODE_TAIL:
            seq_len = tl.load(
                seq_lens_ptr + seq_idx, mask=seq_idx < num_seqs, other=0
            ).to(tl.int32)
        else:
            seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
        tiles_per_segment = cdiv_fn(seq_len, DECODE_SEGMENTS * TILE_SIZE)
        if winner >= 0:
            if segm_idx < HALF:
                seq_idx = winner
                segm_idx = segm_idx * GROUP + q_block_global_idx % GROUP
                seq_len = longest
                tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
            else:
                if seq_idx == winner:
                    return
                segm_idx -= HALF
                tiles_per_segment = cdiv_fn(seq_len, HALF * TILE_SIZE)
        if DECODE_TAIL and seq_idx >= num_seqs:
            return
        if (kv_head_idx == 0) & (segm_idx == 0):
            tl.store(decode_widths_ptr + seq_idx, tiles_per_segment)
        q_block_local_idx: tl.int32 = 0
        cur_batch_query_len: tl.int32 = 1
        cur_batch_in_all_start_index = seq_idx
    elif LENGTH_AWARE_SPLIT:
        # one q block per sequence; axis 0 enumerates (work item, KV head) pairs
        NUM_KV_HEADS: tl.constexpr = num_query_heads // num_queries_per_kv
        kv_head_idx = (q_block_global_idx // ITEM_RUN) % NUM_KV_HEADS
        item = (q_block_global_idx // (ITEM_RUN * NUM_KV_HEADS)) * ITEM_RUN + (
            q_block_global_idx % ITEM_RUN
        )
        seq_idx, segm_idx, seq_len, segment_tokens = find_work_item(
            item, seq_lens_ptr, num_seqs, split_budget, NUM_SEGMENTS_PER_SEQ, SEQ_BLOCK
        )
        if seq_idx >= num_seqs:
            return
        q_block_local_idx: tl.int32 = 0
        cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx).to(
            tl.int32
        )
        cur_batch_query_len = (
            tl.load(query_start_len_ptr + seq_idx + 1).to(tl.int32)
            - cur_batch_in_all_start_index
        )
        if cur_batch_query_len == 0:
            return
    elif ALL_DECODE:
        seq_idx = q_block_global_idx
        q_block_local_idx: tl.int32 = 0
        cur_batch_query_len: tl.int32 = 1
        cur_batch_in_all_start_index: tl.int32 = q_block_global_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
        )

        # seq metadata may be int64; positions fit int32, addresses widen to int64
        q_block_start_idx = (
            tl.load(query_start_len_ptr + seq_idx).to(tl.int32) // BLOCK_Q + seq_idx
        )

        q_block_local_idx = q_block_global_idx - q_block_start_idx

        cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx).to(
            tl.int32
        )
        cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1).to(
            tl.int32
        )

        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

        if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
            return

    segm_tile_start = 0
    if not DECODE_SEGMENTS:
        tiles_per_segment = 0
    if GRID_3D and not DECODE_SEGMENTS:
        # number of segments for this particular sequence
        if LENGTH_AWARE_SPLIT:
            # find_work_item already read this sequence's length
            num_segments = seq_num_segments(
                seq_len, segment_tokens, NUM_SEGMENTS_PER_SEQ
            )
        else:
            # sequence len for this particular sequence
            seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
            num_segments = NUM_SEGMENTS_PER_SEQ
        if SLIDING_WINDOW > 0:
            tile_lo, window_tiles = split_window_tiles(
                seq_len, cur_batch_query_len, TILE_SIZE, SLIDING_WINDOW
            )
            tiles_per_segment = cdiv_fn(window_tiles, num_segments)
            segm_tile_start = tile_lo + segm_idx * tiles_per_segment
        else:
            tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)
            segm_tile_start = segm_idx * tiles_per_segment
    if GRID_3D:
        if DECODE_SEGMENTS:
            segm_tile_start = segm_idx * tiles_per_segment
        # This segment owns no tiles
        if segm_tile_start * TILE_SIZE >= seq_len:
            return

    if PACK_TWO_KV_HEADS:
        _attention_decode_2h(
            cfg,
            segm_output_ptr,
            segm_max_ptr,
            segm_expsum_ptr,
            query_ptr,
            key_cache_ptr,
            value_cache_ptr,
            sink_ptr,
            block_tables_ptr,
            seq_idx,
            kv_head_idx // 2,
            segm_idx,
            seq_len,
            segm_tile_start,
            tiles_per_segment,
            scale,
            q_descale_ptr,
            k_descale_ptr,
            v_descale_ptr,
            block_table_stride,
            query_stride_0,
            query_stride_1,
            stride_k_cache_0,
            stride_k_cache_1,
            stride_v_cache_0,
            stride_v_cache_1,
        )
        return

    offs_m = tl.arange(0, BLOCK_M)
    # with the head split, offs_d is the first chunk only
    if HEAD_SIZE_LO > 0:
        offs_d = tl.arange(0, HEAD_SIZE_LO)
    else:
        offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_vd = tl.arange(0, V_HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    offs_shfl = None
    if SHUFFLED_KV_CACHE:
        offs_shfl = tl.arange(0, TILE_SIZE * HEAD_SIZE_PADDED)

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    if HEAD_SIZE_PADDED != HEAD_SIZE and HEAD_SIZE_LO == 0:
        dim_mask = offs_d < HEAD_SIZE
    else:
        dim_mask = tl.full((1,), 1, dtype=tl.int1)
    if V_HEAD_SIZE_PADDED != V_HEAD_SIZE:
        v_dim_mask = offs_vd < V_HEAD_SIZE
    else:
        v_dim_mask = tl.full((1,), 1, dtype=tl.int1)
    # Rows past BLOCK_Q tokens belong to the next q block, which stores them.
    query_mask_0 = (query_pos < cur_batch_query_len) & (
        offs_m // num_queries_per_kv < BLOCK_Q
    )
    query_mask_1 = query_offset_1 < num_query_heads

    # the 3d launch keeps Q cached for the other segments of the query block
    if not GRID_3D and (ALL_DECODE or BLOCK_M >= num_query_heads):
        Q_cache_modifier: tl.constexpr = ".cg"
    else:
        Q_cache_modifier: tl.constexpr = ""
    # Q : (BLOCK_M, HEAD_SIZE_PADDED), or (BLOCK_M, HEAD_SIZE_LO) with the split
    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        other=0.0,
        cache_modifier=Q_cache_modifier,
    )
    Q_hi = None
    if HEAD_SIZE_LO > 0:
        # Q_hi : (BLOCK_M, HEAD_SIZE_HI)
        offs_d_hi = HEAD_SIZE_LO + tl.arange(0, HEAD_SIZE_HI)
        Q_hi = tl.load(
            query_ptr
            + query_offset_0[:, None] * query_stride_0
            + query_offset_1[:, None] * query_stride_1
            + offs_d_hi[None, :],
            mask=query_mask_0[:, None] & query_mask_1[:, None],
            other=0.0,
            cache_modifier=Q_cache_modifier,
        )

    block_table_offset = seq_idx * block_table_stride

    M = initial_row_max(cfg, sink_ptr, query_offset_1, query_mask_1, segm_idx)
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, V_HEAD_SIZE_PADDED], dtype=tl.float32)

    if NUM_SEGMENTS_PER_SEQ == 1:
        # sequence len for this particular sequence
        seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)

    pgm = AttentionProgram.initialize(
        cfg,
        Q,
        Q_hi,
        query_pos,
        query_offset_0,
        query_offset_1,
        query_mask_0,
        query_mask_1,
        offs_vd,
        v_dim_mask,
        seq_len,
        q_block_local_idx,
        cur_batch_query_len,
        segm_tile_start,
        tiles_per_segment,
        scale,
        softcap,
        q_descale_ptr,
        k_descale_ptr,
        v_descale_ptr,
        alibi_slopes_ptr,
        qq_bias_ptr,
        qq_bias_stride_0,
    )

    kv_loader = KVLoader(
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr,
        block_table_offset,
        kv_head_idx,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        offs_t,
        offs_d,
        offs_vd,
        offs_shfl,
        dim_mask,
        v_dim_mask,
        pgm.max_seq_prefix_len,
        tl.maximum(pgm.max_seq_prefix_len - 1, 0) // BLOCK_SIZE,
    )

    masked_tile_start = pgm.tile_start
    if SPLIT_UNMASKED_LOOP:
        M, L, acc = attention_loop(
            pgm, kv_loader, M, L, acc, pgm.tile_start, pgm.unmasked_tile_end, False
        )
        masked_tile_start = pgm.unmasked_tile_end
    M, L, acc = attention_loop(
        pgm, kv_loader, M, L, acc, masked_tile_start, pgm.tile_end, True
    )

    # epilogue
    if NUM_SEGMENTS_PER_SEQ > 1:
        pgm.store_partial(
            acc,
            M,
            L,
            segm_output_ptr,
            segm_max_ptr,
            segm_expsum_ptr,
            segm_idx,
            LENGTH_AWARE_SPLIT,
            num_tokens,
        )
    else:
        pgm.store_output(
            acc,
            L,
            output_ptr,
            output_stride_0,
            output_stride_1,
            out_scale_ptr,
            FP8_MIN,
            FP8_MAX,
        )


@triton.jit
def _decode_2h_accumulate(
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    pair_idx,
    seq_idx,
    seq_len,
    segm_tile_start,
    tile_end,
    qk_scale,
    block_table_stride,
    query_stride_0,
    query_stride_1,
    stride_k_cache_0,
    stride_k_cache_1,
    stride_v_cache_0,
    stride_v_cache_1,
    M,
    ISOLATE_HEADS: tl.constexpr,
):
    HD: tl.constexpr = 64
    TILE: tl.constexpr = 64
    offs_m = tl.arange(0, 16)
    offs_d2 = tl.arange(0, 2 * HD)
    offs_t = tl.arange(0, TILE)
    q_head = pair_idx * 16 + offs_m
    q_row_offset = seq_idx * query_stride_0 + q_head[:, None] * query_stride_1
    if ISOLATE_HEADS:
        Q = tl.load(query_ptr + q_row_offset + tl.arange(0, HD)[None, :])
    else:
        # Block-diagonal Q places each row in its KV head's 64 input columns.
        own = (offs_d2[None, :] // HD) == (offs_m[:, None] // 8)
        Q = tl.load(
            query_ptr + q_row_offset + (offs_d2[None, :] % HD), mask=own, other=0.0
        )

    L = tl.full([16], 1.0, dtype=tl.float32)
    acc = tl.zeros([16, 2 * HD], dtype=tl.float32)

    # in-page offsets of the two heads (adjacent in NHD: 128 contiguous bytes a token)
    kv_head0 = pair_idx * 2
    if ISOLATE_HEADS:
        # Put the two heads on the output axis so each score only consumes its
        # own head's keys. Select the matching group before softmax.
        offs_t2 = tl.arange(0, 2 * TILE)
        k_off_page = (
            (kv_head0 + offs_t2[None, :] // TILE) * HD
            + tl.arange(0, HD)[:, None]
            + (offs_t2[None, :] % TILE) * stride_k_cache_1
        )
    else:
        k_off_page = (
            kv_head0 * HD + offs_d2[:, None] + offs_t[None, :] * stride_k_cache_1
        )
    v_off_page = (
        kv_head0 * HD + offs_t[:, None] * stride_v_cache_1 + offs_d2[None, :]
    )  # [64, 128]
    block_table_offset = seq_idx * block_table_stride

    for j in range(segm_tile_start, tile_end):
        page = tl.load(block_tables_ptr + block_table_offset + j).to(tl.int64)
        K = tl.load(
            key_cache_ptr + page * stride_k_cache_0 + k_off_page, cache_modifier=".cg"
        ).to(Q.dtype)
        V = tl.load(
            value_cache_ptr + page * stride_v_cache_0 + v_off_page, cache_modifier=".cg"
        ).to(Q.dtype)
        scores = tl.dot(Q, K)
        if ISOLATE_HEADS:
            scores_by_head = tl.reshape(scores, (16, 2, TILE))
            scores_even, scores_odd = tl.split(tl.permute(scores_by_head, (0, 2, 1)))
            scores = tl.where(offs_m[:, None] < 8, scores_even, scores_odd)
        S = qk_scale * scores
        if (j + 1) * TILE > seq_len:
            S = tl.where((j * TILE + offs_t)[None, :] < seq_len, S, float("-inf"))
        P, M, L, acc = softmax_update(S, M, L, acc)
        acc = tl.dot(P.to(V.dtype), V, acc=acc)  # [16, 128]

    return M, L, acc


@triton.jit
def _attention_decode_2h(
    cfg,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_idx,
    pair_idx,
    segm_idx,
    seq_len,
    segm_tile_start,
    tiles_per_segment,
    scale,
    q_descale_ptr,
    k_descale_ptr,
    v_descale_ptr,
    block_table_stride,
    query_stride_0,
    query_stride_1,
    stride_k_cache_0,
    stride_k_cache_1,
    stride_v_cache_0,
    stride_v_cache_1,
):
    """Compute two adjacent heads; replay a segment if its exp-sum contains NaN."""
    HD: tl.constexpr = 64
    tile_end = tl.minimum(segm_tile_start + tiles_per_segment, cdiv_fn(seq_len, 64))
    qk_scale = scale * cfg.RCP_LN2

    offs_m = tl.arange(0, 16)
    q_head = pair_idx * 16 + offs_m
    query_mask = tl.full((16,), True, tl.int1)
    initial_max = initial_row_max(cfg, sink_ptr, q_head, query_mask, segm_idx)
    if q_descale_ptr is not None:
        qk_scale = qk_scale * tl.load(q_descale_ptr)
    if k_descale_ptr is not None:
        qk_scale = qk_scale * tl.load(k_descale_ptr)
    out_factor: tl.float32 = 1.0
    if v_descale_ptr is not None:
        out_factor = tl.load(v_descale_ptr)

    M, L, acc = _decode_2h_accumulate(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr,
        pair_idx,
        seq_idx,
        seq_len,
        segm_tile_start,
        tile_end,
        qk_scale,
        block_table_stride,
        query_stride_0,
        query_stride_1,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_v_cache_0,
        stride_v_cache_1,
        initial_max,
        False,
    )
    # A live NaN in QK makes its row's online exp-sum NaN through the end of
    # the segment. Replay those segments with head-local scores before storing.
    has_nan = tl.max((L != L).to(tl.int32), axis=0)  # noqa: PLR0124
    if has_nan:
        M, L, acc = _decode_2h_accumulate(
            query_ptr,
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr,
            pair_idx,
            seq_idx,
            seq_len,
            segm_tile_start,
            tile_end,
            qk_scale,
            block_table_stride,
            query_stride_0,
            query_stride_1,
            stride_k_cache_0,
            stride_k_cache_1,
            stride_v_cache_0,
            stride_v_cache_1,
            initial_max,
            True,
        )

    # Keep each row's own value-head half before writing the shared partial layout.
    acc3 = tl.reshape(acc, (16, 2, HD))
    sel = tl.arange(0, 2)[None, :, None] == (offs_m // 8)[:, None, None]
    out = tl.sum(tl.where(sel, acc3, 0.0), axis=1)
    token_rows = tl.full((16,), seq_idx, tl.int32)
    store_partial(
        cfg,
        out,
        M,
        L,
        segm_output_ptr,
        segm_max_ptr,
        segm_expsum_ptr,
        segm_idx,
        out_factor,
        token_rows,
        q_head,
        tl.arange(0, HD),
        tl.full((HD,), True, tl.int1),
        query_mask,
        query_mask,
    )


@triton.jit
def reduce_decode_slots(
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    row,
    num_tiles,
    tiles_per_segment,
    offs_vd,
    STRIDE: tl.constexpr,
    SLOTS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Read only the slots whose first KV tile is inside this request."""
    slots = tl.arange(0, SLOTS)
    valid = slots * tiles_per_segment < num_tiles
    offsets = row * STRIDE + slots
    maxima = tl.load(segm_max_ptr + offsets, mask=valid, other=float("-inf"))
    maximum = tl.max(maxima)
    maximum = tl.where(maximum > float("-inf"), maximum, 0.0)
    weights = tl.math.exp2(maxima - maximum)
    sums = tl.load(segm_expsum_ptr + offsets, mask=valid, other=0.0)
    partials = tl.load(
        segm_output_ptr + offsets[:, None] * HEAD_DIM + offs_vd[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    return tl.sum(partials * weights[:, None], axis=0), tl.sum(sums * weights)


_reduce_segments_repr = make_kernel_repr(
    "reduce_segments",
    [
        "num_query_heads",
        "TILE_SIZE",
        "HEAD_SIZE",
        "V_HEAD_SIZE",
        "NUM_SEGMENTS_PER_SEQ",
        "SEGMENT_BLOCK",
        "BLOCK_D",
        "FAST_DECODE",
        "DECODE_SEGMENTS",
        "LENGTH_AWARE_SPLIT",
        "SEQ_BLOCK",
        "LENGTH_AWARE_SEGMENT_BLOCK",
    ],
)


@triton.jit(repr=_reduce_segments_repr)
def reduce_segments(
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    segm_output_ptr,
    # [num_tokens, num_query_heads, max_num_segments, head_size]
    segm_max_ptr,  # [num_tokens, num_query_heads, max_num_segments]
    segm_expsum_ptr,  # [num_tokens, num_query_heads, max_num_segments]
    seq_lens_ptr,  # [num_seqs]
    num_seqs,  # int
    num_query_heads: tl.constexpr,  # int
    out_scale_ptr,  # float32
    segm_tiles_ptr,  # [1] int32 tiles a KV segment covers (split rebalance), or None
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int, should be equal to head_size
    block_table_stride: tl.int64,  # int
    TILE_SIZE: tl.constexpr,  # int
    HEAD_SIZE: tl.constexpr,  # int, must be power of 2
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    V_HEAD_SIZE: tl.constexpr,  # int, value head size (may differ from HEAD_SIZE)
    V_HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,  # int
    FP8_MIN: tl.constexpr = float8_info.min,
    FP8_MAX: tl.constexpr = float8_info.max,
    SEGMENT_BLOCK: tl.constexpr = 0,  # segments per merge step, 0 = all at once
    BLOCK_D: tl.constexpr = 0,  # head-dim slice per program (grid axis 2), 0 = all
    FAST_DECODE: tl.constexpr = False,
    DECODE_SEGMENTS: tl.constexpr = 0,
    decode_widths_ptr=None,
    split_budget=1,  # int, as passed to the 3d kernel_unified_attention launch
    LENGTH_AWARE_SPLIT: tl.constexpr = False,  # bool, see seq_num_segments
    SEQ_BLOCK: tl.constexpr = 0,  # int, seq_lens read per step (LENGTH_AWARE_SPLIT)
    LENGTH_AWARE_SEGMENT_BLOCK: tl.constexpr = 0,  # int, used slots merged per step
    num_tokens=1,  # int, as passed to the 3d kernel_unified_attention launch
    SLIDING_WINDOW: tl.constexpr = 0,  # int, the producer's; carves its window
    # Epilogue (Qwen3-Next / Qwen3.5 attention output gate): out * sigmoid(gate),
    # gate [num_tokens, num_query_heads * V_HEAD_SIZE], rounded as the unfused ops.
    # (None without the gate: a constexpr, so the ungated kernel keeps its arguments)
    gate_ptr=None,
    gate_stride_0=None,
    # Output row r is query token rows[r] (only those rows are reduced), or None.
    rows_ptr=None,
):
    out_row_idx = tl.program_id(0)
    if rows_ptr is not None:
        query_token_idx = tl.load(rows_ptr + out_row_idx).to(tl.int32)
    else:
        query_token_idx = out_row_idx
    query_head_idx = tl.program_id(1)

    out_scale = None
    if out_scale_ptr is not None:
        out_scale = 1 / tl.load(out_scale_ptr)

    if LENGTH_AWARE_SPLIT:
        # independent of this program's sequence: issue it first
        segment_tokens = batch_segment_tokens(
            load_seq_lens(seq_lens_ptr, num_seqs, 0, SEQ_BLOCK),
            seq_lens_ptr,
            num_seqs,
            split_budget,
            SEQ_BLOCK,
        )

    if FAST_DECODE:
        tl.static_assert(V_HEAD_SIZE == V_HEAD_SIZE_PADDED and BLOCK_D == 0)
        seq_idx = query_token_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
        )

    # sequence len for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # number of segments for this particular sequence
    if LENGTH_AWARE_SPLIT:
        num_segments = seq_num_segments(seq_len, segment_tokens, NUM_SEGMENTS_PER_SEQ)
    else:
        num_segments = NUM_SEGMENTS_PER_SEQ
    if FAST_DECODE:
        num_tiles = cdiv_fn(seq_len, TILE_SIZE)
        if DECODE_SEGMENTS:
            tiles_per_segment = tl.load(decode_widths_ptr + seq_idx)
        else:
            tiles_per_segment = cdiv_fn(num_tiles, NUM_SEGMENTS_PER_SEQ)
    elif segm_tiles_ptr is not None:
        tiles_per_segment = tl.load(segm_tiles_ptr)
        act_num_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
    elif SLIDING_WINDOW > 0:
        query_len = tl.load(query_start_len_ptr + seq_idx + 1) - tl.load(
            query_start_len_ptr + seq_idx
        )
        _, window_tiles = split_window_tiles(
            seq_len, query_len, TILE_SIZE, SLIDING_WINDOW
        )
        tiles_per_segment = cdiv_fn(window_tiles, num_segments)
        act_num_segments = cdiv_fn(window_tiles, tiles_per_segment)
    else:
        tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)
        if LENGTH_AWARE_SPLIT:
            tiles_per_segment = tl.maximum(tiles_per_segment, 1)
        act_num_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
    single_tile: tl.constexpr = (
        SEGMENT_BLOCK == 0 or SEGMENT_BLOCK >= NUM_SEGMENTS_PER_SEQ
    )
    if single_tile and not LENGTH_AWARE_SPLIT and not FAST_DECODE:
        segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
            [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
        )

    # BLOCK_D splits the head dim across grid axis 2, so a small batch still
    # launches enough programs to keep the reduce bandwidth- not latency-bound.
    if BLOCK_D == 0:
        D_TILE: tl.constexpr = V_HEAD_SIZE_PADDED
        offs_vd = tl.arange(0, V_HEAD_SIZE_PADDED)
    else:
        D_TILE: tl.constexpr = BLOCK_D
        offs_vd = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    if V_HEAD_SIZE_PADDED != V_HEAD_SIZE:
        v_dim_mask = offs_vd < V_HEAD_SIZE
    else:
        v_dim_mask = tl.full((1,), 1, dtype=tl.int1)

    if gate_ptr is not None:
        # issued before the segment loads, so its latency hides under them
        gate = tl.load(
            gate_ptr
            + query_token_idx.to(tl.int64) * gate_stride_0
            + query_head_idx * V_HEAD_SIZE
            + offs_vd,
            mask=v_dim_mask,
            other=0.0,
        )

    if FAST_DECODE:
        row = query_token_idx.to(tl.int64) * num_query_heads + query_head_idx
        if DECODE_SEGMENTS and tiles_per_segment * DECODE_SEGMENTS >= num_tiles:
            acc_sum, overall_expsum = reduce_decode_slots(
                segm_output_ptr,
                segm_max_ptr,
                segm_expsum_ptr,
                row,
                num_tiles,
                tiles_per_segment,
                offs_vd,
                NUM_SEGMENTS_PER_SEQ,
                DECODE_SEGMENTS,
                V_HEAD_SIZE_PADDED,
            )
        else:
            acc_sum, overall_expsum = reduce_decode_slots(
                segm_output_ptr,
                segm_max_ptr,
                segm_expsum_ptr,
                row,
                num_tiles,
                tiles_per_segment,
                offs_vd,
                NUM_SEGMENTS_PER_SEQ,
                NUM_SEGMENTS_PER_SEQ,
                V_HEAD_SIZE_PADDED,
            )
    elif LENGTH_AWARE_SPLIT:
        # slot-major partials (see AttentionProgram.store_partial), merged a block of
        # used slots at a time, so the cost follows the split, not the slot count
        segm_row = query_token_idx.to(tl.int64) * num_query_heads + query_head_idx
        offs_s = tl.arange(0, LENGTH_AWARE_SEGMENT_BLOCK)
        # the 3D kernel writes at most NUM_SEGMENTS_PER_SEQ slots
        act_num_segments = tl.minimum(act_num_segments, NUM_SEGMENTS_PER_SEQ)
        overall_max = float("-inf")
        overall_expsum = 0.0
        acc_sum = tl.zeros([D_TILE], dtype=tl.float32)
        for s0 in range(0, act_num_segments, LENGTH_AWARE_SEGMENT_BLOCK):
            segs = s0 + offs_s
            segm_mask = segs < act_num_segments
            segm_offset = segs.to(tl.int64) * num_tokens * num_query_heads + segm_row
            segm_max = tl.load(
                segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf")
            )
            segm_expsum = tl.load(
                segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0
            )
            segm_output = tl.load(
                segm_output_ptr
                + segm_offset[:, None] * V_HEAD_SIZE_PADDED
                + offs_vd[None, :],
                mask=segm_mask[:, None] & v_dim_mask[None, :],
                other=0.0,
            )
            block_max = tl.maximum(overall_max, tl.max(segm_max))
            # subtract 0 for an all -inf block to avoid NaN, but keep the running max
            # at -inf, or later finite maxima below 0 underflow against it
            safe_max = tl.where(block_max > float("-inf"), block_max, 0.0)
            rescale = tl.math.exp2(overall_max - safe_max)
            weight = tl.math.exp2(segm_max - safe_max)
            overall_expsum = overall_expsum * rescale + tl.sum(segm_expsum * weight)
            acc_sum = acc_sum * rescale + tl.sum(segm_output * weight[:, None], axis=0)
            overall_max = block_max
    elif single_tile:
        # load segment maxima
        segm_offset = (
            query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
            + query_head_idx * NUM_SEGMENTS_PER_SEQ
            + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
        )
        segm_max = tl.load(
            segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf")
        )
        overall_max = tl.max(segm_max)
        # a row with no visible key keeps sum 0, so its output stays 0, not NaN
        overall_max = tl.where(overall_max > float("-inf"), overall_max, 0.0)

        # load and rescale segment exp sums
        segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
        segm_expsum = segm_expsum * tl.math.exp2(segm_max - overall_max)
        overall_expsum = tl.sum(segm_expsum)

        # load, rescale, and add segment attention outputs
        segm_output_offset = (
            query_token_idx.to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED)
            + query_head_idx * (NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED)
            + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * V_HEAD_SIZE_PADDED
            + offs_vd[None, :]
        )
        segm_output = tl.load(
            segm_output_ptr + segm_output_offset,
            mask=segm_mask[:, None] & v_dim_mask[None, :],
            other=0.0,
        )
        segm_output *= tl.math.exp2(segm_max - overall_max)[:, None]
        acc_sum = tl.sum(segm_output, axis=0)
    else:
        segm_base = (
            query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
            + query_head_idx * NUM_SEGMENTS_PER_SEQ
        )
        segm_output_base = query_token_idx.to(tl.int64) * (
            num_query_heads * NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED
        ) + query_head_idx * (NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED)
        # Pass 1: the global max and exp-sum from the [S] statistics. Pass 2 then
        # weights each output tile by a fixed factor, so its loads carry no
        # loop-carried rescale and can be issued back to back.
        offs_all = tl.arange(0, NUM_SEGMENTS_PER_SEQ)
        all_mask = offs_all < act_num_segments
        segm_max_all = tl.load(
            segm_max_ptr + segm_base + offs_all, mask=all_mask, other=float("-inf")
        )
        overall_max = tl.max(segm_max_all)
        # a row with no visible key keeps sum 0, so its output stays 0, not NaN
        overall_max = tl.where(overall_max > float("-inf"), overall_max, 0.0)
        segm_expsum_all = tl.load(
            segm_expsum_ptr + segm_base + offs_all, mask=all_mask, other=0.0
        )
        overall_expsum = tl.sum(
            segm_expsum_all * tl.math.exp2(segm_max_all - overall_max)
        )

        offs_s = tl.arange(0, SEGMENT_BLOCK)
        acc_sum = tl.zeros([D_TILE], dtype=tl.float32)
        for s0 in range(0, act_num_segments, SEGMENT_BLOCK):
            segs = s0 + offs_s
            segm_mask = segs < act_num_segments
            weight = tl.math.exp2(
                tl.load(
                    segm_max_ptr + segm_base + segs,
                    mask=segm_mask,
                    other=float("-inf"),
                )
                - overall_max
            )
            segm_output = tl.load(
                segm_output_ptr
                + segm_output_base
                + segs[:, None] * V_HEAD_SIZE_PADDED
                + offs_vd[None, :],
                mask=segm_mask[:, None] & v_dim_mask[None, :],
                other=0.0,
            )
            acc_sum += tl.sum(segm_output * weight[:, None], axis=0)
    # safely divide by overall_expsum, returning 0.0 if overall_expsum is 0
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    if out_scale_ptr is not None:
        acc = acc * out_scale

    if output_ptr.type.element_ty.is_fp8():
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

    result = acc.to(output_ptr.type.element_ty)
    if gate_ptr is not None:
        gate = tl.sigmoid(gate.to(tl.float32)).to(gate.dtype).to(tl.float32)
        result = (result.to(tl.float32) * gate).to(output_ptr.type.element_ty)

    # write result
    output_offset = (
        out_row_idx * output_stride_0 + query_head_idx * output_stride_1 + offs_vd
    )
    tl.store(
        output_ptr + output_offset,
        result,
        mask=v_dim_mask,
    )


@triton.jit
def attention_output_gate_rows(
    out_ptr,  # [num_rows, width]
    x_ptr,  # [num_tokens, width] (row stride x_stride_0)
    gate_ptr,  # [num_tokens, width] (row stride gate_stride_0), or None
    rows_ptr,  # [num_rows] (out row r is token rows[r]), or None
    x_stride_0: tl.int64,
    gate_stride_0: tl.int64,
    out_stride_0: tl.int64,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The epilogue of reduce_segments for attention that ends without it (2d, or 3d
    with one segment): out[r] = x[rows[r]] * sigmoid(gate[rows[r]])."""
    out_row = tl.program_id(0)
    token = out_row.to(tl.int64)
    if rows_ptr is not None:
        token = tl.load(rows_ptr + out_row).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(x_ptr + token * x_stride_0 + cols, mask=mask)
    if gate_ptr is not None:
        gate = tl.load(gate_ptr + token * gate_stride_0 + cols, mask=mask)
        gate = tl.sigmoid(gate.to(tl.float32)).to(gate.dtype).to(tl.float32)
        x = (x.to(tl.float32) * gate).to(out_ptr.type.element_ty)
    tl.store(out_ptr + out_row.to(tl.int64) * out_stride_0 + cols, x, mask=mask)


@triton.jit
def _floor_div_pos(a, b: tl.constexpr):
    """`a // b` rounded toward minus infinity (torch's integer `//`) for b > 0.

    Triton's integer division truncates like C, which differs only for a < 0."""
    q = a // b
    return q - ((q * b != a) & (a < 0)).to(q.dtype)


@triton.jit
def unified_attention_3d_split_rebalance_kernel(
    seqused_k_ptr,  # [num_seqs]
    segm_tiles_ptr,  # [1] int32, out
    num_seqs,
    stride_seqused_k,
    num_kv_heads,
    TILE_SIZE: tl.constexpr,
    PROGRAMS: tl.constexpr,
    MIN_TILES: tl.constexpr,
    MAX_TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The gfx1250 split rebalance's tiles per segment, in one program.

    The same integer arithmetic as the torch expression it replaces, so the
    result is bitwise the same for every input:
      clamp(floor((sum_i floor((seqused_k[i] + TILE_SIZE - 1) / TILE_SIZE)
                   * num_kv_heads + PROGRAMS - 1) / PROGRAMS),
            MIN_TILES, MAX_TILES) as int32.
    The per-sequence tile count is in seqused_k's own dtype; the sum, the head
    product and the division by PROGRAMS are int64, as torch's integer `sum`
    promotes.
    """
    acc = tl.zeros([BLOCK], dtype=tl.int64)
    for start in range(0, num_seqs, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        s = tl.load(
            seqused_k_ptr + offs * stride_seqused_k, mask=offs < num_seqs, other=0
        )
        acc += _floor_div_pos(s + (TILE_SIZE - 1), TILE_SIZE).to(tl.int64)
    want = tl.sum(acc, axis=0) * num_kv_heads
    want = _floor_div_pos(want + (PROGRAMS - 1), PROGRAMS)
    want = tl.minimum(tl.maximum(want, MIN_TILES), MAX_TILES)
    tl.store(segm_tiles_ptr, want.to(tl.int32))
