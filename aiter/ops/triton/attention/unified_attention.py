# The kernels in this file are adapted from vLLM:
# https://github.com/vllm-project/vllm/blob/main/vllm/attention/ops/triton_unified_attention.py
import os
from typing import NamedTuple

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.dao_ai.utils import (
    get_arch,
)
from aiter.ops.triton._triton_kernels.attention.unified_attention import (
    attention_output_gate_rows,
    kernel_unified_attention,
    reduce_segments,
    unified_attention_3d_split_rebalance_kernel,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.common_utils import max_addressable_bytes
from aiter.ops.triton.utils.device_info import get_num_sms, get_num_xcds
from aiter.ops.triton.utils.types import e4m3_dtype
from aiter.ops.triton.utils.unified_attention_utils import (
    get_dtype_str,
    get_unified_attention_config,
)

# gfx1250
try:
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_3d import (
        _unified_attention_gluon_kernel_3d as _unified_attention_kernel_3d_gfx1250,
    )
except:  # noqa: E722
    _unified_attention_kernel_3d_gfx1250 = None
try:
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_2d import (
        _unified_attention_gluon_kernel_2d as _unified_attention_kernel_2d_gfx1250,
    )
except:  # noqa: E722
    _unified_attention_kernel_2d_gfx1250 = None
try:
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_decode_2h import (
        kernel_unified_attention_decode_2h_gluon as _decode_2h_kernel_gfx1250,
    )
except:  # noqa: E722
    _decode_2h_kernel_gfx1250 = None
try:
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_decode_2h_streamk import (
        kernel_unified_attention_decode_2h_streamk_gluon as _decode_2h_streamk_kernel_gfx1250,
    )
except:  # noqa: E722
    _decode_2h_streamk_kernel_gfx1250 = None
try:
    from aiter.ops.triton._gluon_kernels.gfx1250.attention import (
        unified_attention_reduce as _gfx1250_reduce,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.unified_attention_reduce import (
        reduce_segments_gluon as _reduce_segments_kernel_gfx1250,
    )

    _reduce_segments_split_rebalance_kernel_gfx1250 = (
        _gfx1250_reduce.reduce_segments_split_rebalance_gluon
    )
except:  # noqa: E722
    _reduce_segments_kernel_gfx1250 = None
    _reduce_segments_split_rebalance_kernel_gfx1250 = None

# gfx950
try:
    from aiter.ops.triton._gluon_kernels.gfx950.attention.unified_attention import (
        _unified_attention_gluon_kernel as _unified_attention_kernel_gfx950,
    )
except:  # noqa: E722
    _unified_attention_kernel_gfx950 = None

# Max NUM_SEGMENTS the gluon reduce holds in-thread; larger split counts fall back to the Triton reduce_segments.
_GLUON_REDUCE_MAX_SEGMENTS = 8
# gfx1250, short queries (speculative-decode verify, q_len = 1 + num_spec): the 3D
# split-KV kernel beats the 2D one while the batch has at most this many query rows
# (tokens * query heads) per CU; past that the 2D grid fills the GPU.
_GFX12_3D_MAX_SEQLEN_Q = 16
_GFX12_3D_MAX_QUERY_ROWS_PER_CU = 8
# Split rebalance for the gfx1250 gluon 3d kernel (decode and spec-decode verify),
# always on: every KV segment covers the same number of tiles, so a long sequence gets
# more segments instead of longer ones. Cutting every sequence into the same number of
# segments leaves, with mixed context lengths, the longest sequences' segments running
# long after the rest are done: Qwen3.5 (16 q / 2 kv heads, d 256, fp8, 4-token verify),
# 64 sequences of 4k-191k tokens: 5.5 TB/s, against 16.7 for 64 x 64k.
# The segment size is computed on the device each launch from the batch's total KV,
# for about _GFX12_UA_SPLIT_REBALANCE programs, clamped to
# [_GFX12_UA_SPLIT_REBALANCE_MIN_TILES, _GFX12_UA_SPLIT_REBALANCE_MAX_TILES] tiles, so
# it follows the live batch under a CUDA graph too. The grid covers
# _GFX12_UA_SPLIT_REBALANCE_MAX_KV_LEN tokens at the minimum segment size, since a graph
# keeps its capture's grid; spare segments exit at once.
_GFX12_UA_SPLIT_REBALANCE = 2048
_GFX12_UA_SPLIT_REBALANCE_MIN_TILES = 16
# A8K4V4PT (fp4pt V cache) takes half-size segments: its 3D loop issues more per KV tile (the per-token scale TDM
# load and wait, P * s, the fp4 V LDS loads), so at decode's low occupancy (one single-wave CTA per SIMD, a few
# hundred working CTAs) shortening each CTA's chain of tiles wins. Qwen3.5 16 / 2 heads, d 256, q 4, 4 x 60k tokens:
# MIN_TILES 8 vs 16 is 1.22x for fp4pt and 0.82x for A8K4V8 (2026-11-17), so every other format keeps 16.
_GFX12_UA_SPLIT_REBALANCE_MIN_TILES_FP4PT = 8
_GFX12_UA_SPLIT_REBALANCE_MAX_TILES = 256
_GFX12_UA_SPLIT_REBALANCE_MAX_KV_LEN = 262144
# The split rebalance reduce, always on for a split-rebalanced launch: the gfx1250
# decode / spec-decode reduce of the rebalance's 128-256 segments (wider than the
# in-wave gluon reduce takes) runs reduce_segments_split_rebalance_gluon instead of
# the Triton reduce_segments: one program per (query token, head), the sequence from
# the token without a search, only the live segments read, all loads (partials and
# maxima by TDM into LDS, statistics, output gate) in flight in one round trip.
# Qwen3.5 a8k4v8 (16 / 2 heads, d 256), reduce alone: c=1024 verify (340 tokens,
# 10k-150k-token contexts, 128-segment grid) 21 us in the Triton reduce -> 7.7 us
# with the loads one step ahead; one round trip then 3.0-6.0 -> 2.0-3.4 us under graph
# replay (verify and draft, 1-8 sequences of 15k-110k tokens).
# Not bitwise the Triton reduce (another fp32 summation order): ~0.005% of the bf16
# outputs one rounding step apart. SB segments a merge step (sets the summation
# order); CHUNK segments a pass loads (a multiple of SB), SPEC of them before the
# context length (a multiple of SB, <= CHUNK); NUM_WARPS when the value head size is a
# multiple of 32 * NUM_WARPS, else 1. The output is bitwise the same for every CHUNK,
# SPEC and NUM_WARPS.
_GFX12_UA_SPLIT_REBALANCE_REDUCE_SB = 8
_GFX12_UA_SPLIT_REBALANCE_REDUCE_CHUNK = 64
_GFX12_UA_SPLIT_REBALANCE_REDUCE_SPEC = 32
_GFX12_UA_SPLIT_REBALANCE_REDUCE_NUM_WARPS = 2

# attn_3d config keys that steer use_2d_kernel on gfx1250 rather than the launch:
# MAX_QUERY_ROWS_PER_CU overrides the short-query bound above, and
# PREFILL_MAX_2D_PRGMS / PREFILL_MIN_KV / PREFILL_MIN_KV_PER_PRGM opt an entry
# into the 3D split for prefill over a long cached prefix, and PREFILL_FILL_TIERS
# raises that cap for uneven batches when the caller passes attn_work (see
# use_2d_kernel).
_GFX12_ROUTING_KEYS = (
    "MAX_QUERY_ROWS_PER_CU",
    "PREFILL_MAX_2D_PRGMS",
    "PREFILL_MIN_KV",
    "PREFILL_MIN_KV_PER_PRGM",
    "PREFILL_FILL_TIERS",
    "PREFILL_REF_BLOCK_M",
)
# gfx1250: the output gate inside the 2d kernel's epilogue (its gate tile TDM-loaded
# before the attention loop) from this longest context on; below it, and with
# AITER_UA2D_FUSED_EPILOGUE=0, the gate is the separate attention_output_gate_rows
# launch after the 2d kernel. Short prefills (478-8192 new tokens, no prefix) measured
# 2-6 us slower with the gate in the epilogue than with the separate launch.
_UA2D_FUSED_EPILOGUE = os.environ.get("AITER_UA2D_FUSED_EPILOGUE", "1") == "1"
_UA2D_FUSED_EPILOGUE_MIN_KV = int(
    os.environ.get("AITER_UA2D_FUSED_EPILOGUE_MIN_KV", "16384")
)


DEVICE_ARCH = arch_info.get_arch()
IS_DEVICE_ARCH_GFX12 = DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
WARP_SIZE = 32 if IS_DEVICE_ARCH_GFX12 else 64

_GLUON_SUPPORTED_ARCHS = ("gfx1250", "gfx1250-strict", "gfx950")

# A8K4V4PT: fp8 Q, NVFP4 K (as A8K4V8) and an "fp4pt" V, selected by passing the V cache as
# torch.float4_e2m1fn_x2 (never by a plain uint8 V, which means NVFP4 V). A V page row (one
# block and KV head) is [block_size * head_size / 2 B e2m1, shuffled exactly as NVFP4 V |
# block_size fp32 scales, one per token], viewed as [num_blocks, num_kv_heads, block_size,
# head_size // 2 + 4]: the value of token t, dim d is e2m1[t, d] * scale[t] (* v_descale).
# gfx1250 Gluon kernels only, 128-token pages: the 3D kernel for decode / spec-decode verify and
# for prefill over a long cached prefix (the attn_3d PREFILL_MAX_2D_PRGMS route), the 2D kernel
# for the rest of prefill (loop variants 0 / 1 / 2, tiles of one or two pages, the fused output
# gate). No sliding window.
FP4PT_V_DTYPE = torch.float4_e2m1fn_x2
_FP4PT_BLOCK_SIZE = 128
# The fp4pt PV (2D and 3D kernels alike): the per-token scales fold into P, and P * s in fp8 (one e8m0
# power of two per tile keeps it in range) x the e2m1 V runs as one scaled WMMA, with no V upcast:
# 1.11-1.39x A8K4V8's decode speed at the Qwen shapes; its P is fp8, as A8K4V8's.


def _is_fp4pt_v(dtype) -> bool:
    return dtype == FP4PT_V_DTYPE


# LDS the gfx950 KV double buffer may occupy; a wider tile falls back to one buffer.
_GFX950_LDS_BUDGET = 160 * 1024

# The longest KV length the config lookup sees in deterministic mode, in place of
# the batch's: the long-context configs.
_DETERMINISTIC_MAX_SEQLEN_K = 2048
# Archs where deterministic decode (max_seqlen_q == 1) was run and verified (gfx950:
# the Gluon decode grid; gfx942: the Triton kernels). gfx1250's 3D path has not run yet.
_DETERMINISTIC_DECODE_ARCHS = ("gfx950", "gfx942")
# Archs where deterministic prefill (max_seqlen_q > 1) was run and verified, with bf16.
# It uses one config for every batch, the attn_2d_deterministic table.
_DETERMINISTIC_PREFILL_ARCHS = ("gfx950", "gfx942")
# Per-arch largest head size verified for deterministic prefill; no entry means no
# limit. On gfx942 the attn_2d_deterministic `any` row spills heavily above 128 and
# exceeds the 64 KiB LDS above 256. Compared with max(head_size, head_size_v), the
# config lookup's D axis.
_DETERMINISTIC_PREFILL_MAX_HEAD_SIZE = {"gfx942": 128}


def _deterministic_unsupported(
    *,
    prefill: bool,
    q_dtype=None,
    kv_dtypes=(),
    shuffled_kv_cache: bool = False,
    backend: str | None = None,
    bidirectional_query_block: bool = False,
    position_biases: bool = False,
    head_size: int | None = None,
) -> list[str]:
    """What unified_attention(deterministic=True) cannot run for these arguments.
    An empty list means it can. A dtype or head_size left at None is not checked."""
    archs = _DETERMINISTIC_PREFILL_ARCHS if prefill else _DETERMINISTIC_DECODE_ARCHS
    kind = "prefill (max_seqlen_q > 1)" if prefill else "decode (max_seqlen_q == 1)"
    unsupported = []
    if DEVICE_ARCH not in archs:
        unsupported.append(
            f"{kind} on {DEVICE_ARCH} (verified on {', '.join(archs)} only)"
        )
    if backend is not None and backend.lower() == "gluon" and not _is_gluon_available():
        unsupported.append(
            f"the gluon backend on {DEVICE_ARCH} "
            f"(Gluon runs on {', '.join(_GLUON_SUPPORTED_ARCHS)} only)"
        )
    if not prefill:
        return unsupported
    if backend is not None and backend.lower() != "triton":
        # The Gluon prefill kernels' results follow a row's place in its query
        # block, which follows the batch.
        unsupported.append(f"prefill on the {backend} backend (Triton backend only)")
    max_head_size = _DETERMINISTIC_PREFILL_MAX_HEAD_SIZE.get(DEVICE_ARCH)
    if max_head_size is not None:
        if head_size is None:
            unsupported.append(
                f"prefill with an unknown head size on {DEVICE_ARCH} "
                f"(verified up to {max_head_size})"
            )
        elif head_size > max_head_size:
            unsupported.append(
                f"prefill with head size {head_size} on {DEVICE_ARCH} "
                f"(verified up to {max_head_size})"
            )
    if bidirectional_query_block:
        unsupported.append("prefill with bidirectional_query_block")
    if position_biases:
        # their score terms follow where the prompt was split
        unsupported.append("prefill with alibi_slopes and qq_bias")
    dtypes_ = [d for d in (q_dtype, *kv_dtypes) if d is not None]
    if any(d != torch.bfloat16 for d in dtypes_):
        unsupported.append(f"prefill with dtypes {dtypes_} (bf16 only)")
    if shuffled_kv_cache:
        unsupported.append("prefill with a shuffled KV cache (bf16 unshuffled only)")
    return unsupported


def unified_attention_deterministic_supported(
    prefill: bool = False,
    *,
    q_dtype=None,
    kv_cache_dtype=None,
    v_cache_dtype=None,
    shuffled_kv_cache: bool = False,
    backend: str | None = None,
    bidirectional_query_block: bool = False,
    use_alibi_slopes: bool = False,
    use_qq_bias: bool = False,
    head_size: int | None = None,
    head_size_v: int | None = None,
) -> bool:
    """Whether unified_attention(deterministic=True) runs these calls on this device:
    decode batches (max_seqlen_q == 1), or with prefill=True also prefill batches.
    Decode runs on gfx942 and gfx950. Prefill runs on gfx950, and on gfx942 with
    head_size <= 128 (head_size is the larger of the q/k and v head sizes; gfx942
    prefill requires it, and a missing head_size counts as unsupported there).
    head_size_v is the head size of v. The limit applies to the larger of head_size
    and head_size_v, whichever of the two are given.
    Prefill also requires bf16 and the Triton backend.
    The arguments that are given are checked as unified_attention checks them.
    use_alibi_slopes and use_qq_bias tell if the calls pass alibi_slopes and
    qq_bias, as in the kernel config.

    Each path is batch-invariant on its own. A batch with max_seqlen_q > 1 runs every
    row, also a one-token row, on the prefill schedule, so that row's bits equal its
    bits in other prefill batches, not in a decode-only batch.
    """
    given = [h for h in (head_size, head_size_v) if h is not None]
    return not _deterministic_unsupported(
        prefill=prefill,
        q_dtype=q_dtype,
        kv_dtypes=(kv_cache_dtype, v_cache_dtype),
        shuffled_kv_cache=shuffled_kv_cache,
        backend=backend,
        bidirectional_query_block=bidirectional_query_block,
        position_biases=use_alibi_slopes or use_qq_bias,
        head_size=max(given) if given else None,
    )


def _is_gluon_available():
    return any(supported in DEVICE_ARCH for supported in _GLUON_SUPPORTED_ARCHS)


def _split_launch_config(config):
    # NUM_SEGMENTS inherits the caller's max_seqlen_k type when the context
    # length bounds the split, so a numpy max_seqlen_k makes it a numpy scalar.
    # Gluon constexpr arguments must be native Python scalars; numpy ones fail
    # during TTIR lowering once a runtime shape selects the 3D path.
    return int(config["NUM_SEGMENTS"]), int(config["TILE_SIZE"])


class _UAParams(NamedTuple):
    # tensors
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    out: torch.Tensor
    cu_seqlens_q: torch.Tensor  # [num_seqs + 1], kernels' query_start_len_ptr
    seqused_k: torch.Tensor  # [num_seqs], kernels' seq_lens_ptr
    block_table: torch.Tensor  # [num_seqs, max_num_blocks_per_seq]

    # scalars
    softmax_scale: float
    softcap: float
    causal: bool
    sliding_window: int  # kernels' SLIDING_WINDOW, i.e. 1 + window_size[0]
    max_seqlen_q: int
    max_seqlen_k: int

    # shapes
    num_tokens: int  # q.shape[0]: queries summed over all seqs
    num_query_heads: int
    num_kv_heads: int
    num_queries_per_kv: int
    head_size: int  # logical, i.e. already doubled for fp4-packed q
    head_size_v: int  # v's head size, which may differ from q/k's
    num_seqs: int
    total_num_q_blocks: int  # query-block upper bound at the default BLOCK_Q
    num_2d_prgms: int  # total_num_q_blocks * num_kv_heads

    # kv cache layout
    num_blocks: int
    block_size: int  # kv page size, kernels' BLOCK_SIZE
    k_width: int
    scale_k_width: int
    block_scales_size: int  # elements sharing one quantization scale

    # dtypes and modes
    q_dtype: torch.dtype
    kv_cache_dtype: torch.dtype  # the K cache's
    # the V cache's; differs from kv_cache_dtype only for A8K4V8 (NVFP4 K, fp8 V)
    v_cache_dtype: torch.dtype
    all_decode: bool  # max_seqlen_q == 1
    # equal_seqlen_q and not all_decode: speculative-decode verify, every seq
    # holds max_seqlen_q queries
    spec_decode: bool
    shuffled_kv_cache: bool
    use_alibi_slopes: bool  # alibi_slopes is not None
    use_qq_bias: bool  # qq_bias is not None
    bidirectional_query_block: bool

    # device
    num_sms: int  # CU count; occupancy targets are derived from it
    target_num_prgms: int  # num_sms * 4: the target the heuristics aim at

    # optional inputs
    # sum over seqs of new tokens x mean attended context (causal query-key pairs),
    # from the caller's host-side lengths; 0 when not given
    attn_work: int = 0
    sinks: torch.Tensor | None = None
    alibi_slopes: torch.Tensor | None = None
    qq_bias: torch.Tensor | None = None
    q_scales: torch.Tensor | None = None  # fp4 per-block query scales
    q_descale: torch.Tensor | None = None
    k_descale: torch.Tensor | None = None
    v_descale: torch.Tensor | None = None
    output_scale: torch.Tensor | None = None
    skip_reduce: bool = False
    # NVFP4 KV cache only: PV as an FP8 WMMA (P and the upcast V in e4m3) instead of BF16
    force_fp8_pv_on_fp4_kv_cache: bool = False
    deterministic: bool = (
        False  # batch-invariant decode and prefill, see unified_attention
    )


# The kv_split keys that the length-aware split reads.
# compute_segment_params derives SPLIT_NUM_SEGMENTS from SPLIT_SEGMENTS_PER_CU.
_LENGTH_AWARE_KV_SPLIT_KEYS = (
    "SPLIT_PROGRAMS_PER_CU",
    "SPLIT_NUM_SEGMENTS",
    "SPLIT_DECODE_UNIFORM_MAX_KV",
    "SPLIT_DECODE_NUM_WARPS",
    "SPLIT_DECODE_REDUCE_WARPS",
    "SPLIT_DECODE_PIPELINE_MAX_SEGMENTS",
    "SPLIT_DECODE_NUM_STAGES",
    "SPLIT_SEQ_BLOCK_MIN",
    "SPLIT_SEQ_BLOCK_MAX",
)


class _LengthAwareSplit(NamedTuple):
    split_budget: int  # segments per KV head the batch shares
    num_segments: int  # NUM_SEGMENTS: the cap on one sequence's segments
    seq_block: int  # SEQ_BLOCK: seq_lens read per step
    decode_segments: int
    decode_threshold: int
    decode_widths: torch.Tensor | None
    # the entries _length_aware_split read; the 3D and reduce launches use them
    attn_3d_config: dict
    reduce_config: dict


def _supports_split_config(config, params: _UAParams) -> bool:
    """The config dtype tag includes fp16 and the size key uses the wider head."""
    return (
        all(key in config for key in _LENGTH_AWARE_KV_SPLIT_KEYS)
        and params.q_dtype == torch.bfloat16
        and params.kv_cache_dtype == params.v_cache_dtype == e4m3_dtype
        and params.head_size == params.head_size_v == 64
        and params.sliding_window <= 0
        and not params.skip_reduce
        and not params.bidirectional_query_block
        and not params.deterministic
        and (not params.all_decode or params.num_tokens == params.num_seqs)
    )


def _length_aware_split(config, params: _UAParams) -> _LengthAwareSplit | None:
    """Return the length-aware KV split for this call, or None for the uniform split.

    Decode shares a fixed grid within small request groups, and verify shares
    a flat grid across the batch.
    """
    per_cu = config["SPLIT_PROGRAMS_PER_CU"]
    num_segments = config["SPLIT_NUM_SEGMENTS"]
    if num_segments == 1:
        return None
    max_seqlen_k = int(params.max_seqlen_k)
    uniform_max = config["SPLIT_DECODE_UNIFORM_MAX_KV"]
    decode_segments = int(config["NUM_SEGMENTS"]) if params.all_decode else 0
    if params.all_decode:
        kv_bound = min(max_seqlen_k, params.block_table.shape[1] * params.block_size)
        if (
            params.num_seqs == 1
            or decode_segments < 2
            or num_segments <= decode_segments
            or kv_bound <= uniform_max
            or params.attn_work == params.num_seqs * kv_bound
            or 0 < params.attn_work <= uniform_max
        ):
            return None
    attn_3d_config = get_unified_attention_config("attn_3d", params, backend="triton")
    if "SPLIT_RUNS_PER_XCD" not in attn_3d_config:
        return None
    block_q = _attn_3d_block_m(attn_3d_config, params) // params.num_queries_per_kv
    if not params.all_decode and params.max_seqlen_q > block_q:
        return None
    reduce_config = get_unified_attention_config("reduce", params, backend="triton")
    if "SPLIT_SEGMENT_BLOCK_MIN" not in reduce_config:
        return None
    budget = max(1, params.num_sms * per_cu // params.num_kv_heads)
    # the kernels round sum(seq_len) up by budget and seq_len up by its segments'
    # tiles in int32 (a shuffled tile is the page), and pack the sequences before
    # an item in 15 bits and the items before it in 16
    tile = max(config["TILE_SIZE"], params.block_size)
    if params.num_seqs * max_seqlen_k + budget + num_segments * tile >= 2**31:
        return None
    if budget + params.num_seqs >= 2**16 or params.num_seqs >= 2**15:
        return None
    seq_block = 0
    decode_widths = None
    if params.all_decode:
        decode_widths = torch.empty(
            params.num_seqs, dtype=torch.int32, device=params.q.device
        )
        reduce_config["num_warps"] = config["SPLIT_DECODE_REDUCE_WARPS"]
    else:
        seq_block = min(
            config["SPLIT_SEQ_BLOCK_MAX"],
            max(config["SPLIT_SEQ_BLOCK_MIN"], triton.next_power_of_2(params.num_seqs)),
        )
    return _LengthAwareSplit(
        budget,
        int(num_segments),
        seq_block,
        decode_segments,
        uniform_max,
        decode_widths,
        attn_3d_config,
        reduce_config,
    )


def _attn_3d_block_m(config, params: _UAParams) -> int:
    """BLOCK_M of the Triton 3D kernel: the tuned one, or one KV head's queries."""
    return max(config["BLOCK_M"], triton.next_power_of_2(params.num_queries_per_kv))


def gfx950_gluon_supported(
    *,
    q_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
    head_size: int,
    block_size: int,
    head_size_v: int | None = None,
    shuffled_kv_cache: bool = False,
    k_width: int | None = None,
    softcap: float = 0.0,
    use_alibi_slopes: bool = False,
    use_qq_bias: bool = False,
) -> bool:
    """Return True if `unified_attention` runs these arguments on the gfx950 Gluon kernel.

    Args:
        q_dtype (torch.dtype): Dtype of q.
        kv_cache_dtype (torch.dtype): Dtype of the K cache.
        head_size (int): Head size of q and k. Double it for an fp4-packed q.
        block_size (int): Page size of the KV cache.
        head_size_v (int | None): Head size of v. Default: head_size.
        shuffled_kv_cache (bool): True if the KV cache uses the shuffled layout.
        k_width (int | None): Last dimension of the shuffled K cache. Required if
            shuffled_kv_cache is True.
        softcap (float): Softcap of the call. The Gluon kernel supports only 0.
        use_alibi_slopes (bool): True if the call gives alibi_slopes.
        use_qq_bias (bool): True if the call gives qq_bias.

    Returns:
        bool: True if the gfx950 Gluon kernel supports the call.
    """
    if head_size_v is None:
        head_size_v = head_size
    if shuffled_kv_cache:
        if k_width is None:
            raise ValueError("gfx950_gluon_supported: shuffled_kv_cache needs k_width")
        if block_size & (block_size - 1) or block_size < k_width:
            return False

    return (
        DEVICE_ARCH == "gfx950"
        and _unified_attention_kernel_gfx950 is not None
        # softcap hits an AMDGPU backend assert (GCNRewritePartialRegUses) on Triton 3.8
        and not softcap
        and not use_qq_bias
        and not use_alibi_slopes
        and head_size <= 256
        and triton.next_power_of_2(head_size) == head_size
        and head_size_v == head_size
        and q_dtype in (e4m3_dtype, torch.bfloat16)
        and q_dtype == kv_cache_dtype
    )


def _gfx1250_2d_gluon_supported(
    *,
    q_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
    v_cache_dtype: torch.dtype,
    head_size: int,
    head_size_v: int,
    block_size: int,
    shuffled_kv_cache: bool,
    softcap: float,
    use_alibi_slopes: bool,
    use_qq_bias: bool,
    num_queries_per_kv: int,
) -> bool:
    """GFX1250 2D Gluon supported configs."""
    return (
        _unified_attention_kernel_2d_gfx1250 is not None
        # the kernel's Q load and output store tiles are num_queries_per_kv * head_size
        # wide, and shared memory and TDM shapes must be powers of 2
        and triton.next_power_of_2(num_queries_per_kv) == num_queries_per_kv
        and not softcap
        and not use_qq_bias
        and not use_alibi_slopes
        and (
            q_dtype == kv_cache_dtype
            # NVFP4 KV: fp8 Q (A8W4) or NVFP4 Q (A4W4), shuffled 128-token pages
            or (kv_cache_dtype == torch.uint8 and q_dtype.itemsize == 1)
        )
        and (
            kv_cache_dtype != torch.uint8
            or (
                shuffled_kv_cache
                and (
                    block_size == 128
                    # A8K4V8 (fp8 V) also runs 64-token pages
                    or (block_size == 64 and v_cache_dtype != torch.uint8)
                )
            )
        )
        and head_size_v == head_size
    )


def _gfx1250_3d_gluon_supported(
    *,
    q_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
    v_cache_dtype: torch.dtype,
    block_size: int,
    shuffled_kv_cache: bool,
    use_qq_bias: bool,
) -> bool:
    """GFX1250 3D Gluon supported configs."""
    return (
        _unified_attention_kernel_3d_gfx1250 is not None
        and shuffled_kv_cache
        # the kernel's qq_bias path does not compile (it indexes the 2D key offsets as 1D)
        and not use_qq_bias
        # NVFP4 KV: fp8 Q (A8W4, A8K4V8) or NVFP4 Q (A4W4)
        and (kv_cache_dtype != torch.uint8 or q_dtype.itemsize == 1)
        # NVFP4 V: the V scales layout is hardcoded for 128-token pages, smaller pages
        # abort the compile ("Invalid basis")
        and (v_cache_dtype != torch.uint8 or block_size == 128)
    )


def unified_attention_gluon_supported(
    *,
    q_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
    head_size: int,
    block_size: int,
    head_size_v: int | None = None,
    shuffled_kv_cache: bool = False,
    k_width: int | None = None,
    softcap: float = 0.0,
    use_alibi_slopes: bool = False,
    use_qq_bias: bool = False,
    v_cache_dtype: torch.dtype | None = None,
    all_decode: bool = False,
    sliding_window: bool = False,
    num_queries_per_kv: int = 1,
) -> bool:
    """Return True if `unified_attention` runs these arguments on a Gluon kernel on this device.

    Args:
        q_dtype (torch.dtype): Dtype of q.
        kv_cache_dtype (torch.dtype): Dtype of the K cache.
        head_size (int): Head size of q and k. Double it for an fp4-packed q.
        block_size (int): Page size of the KV cache.
        head_size_v (int | None): Head size of v. Default: head_size.
        shuffled_kv_cache (bool): True if the KV cache uses the shuffled layout.
        k_width (int | None): Last dimension of the shuffled K cache. Required if
            shuffled_kv_cache is True.
        softcap (float): Softcap of the call.
        use_alibi_slopes (bool): True if the call gives alibi_slopes.
        use_qq_bias (bool): True if the call gives qq_bias.
        v_cache_dtype (torch.dtype | None): Dtype of the V cache. Default: kv_cache_dtype.
        all_decode (bool): True if every sequence of the call has one query
            (max_seqlen_q == 1). Read on gfx1250 only.
        sliding_window (bool): True if the call gives a sliding window
            (window_size[0] >= 0). Read on gfx1250 only.
        num_queries_per_kv (int): Query heads per KV head. The gfx1250 2D kernel needs
            a power of 2; pass it for models where it may not be. Read on gfx1250 only.

    Returns:
        bool: On gfx950, True if its Gluon kernel supports the call. On gfx1250, where
            the 2D and the 3D kernel have separate gates, the gate of the kernel the
            call routes to: the 2D one if sliding_window, else the 3D one if
            all_decode, else both, since the batch decides between them. False on
            other architectures.

    Note:
        On gfx1250 the answer is conservative, not exact: `unified_attention` picks
        the 2D or the 3D kernel from the batch, which this function does not see.
        True means the call runs on a Gluon kernel; False does not mean it cannot.
    """
    if IS_DEVICE_ARCH_GFX12:
        if head_size_v is None:
            head_size_v = head_size
        if v_cache_dtype is None:
            v_cache_dtype = kv_cache_dtype
        gluon_2d = _gfx1250_2d_gluon_supported(
            q_dtype=q_dtype,
            kv_cache_dtype=kv_cache_dtype,
            v_cache_dtype=v_cache_dtype,
            head_size=head_size,
            head_size_v=head_size_v,
            block_size=block_size,
            shuffled_kv_cache=shuffled_kv_cache,
            softcap=softcap,
            use_alibi_slopes=use_alibi_slopes,
            use_qq_bias=use_qq_bias,
            num_queries_per_kv=num_queries_per_kv,
        )
        gluon_3d = _gfx1250_3d_gluon_supported(
            q_dtype=q_dtype,
            kv_cache_dtype=kv_cache_dtype,
            v_cache_dtype=v_cache_dtype,
            block_size=block_size,
            shuffled_kv_cache=shuffled_kv_cache,
            use_qq_bias=use_qq_bias,
        )
        # use_2d_kernel's order
        if sliding_window:
            return gluon_2d
        if all_decode:
            return gluon_3d
        return gluon_2d and gluon_3d
    if DEVICE_ARCH == "gfx950":
        return gfx950_gluon_supported(
            q_dtype=q_dtype,
            kv_cache_dtype=kv_cache_dtype,
            head_size=head_size,
            block_size=block_size,
            head_size_v=head_size_v,
            shuffled_kv_cache=shuffled_kv_cache,
            k_width=k_width,
            softcap=softcap,
            use_alibi_slopes=use_alibi_slopes,
            use_qq_bias=use_qq_bias,
        )
    return False


def _gfx950_gluon_supported(params: _UAParams):
    """GFX950 Gluon supported configs."""
    return gfx950_gluon_supported(
        q_dtype=params.q_dtype,
        kv_cache_dtype=params.kv_cache_dtype,
        head_size=params.head_size,
        block_size=params.block_size,
        head_size_v=params.head_size_v,
        shuffled_kv_cache=params.shuffled_kv_cache,
        k_width=params.k_width,
        softcap=params.softcap,
        use_alibi_slopes=params.use_alibi_slopes,
        use_qq_bias=params.use_qq_bias,
    )


def _gfx950_split_params(params: _UAParams):
    """Size the split by the gluon grid when a sequence spans several query blocks."""
    q_rows = params.max_seqlen_q * params.num_queries_per_kv
    if params.all_decode or (q_rows <= 128 and params.sliding_window <= 0):
        return params
    config = get_unified_attention_config("attn_3d", params, backend="gluon")
    block_m = max(config["BLOCK_M"], triton.next_power_of_2(params.num_queries_per_kv))
    if q_rows <= 128:
        block_m = max(block_m, triton.next_power_of_2(q_rows))
    block_q = block_m // params.num_queries_per_kv
    num_q_blocks = params.num_tokens // block_q + params.num_seqs
    return params._replace(num_2d_prgms=num_q_blocks * params.num_kv_heads)


_SW_SPLIT_MAX_Q = 16


def _gfx12_split_rebalance_min_tiles(v_cache_dtype) -> int:
    """The split rebalance's minimum tiles per segment for a V cache dtype."""
    if _is_fp4pt_v(v_cache_dtype):
        return _GFX12_UA_SPLIT_REBALANCE_MIN_TILES_FP4PT
    return _GFX12_UA_SPLIT_REBALANCE_MIN_TILES


def _gfx12_split_rebalance_tiles(
    seqused_k: torch.Tensor,
    num_kv_heads: int,
    tile_size: int,
    min_tiles: int = _GFX12_UA_SPLIT_REBALANCE_MIN_TILES,
    programs: int = _GFX12_UA_SPLIT_REBALANCE,
    max_tiles: int = _GFX12_UA_SPLIT_REBALANCE_MAX_TILES,
) -> torch.Tensor:
    """The split rebalance's tiles per segment, [1] int32, in one single-program
    Triton launch (unified_attention_3d_split_rebalance_kernel):
      clamp(ceil(sum_i ceil(seqused_k[i] / tile_size) * num_kv_heads / programs),
            min_tiles, max_tiles).

    No host read of device data and a fixed grid, so it captures into a CUDA graph
    and recomputes from the live seqused_k on replay.
    """
    assert seqused_k.dim() == 1, "seqused_k must be 1-D [num_seqs]"
    segm_tiles = torch.empty(1, dtype=torch.int32, device=seqused_k.device)
    num_seqs = seqused_k.shape[0]
    unified_attention_3d_split_rebalance_kernel[(1,)](
        seqused_k,
        segm_tiles,
        num_seqs,
        seqused_k.stride(0),
        num_kv_heads,
        TILE_SIZE=tile_size,
        PROGRAMS=programs,
        MIN_TILES=min_tiles,
        MAX_TILES=max_tiles,
        BLOCK=min(1024, max(64, triton.next_power_of_2(num_seqs))),
        num_warps=4,
    )
    return segm_tiles


def _gfx12_split_rebalance(params: _UAParams, tile_size: int):
    """The split rebalance's grid width (NUM_SEGMENTS) and its tiles per segment.

    Tiles per segment is a device tensor: the batch's KV tiles over every KV head,
    over _GFX12_UA_SPLIT_REBALANCE, clamped to [MIN_TILES, MAX_TILES], from one
    Triton program, so a CUDA graph recomputes it from the live context lengths on
    replay. MIN_TILES, and so the grid width, depend on the V cache's dtype
    (_gfx12_split_rebalance_min_tiles).
    """
    min_tiles = _gfx12_split_rebalance_min_tiles(params.v_cache_dtype)
    segm_tiles = _gfx12_split_rebalance_tiles(
        params.seqused_k, params.num_kv_heads, tile_size, min_tiles
    )
    kv_cover = max(int(params.max_seqlen_k), _GFX12_UA_SPLIT_REBALANCE_MAX_KV_LEN)
    num_segments = triton.next_power_of_2(triton.cdiv(kv_cover, min_tiles * tile_size))
    return num_segments, segm_tiles


def _gfx950_split_grid(params: _UAParams):
    """Decode, and batches too small to fill the GPU, take the split grid."""
    if params.all_decode:
        return True
    # the split carves only the window, so a full table splits like a trimmed one
    if params.sliding_window > 0 and not (
        params.max_seqlen_q <= _SW_SPLIT_MAX_Q
        and params.max_seqlen_q * params.num_queries_per_kv <= 128
    ):
        return False
    # unsplit, the 2d grid is faster
    config = get_unified_attention_config(
        "kv_split", _gfx950_split_params(params), backend="gluon"
    )
    return config["NUM_SEGMENTS"] > 1


def _gfx12_2d_prgms(params: _UAParams, block_m: int | None = None):
    """Programs the gfx1250 2D kernel would launch (KV heads x query blocks), and
    the queries a block covers; at the attn_2d entry's BLOCK_M unless given."""
    if block_m is None:
        config = get_unified_attention_config("attn_2d", params, backend="gluon")
        block_m = config["BLOCK_M"]
    block_m = max(block_m, triton.next_power_of_2(params.num_queries_per_kv))
    block_q = block_m // params.num_queries_per_kv
    prgms = params.num_kv_heads * (params.num_tokens // block_q + params.num_seqs)
    return prgms, block_q


def _gfx12_prefill_fill(params: _UAParams, prgms: int, block_q: int):
    """Share of a 2D prefill launch's time that is real work: the caller's
    attn_work over (programs x the longest walk, one block over the longest
    context). Near 1 the grid is evenly loaded; low when a long-context seq adds
    a few tokens next to a big chunk over a short context. None without the hint."""
    if params.attn_work <= 0:
        return None
    return (params.attn_work * params.num_kv_heads) / (
        prgms * block_q * params.max_seqlen_k
    )


def use_2d_kernel(params: _UAParams, backend: str = "triton"):
    # if IS_DEVICE_ARCH_GFX12, use 3D for decode, and for short (spec-decode verify)
    # queries while their rows are too few to fill the 2D grid; 2D otherwise, unless
    # the attn_3d entry opts prefill over a long cached prefix into the 3D split.
    if IS_DEVICE_ARCH_GFX12:
        if params.sliding_window > 0:
            return True
        if params.all_decode:
            return False
        if params.max_seqlen_q <= _GFX12_3D_MAX_SEQLEN_Q and is_3d_gluon_available(
            params, backend
        ):
            # the split rebalance keeps the 3d grid full at any batch, where 2d runs
            # one program per sequence over its whole context
            return False
        route = get_unified_attention_config("attn_3d", params, backend="gluon")
        if params.max_seqlen_q <= _GFX12_3D_MAX_SEQLEN_Q:
            rows_cap = route.get(
                "MAX_QUERY_ROWS_PER_CU", _GFX12_3D_MAX_QUERY_ROWS_PER_CU
            )
            return (
                params.num_tokens * params.num_query_heads > rows_cap * params.num_sms
            )
        # With few KV heads (TP) a prefill chunk can launch too few 2D programs to
        # fill the GPU, each streaming the whole prefix; the 3D kernel splits the
        # KV range instead. It pays while each of those programs has a long run of
        # keys to split, i.e. the prefix dominates the chunk.
        max_prgms = route.get("PREFILL_MAX_2D_PRGMS", 0)
        if max_prgms == 0:
            return True
        prgms, block_q = _gfx12_2d_prgms(params, route.get("PREFILL_REF_BLOCK_M"))
        # A 2D call lasts as long as its longest program, one block walking the
        # longest context. With the caller's work hint, fill = work / (programs x
        # that walk) says how much of the grid's time is real work: a long-context
        # seq adding a few tokens next to a big chunk over a short context leaves
        # most programs idle, and the 3D split pays above the plain program cap.
        fill = _gfx12_prefill_fill(params, prgms, block_q)
        if fill is not None:
            for max_fill, tier_prgms in route.get("PREFILL_FILL_TIERS", ()):
                if fill < max_fill:
                    max_prgms = max(max_prgms, tier_prgms)
        min_kv = max(
            route.get("PREFILL_MIN_KV", 0),
            route.get("PREFILL_MIN_KV_PER_PRGM", 0) * prgms,
        )
        return prgms >= max_prgms or params.max_seqlen_k < min_kv

    # The gfx950 Gluon kernel is one kernel with a decode and a prefill grid,
    # and it owns its KV split, so decode and split batches take the 3d path
    # (a single segment simply drops the split axis) and the rest the 2d one.
    if backend == "gluon" and _gfx950_gluon_supported(params):
        return not _gfx950_split_grid(params)

    # A wide (latent) head over a window with a handful of 2D programs, e.g. the
    # Kimi DFlash2 draft's one 576-wide head at batch <= 8: each program walks
    # its whole window alone, so the split grid wins. Off unless the env sets
    # the program bound (64 for Kimi DFlash2 at TP8).
    wide_split_max = int(os.environ.get("AITER_UA_WIDE_SPLIT_MAX_PRGMS", "0"))
    if (
        wide_split_max
        and params.head_size >= 512
        and params.sliding_window > 0
        and params.max_seqlen_q <= _SW_SPLIT_MAX_Q
        and params.max_seqlen_q * params.num_queries_per_kv <= 128
        and params.num_2d_prgms <= wide_split_max
    ):
        return False
    if params.head_size >= 512 and not get_arch().is_rdna and not params.all_decode:
        return True

    route = get_unified_attention_config("kv_split", params, backend=backend)
    max_seqlen_k_2d = route.get("USE_2D_MAX_SEQLEN_K", 512)
    gate_div = route.get("USE_2D_PRGM_GATE_DIV", 1)
    # USE_2D_PRGM_GATE_MUL raises the gate where 3D stays faster on a full 2D grid:
    # a verify whose 2D blocks hold one query each reads its context once per query.
    gate_mul = route.get("USE_2D_PRGM_GATE_MUL", 1)
    gate = params.target_num_prgms * gate_mul // gate_div
    if DEVICE_ARCH == "gfx1100" and "USE_2D_PRGM_GATE_DIV" not in route:
        # On gfx1100 the 3D split-KV kernel only pays off while the 2D launch
        # is too small to fill the machine; past that the extra segment traffic
        # and the reduce pass cost more than the added parallelism. The
        # measured crossover is cu_count / 4, and target_num_prgms is
        # cu_count * 4, hence the // 16.
        gate = params.target_num_prgms // 16

    # A window call over short query blocks (decode, spec-decode verify, a
    # drafted block) splits as the gfx950 Gluon path does: the 3D kernel carves
    # only the window's tiles, where the 2D grid walks each window in a single
    # program per (query block, KV head).
    window_split = (
        params.max_seqlen_q <= _SW_SPLIT_MAX_Q
        and params.max_seqlen_q * params.num_queries_per_kv <= 128
    )
    return (
        (params.sliding_window > 0 and not window_split)
        or (params.max_seqlen_k <= max_seqlen_k_2d)
        or (params.num_2d_prgms > gate)
    )


def _deterministic_use_2d(params: _UAParams, backend: str):
    # The gluon 3d kernel run unsplit (gfx950's decode grid), else the 2d kernel:
    # chosen by arch, shapes and dtypes only, and neither splits the KV range.
    return not is_3d_gluon_available(params, backend)


def unified_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    q_scales=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    # Optional tensor for sinks
    sinks=None,
    shuffled_kv_cache: bool = False,
    skip_reduce: bool = False,
    # every seq has the same query length (max_seqlen_q), e.g. speculative-decode
    # verify; lets the kernels locate a query block without searching cu_seqlens_q
    equal_seqlen_q: bool = False,
    # optional: the batch's causal query-key pairs, sum_i q_i * (k_i - q_i / 2) over
    # its seqs, computed by the caller on the host. Lets the gfx1250 router see how
    # evenly a prefill's work spreads over the 2D grid; never read on the GPU.
    attn_work: int | None = None,
    # NVFP4 (uint8 e2m1) KV cache only: run PV as an FP8 WMMA, with P and the upcast,
    # scaled V in e4m3, instead of a BF16 WMMA. Same for A8W4 and A4W4; ignored otherwise.
    force_fp8_pv_on_fp4_kv_cache: bool = False,
    # backend
    backend: str | None = None,  # "triton" | "gluon"
    # Epilogue of the Qwen3-Next / Qwen3.5 attention: out * sigmoid(output_gate),
    # output_gate [num_tokens, num_query_heads * head_size_v] (row-strided, e.g. a
    # slice of the QKV-gate projection), bitwise the unfused sigmoid-mul. With
    # output_rows ([R] int32/int64), out has R rows: out[r] is query token
    # output_rows[r] (every token still attends and its KV is read as usual).
    output_gate: torch.Tensor | None = None,
    output_rows: torch.Tensor | None = None,
    deterministic: bool = False,
    bidirectional_query_block: bool = False,
):
    """Paged attention over a ragged batch.

    With deterministic=True, the output is batch-invariant: a sequence's output does
    not depend on which other sequences share the batch. The kernel, its tiles
    and the KV split are then chosen from the model's shapes and dtypes only,
    never from the batch (sequence count, longest KV length, CU occupancy), and
    the KV range is not split. Decode (max_seqlen_q == 1) is supported on gfx942
    and gfx950. Prefill (max_seqlen_q > 1) is supported on gfx950, and on gfx942
    with max(head_size, head_size_v) <= 128; it also requires bf16 and the Triton
    backend. Prefill is also chunk-invariant and cache-invariant: the output of a
    query does not change when its prompt is split or partly cached.
    A batch with max_seqlen_q == 1 runs the decode kernel. Thus an extend batch
    must set max_seqlen_q >= 2, also when each query has one token.

    Each path is batch-invariant on its own. A batch with max_seqlen_q > 1 runs all
    rows on the prefill schedule, also its one-token rows. Thus a one-token row has
    the same bits in every such batch, but other bits than in a decode-only batch.
    Deterministic prefill does not split the KV range. On gfx950 its kernel time is
    up to 1.3x that of deterministic=False for one long full-attention prompt (32k
    tokens), and about 0.9x with a 128-token sliding window. On gfx942 about
    0.90-1.01x of deterministic=False at head size 64 and 128 for prefills of 1024
    tokens or more. Short or low-program prefills over a long cached prefix can be
    over 10x slower than deterministic=False. The default path uses the 3d split-KV
    kernel when max_seqlen_k > 512 and the 2d grid has at most 4 x num_sms programs,
    or more programs where the kv_split config sets USE_2D_PRGM_GATE_MUL.
    Deterministic mode never splits the KV range, so few programs each read the full
    KV range.
    """
    # Not an assert: `python -O` strips it and the kernel would mask causally.
    if not causal:
        raise ValueError("Only causal attention is supported")
    if deterministic:
        prefill = int(max_seqlen_q) != 1
        unsupported = _deterministic_unsupported(
            prefill=prefill,
            # only prefill limits the dtypes
            q_dtype=q.dtype if prefill else None,
            kv_dtypes=(k.dtype, v.dtype) if prefill else (),
            shuffled_kv_cache=shuffled_kv_cache,
            backend=backend,
            bidirectional_query_block=bidirectional_query_block,
            position_biases=alibi_slopes is not None or qq_bias is not None,
            # prefill refuses shuffled caches, so v is [.., head_size_v] here
            head_size=max(q.shape[-1], v.shape[-1]) if prefill else None,
        )
        if unsupported:
            raise NotImplementedError(
                "unified_attention(deterministic=True) does not support: "
                + "; ".join(unsupported)
            )
        if prefill:
            backend = "triton"
        # Only the heuristics read max_seqlen_k; pin it so that a config keyed
        # on it cannot follow the batch.
        max_seqlen_k = _DETERMINISTIC_MAX_SEQLEN_K

    if backend is None:
        backend = "gluon" if _is_gluon_available() else "triton"
    backend = backend.lower()
    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"
    if backend == "gluon":
        assert (
            _is_gluon_available()
        ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"
        if bidirectional_query_block and DEVICE_ARCH != "gfx950":
            backend = "triton"

    use_alibi_slopes = alibi_slopes is not None
    use_qq_bias = qq_bias is not None
    SLIDING_WINDOW = 1 + window_size[0]

    q_dtype = q.dtype
    kv_cache_dtype = k.dtype
    num_tokens, num_query_heads, head_size = q.shape

    if sinks is not None:
        assert sinks.shape[0] == num_query_heads, "Sinks must be num_query_heads size"

    epilogue = output_gate is not None or output_rows is not None
    final_out = out
    if epilogue:
        assert not skip_reduce, "the output epilogue needs the reduce"
        assert out.dtype in (torch.bfloat16, torch.float16) and output_scale is None
        assert out.stride(-1) == 1 and out.stride(-2) == out.shape[-1]
        if output_gate is not None:
            assert output_gate.dim() == 2 and output_gate.stride(1) == 1
            assert output_gate.shape == (num_tokens, num_query_heads * out.shape[-1])
            assert output_gate.dtype == out.dtype
        if output_rows is not None:
            assert output_rows.dim() == 1 and output_rows.is_contiguous()
            assert out.shape[0] == output_rows.shape[0]
            # The kernels write every token; the epilogue picks the rows.
            out = torch.empty(
                (num_tokens, *out.shape[1:]), dtype=out.dtype, device=out.device
            )

    BLOCK_SCALES_SIZE = 16
    if q_dtype == torch.uint8:
        assert q_scales is not None and q_scales.dtype == e4m3_dtype
        head_size = head_size * 2

    if shuffled_kv_cache:
        SCALE_K_WIDTH = 4
        if kv_cache_dtype == torch.uint8:
            num_blocks, num_kv_heads, block_size, _ = k.shape
            K_WIDTH = 16
            SCALE_K = head_size // 16
            SCALE_K_WIDTH = (
                min(16, triton.next_power_of_2(SCALE_K)) if SCALE_K >= 4 else SCALE_K
            )
        else:
            # key_cache: num_blocks, num_kv_heads, head_size // x, block_size, x
            # value_cache: num_blocks, num_kv_heads, block_size // x, head_size, x
            num_blocks, num_kv_heads, _, block_size, K_WIDTH = k.shape
    else:
        # key_cache and value_cache: num_blocks, block_size, num_kv_heads, head_size
        num_blocks, block_size, num_kv_heads, _ = k.shape
        K_WIDTH = 16 if kv_cache_dtype == e4m3_dtype else 8
        SCALE_K_WIDTH = 4

    if shuffled_kv_cache:
        # shuffled pages must be a power of 2; plain pages have no such constraint
        assert block_size & (block_size - 1) == 0, (
            "Unified Attention with pre-shuffled KV cache requires a power-of-2 "
            f"page, got block_size={block_size}"
        )
        # The shuffled kernels lay V out with HEAD_SIZE, and a shuffled v does not
        # expose its head size as the last dim, so compare per-page element counts.
        if k.dtype == torch.uint8 and _is_fp4pt_v(v.dtype):
            # A8K4V4PT: v is [num_blocks, num_kv_heads, block_size, head_size // 2 + 4] bytes
            v_page_numel = k.shape[1] * k.shape[2] * (head_size // 2 + 4)
        elif k.dtype == torch.uint8 and v.dtype != torch.uint8:
            # A8K4V8: k is [num_blocks, num_kv_heads, block_size, head_size // 2 + head_size // 16]
            v_page_numel = k.shape[1] * k.shape[2] * head_size
        else:
            v_page_numel = k.shape[1:].numel()
        assert v.shape[1:].numel() == v_page_numel, (
            "Unified Attention with pre-shuffled KV cache requires the value head "
            "size to match the query/key head size"
        )

    num_seqs = len(seqused_k)
    num_queries_per_kv = num_query_heads // num_kv_heads
    # only the plain layout exposes v's head size as its last dimension; a
    # shuffled value cache carries the vectorization width there instead.
    head_size_v = head_size if shuffled_kv_cache else v.shape[-1]
    assert out.shape[-1] == head_size_v, (
        f"out last dim must be the value head size {head_size_v}, "
        f"got {out.shape[-1]}"
    )

    BLOCK_M = (
        16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)
    )
    BLOCK_Q = BLOCK_M // num_queries_per_kv
    assert BLOCK_Q >= 1
    # Ideally we would launch with kernel with:
    # \sum_i[ceil(query_len[i] / BLOCK_Q)] blocks.
    # However, it is slow to realize the query_lens on cpu.
    # Instead we use upper-bound:
    # \sum_i[ceil(query_len[i] / BLOCK_Q)]
    #   <= \sum_i[floor(query_len[i] / BLOCK_Q) + 1]
    #    = \sum_i[floor(query_len[i] / BLOCK_Q)] + num_seqs
    #   <= floor(\sum_i(query_len[i]) / BLOCK_Q) + num_seqs
    #    = floor(q.shape[0] / BLOCK_Q) + num_seqs
    cu_count = get_num_sms()
    target_num_prgms = cu_count * 4
    ALL_DECODE = int(max_seqlen_q) == 1
    # With equal_seqlen_q, seq i's queries are q rows [i, i + 1) * max_seqlen_q.
    # Trailing pad seqs may have no rows behind them so long as their seqused_k
    # is 0: the launches stop at the last seq with rows, and both kernels return
    # on an empty KV before they touch q or out.
    SPEC_DECODE = equal_seqlen_q and not ALL_DECODE
    if ALL_DECODE:
        total_num_q_blocks = num_seqs
    else:
        total_num_q_blocks = num_tokens // BLOCK_Q + num_seqs
    num_2d_prgms = total_num_q_blocks * num_kv_heads

    # build parameters
    params = _UAParams(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        block_table=block_table,
        softmax_scale=softmax_scale,
        softcap=softcap,
        causal=causal,
        sliding_window=SLIDING_WINDOW,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_tokens=num_tokens,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=num_queries_per_kv,
        head_size=head_size,
        head_size_v=head_size_v,
        num_seqs=num_seqs,
        total_num_q_blocks=total_num_q_blocks,
        num_2d_prgms=num_2d_prgms,
        num_blocks=num_blocks,
        block_size=block_size,
        k_width=K_WIDTH,
        scale_k_width=SCALE_K_WIDTH,
        block_scales_size=BLOCK_SCALES_SIZE,
        q_dtype=q_dtype,
        kv_cache_dtype=kv_cache_dtype,
        v_cache_dtype=v.dtype,
        all_decode=ALL_DECODE,
        spec_decode=SPEC_DECODE,
        attn_work=int(attn_work or 0),
        shuffled_kv_cache=shuffled_kv_cache,
        use_alibi_slopes=use_alibi_slopes,
        use_qq_bias=use_qq_bias,
        bidirectional_query_block=bidirectional_query_block,
        num_sms=cu_count,
        target_num_prgms=target_num_prgms,
        sinks=sinks,
        alibi_slopes=alibi_slopes,
        qq_bias=qq_bias,
        q_scales=q_scales,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        output_scale=output_scale,
        skip_reduce=skip_reduce,
        force_fp8_pv_on_fp4_kv_cache=force_fp8_pv_on_fp4_kv_cache,
        deterministic=deterministic,
    )

    # The gfx950 Gluon kernel rejects some shapes, which then run the Triton kernels:
    # route them with the Triton table too.
    if (
        DEVICE_ARCH == "gfx950"
        and backend == "gluon"
        and not _gfx950_gluon_supported(params)
    ):
        backend = "triton"

    if _is_fp4pt_v(params.v_cache_dtype):
        _check_fp4pt(params, backend)

    if deterministic:
        use_2d = _deterministic_use_2d(params, backend)
    else:
        use_2d = use_2d_kernel(params, backend)

    # if batch contains a prefill
    if use_2d:
        # The gfx1250 Gluon 2d kernel only handles bf16/fp8 q+kv (with optional
        # sinks / output_scale / shuffled_kv_cache)
        use_gluon_2d = is_2d_gluon_available(params, backend)
        # the gate in the gfx1250 2d kernel's own epilogue (no row selection)
        fused_2d_gate = (
            output_gate is not None
            and use_gluon_2d
            and DEVICE_ARCH == "gfx1250"
            and _2d_gate_fusable(params, output_rows)
        )
        if use_gluon_2d:
            if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
                _unified_attention_2d_gfx1250(
                    params, output_gate=output_gate if fused_2d_gate else None
                )
            elif DEVICE_ARCH == "gfx950":
                _unified_attention_2d_gfx950(params)
            else:
                assert False, f"No gluon subwrapper for {DEVICE_ARCH}"
        else:
            _unified_attention_2d_triton(params)
        if epilogue and not fused_2d_gate:
            _output_epilogue(out, final_out, output_gate, output_rows)
    else:
        if (
            not epilogue
            and _decode_2h_supported(params, backend)
            and _unified_attention_decode_2h_gfx1250(params)
        ):
            return final_out
        use_gluon_3d = is_3d_gluon_available(params, backend)
        split_params = params
        if use_gluon_3d and DEVICE_ARCH == "gfx950":
            split_params = _gfx950_split_params(params)
        config = get_unified_attention_config(
            "kv_split", split_params, backend="gluon" if use_gluon_3d else "triton"
        )
        NUM_SEGMENTS, TILE_SIZE = _split_launch_config(config)
        tuned = not use_gluon_3d and _supports_split_config(config, params)
        split = _length_aware_split(config, params) if tuned else None
        decode_config = config if tuned and params.all_decode else None
        if split is not None:
            NUM_SEGMENTS = split.num_segments
        if (
            use_gluon_3d
            and IS_DEVICE_ARCH_GFX12
            and not (params.all_decode or params.spec_decode)
            and config.get("FILL_MIN_SEGMENTS")
        ):
            # the derived split bounds the grid at BLOCK_M 16, which on an uneven
            # batch leaves it a few segments; the work hint says when to widen it
            ref = get_unified_attention_config("attn_3d", params, backend="gluon")
            prgms_bq = _gfx12_2d_prgms(params, ref.get("PREFILL_REF_BLOCK_M"))
            fill = _gfx12_prefill_fill(params, *prgms_bq)
            if fill is not None:
                limit = triton.cdiv(params.max_seqlen_k, TILE_SIZE)
                for max_fill, min_segments in config["FILL_MIN_SEGMENTS"]:
                    if fill < max_fill:
                        NUM_SEGMENTS = max(NUM_SEGMENTS, min(min_segments, limit))
        if deterministic:
            # The split count follows the batch (sequence count, longest KV length),
            # and a sequence's split boundaries follow the split count.
            NUM_SEGMENTS = 1
            # the length-aware split follows the batch's lengths too
            split = None
        segm_tiles = None
        if use_gluon_3d and IS_DEVICE_ARCH_GFX12:
            NUM_SEGMENTS, segm_tiles = _gfx12_split_rebalance(params, TILE_SIZE)

        if NUM_SEGMENTS > 1:
            segm_output = torch.empty(
                q.shape[0],
                num_query_heads,
                NUM_SEGMENTS,
                triton.next_power_of_2(head_size_v),
                dtype=torch.float32,
                device=q.device,
            )
            segm_max = torch.empty(
                q.shape[0],
                num_query_heads,
                NUM_SEGMENTS,
                dtype=torch.float32,
                device=q.device,
            )
            segm_expsum = torch.empty(
                q.shape[0],
                num_query_heads,
                NUM_SEGMENTS,
                dtype=torch.float32,
                device=q.device,
            )
        else:
            segm_output = out
            segm_max = out  # dummy ptr
            segm_expsum = out  # dummy ptr

        if use_gluon_3d:
            if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
                _unified_attention_3d_gfx1250(
                    params,
                    segm_output,
                    segm_max,
                    segm_expsum,
                    NUM_SEGMENTS,
                    TILE_SIZE,
                    segm_tiles=segm_tiles,
                )
            elif DEVICE_ARCH == "gfx950":
                _unified_attention_3d_gfx950(
                    params,
                    segm_output,
                    segm_max,
                    segm_expsum,
                    NUM_SEGMENTS,
                    TILE_SIZE,
                )
            else:
                assert False, f"No gluon subwrapper for {DEVICE_ARCH}"
        else:
            _unified_attention_3d_triton(
                params,
                segm_output,
                segm_max,
                segm_expsum,
                NUM_SEGMENTS,
                TILE_SIZE,
                split,
                decode_config,
            )

        if NUM_SEGMENTS == 1:
            if epilogue:
                _output_epilogue(segm_output, final_out, output_gate, output_rows)
                return final_out
            return segm_output
        elif skip_reduce:
            # with a sliding window the segments carve only the window's tiles
            # (split_window_tiles), not [0, seq_len)
            return segm_output, segm_max, segm_expsum

        # Gluon reduce (one workgroup/token, in-wave segment merge); valid for all-decode with small split counts, else the Triton reduce_segments.
        # The output epilogue is the Triton reduce's, and the Gluon reduce reads the
        # uniform token-major partials only.
        use_gluon_reduce = (
            is_reduce_gluon_available(params, NUM_SEGMENTS, backend)
            and backend == "gluon"
            and not epilogue
            and split is None
        )
        # The split rebalance's launch (segm_tiles) takes the split rebalance reduce.
        if segm_tiles is not None and is_reduce_split_rebalance_gluon_available(
            params, NUM_SEGMENTS, backend
        ):
            _reduce_segments_split_rebalance_gfx1250(
                params._replace(out=final_out),
                segm_output,
                segm_max,
                segm_expsum,
                NUM_SEGMENTS,
                TILE_SIZE,
                segm_tiles=segm_tiles,
                output_gate=output_gate,
                output_rows=output_rows,
            )
        elif use_gluon_reduce:
            if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
                _reduce_segments_gfx1250(
                    params,
                    segm_output,
                    segm_max,
                    segm_expsum,
                    NUM_SEGMENTS,
                    TILE_SIZE,
                    segm_tiles=segm_tiles,
                )
            else:
                assert False, f"No gluon subwrapper for {DEVICE_ARCH}"
        else:
            _reduce_segments_triton(
                params._replace(out=final_out),
                segm_output,
                segm_max,
                segm_expsum,
                NUM_SEGMENTS,
                TILE_SIZE,
                split,
                fast_decode=decode_config is not None,
                output_gate=output_gate,
                output_rows=output_rows,
                segm_tiles=segm_tiles,
            )
    return final_out


def _check_fp4pt(params: _UAParams, backend: str):
    """A8K4V4PT (fp4pt V) runs only on the gfx1250 Gluon 2D / 3D kernels: reject what neither runs.

    The 2D kernel's own gate (e.g. a power-of-2 num_queries_per_kv) must not reject a call
    that routes to the 3D kernel, so it is not checked here: a call routed to 2D that fails it
    raises in _unified_attention_2d_triton.
    """
    if params.sliding_window > 0:
        raise NotImplementedError("A8K4V4PT (fp4pt V cache) has no sliding window")
    if not (IS_DEVICE_ARCH_GFX12 and is_3d_gluon_available(params, backend)):
        raise NotImplementedError(
            "A8K4V4PT (fp4pt V cache) runs only on the gfx1250 Gluon kernels "
            "(backend='gluon', shuffled_kv_cache=True, fp8 Q, NVFP4 K)"
        )
    assert params.kv_cache_dtype == torch.uint8 and params.q_dtype == e4m3_dtype, (
        "A8K4V4PT needs an NVFP4 (uint8) K cache and an fp8 Q, got "
        f"K {params.kv_cache_dtype}, Q {params.q_dtype}"
    )
    assert (
        params.block_size == _FP4PT_BLOCK_SIZE
    ), f"A8K4V4PT needs {_FP4PT_BLOCK_SIZE}-token pages, got block_size={params.block_size}"
    assert not (params.softcap or params.use_alibi_slopes or params.use_qq_bias)
    assert params.head_size_v == params.head_size
    v = params.v
    assert v.dim() == 4 and v.shape[2] == params.block_size, (
        "A8K4V4PT v must be [num_blocks, num_kv_heads, block_size, head_size // 2 + 4], "
        f"got {tuple(v.shape)}"
    )
    # the kernel's TDM descriptors address a (block, kv head) row by stride(1) alone
    assert v.stride(3) == 1 and v.stride(2) == v.shape[3]
    assert v.stride(1) == v.shape[2] * v.shape[3] and v.stride(0) == v.shape[
        1
    ] * v.stride(1)


def _2d_gate_fusable(params: _UAParams, output_rows) -> bool:
    """Whether the gfx1250 2d kernel applies the output gate in its epilogue: every row
    (no row selection), a power-of-2 GQA group whose output columns split into
    128-column groups, and a context from _UA2D_FUSED_EPILOGUE_MIN_KV on."""
    nq = params.num_queries_per_kv
    return (
        output_rows is None
        and _UA2D_FUSED_EPILOGUE
        and int(params.max_seqlen_k) >= _UA2D_FUSED_EPILOGUE_MIN_KV
        and nq & (nq - 1) == 0
        and (nq * params.head_size_v) % 256 == 0
        and params.head_size == params.head_size_v
    )


def _output_epilogue(out, final_out, output_gate, output_rows):
    """The output epilogue of reduce_segments for an attention that ends without it:
    final_out[r] = out[rows[r]] * sigmoid(gate[rows[r]]), in one launch."""
    width = out.shape[-2] * out.shape[-1]
    num_rows = final_out.shape[0]
    if num_rows == 0:
        return
    block = min(1024, triton.next_power_of_2(width))
    attention_output_gate_rows[(num_rows, triton.cdiv(width, block))](
        final_out,
        out,
        output_gate,
        output_rows,
        out.stride(0),
        output_gate.stride(0) if output_gate is not None else 0,
        final_out.stride(0),
        WIDTH=width,
        BLOCK=block,
        num_warps=4,
        # the roundings of the production _gated_pointwise_kernel, which runs unfused
        enable_fp_fusion=False,
    )


def is_2d_gluon_available(params: _UAParams, backend: str):
    use_gluon = backend == "gluon" and _is_gluon_available()

    # arch-specific gates
    use_gluon_arch = False
    if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
        use_gluon_arch = _gfx1250_2d_gluon_supported(
            q_dtype=params.q_dtype,
            kv_cache_dtype=params.kv_cache_dtype,
            v_cache_dtype=params.v_cache_dtype,
            head_size=params.head_size,
            head_size_v=params.head_size_v,
            block_size=params.block_size,
            shuffled_kv_cache=params.shuffled_kv_cache,
            softcap=params.softcap,
            use_alibi_slopes=params.use_alibi_slopes,
            use_qq_bias=params.use_qq_bias,
            num_queries_per_kv=params.num_queries_per_kv,
        )
    elif DEVICE_ARCH == "gfx950":
        use_gluon_arch = _gfx950_gluon_supported(params)

    return use_gluon and use_gluon_arch


def is_3d_gluon_available(params: _UAParams, backend: str):
    use_gluon = backend == "gluon" and _is_gluon_available()

    # arch-specific gates
    use_gluon_arch = False
    if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
        use_gluon_arch = _gfx1250_3d_gluon_supported(
            q_dtype=params.q_dtype,
            kv_cache_dtype=params.kv_cache_dtype,
            v_cache_dtype=params.v_cache_dtype,
            block_size=params.block_size,
            shuffled_kv_cache=params.shuffled_kv_cache,
            use_qq_bias=params.use_qq_bias,
        )
    elif DEVICE_ARCH == "gfx950":
        use_gluon_arch = _gfx950_gluon_supported(params)

    return use_gluon and use_gluon_arch


def is_reduce_gluon_available(params: _UAParams, NUM_SEGMENTS, backend: str):
    use_gluon = backend == "gluon" and _is_gluon_available()

    head_size_padded = triton.next_power_of_2(params.head_size)
    gluon_num_warps = 8 if params.num_query_heads % 8 == 0 else 4

    # arch-specific gates
    use_gluon_arch = False
    if DEVICE_ARCH in ("gfx1250", "gfx1250-strict"):
        use_gluon_arch = (
            _reduce_segments_kernel_gfx1250 is not None
            and params.all_decode
            and NUM_SEGMENTS <= _GLUON_REDUCE_MAX_SEGMENTS
            and head_size_padded % 32 == 0
            and params.num_query_heads % gluon_num_warps == 0
            and triton.next_power_of_2(params.num_query_heads) == params.num_query_heads
            and params.head_size_v == params.head_size
        )

    return use_gluon and use_gluon_arch


def is_reduce_split_rebalance_gluon_available(
    params: _UAParams, NUM_SEGMENTS, backend: str
):
    """reduce_segments_split_rebalance_gluon: gfx1250, every sequence the same query
    length (decode or spec-decode verify), head size = value head size, a power of 2
    and a multiple of 32, and a power-of-2 segment count."""
    d = params.head_size_v
    return (
        DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
        and backend == "gluon"
        and _reduce_segments_split_rebalance_kernel_gfx1250 is not None
        and (params.all_decode or params.spec_decode)
        and d == params.head_size
        and d & (d - 1) == 0
        and d % 32 == 0
        and triton.next_power_of_2(NUM_SEGMENTS) == NUM_SEGMENTS
    )


def _reject_nvfp4_kv_on_triton(params: _UAParams):
    # The Triton kernels have no NVFP4 decode: a packed uint8 cache would be cast, not dequantized.
    if _is_fp4pt_v(params.v_cache_dtype):
        raise NotImplementedError(
            "an A8K4V4PT (fp4pt) V cache runs only on the gfx1250 Gluon kernels; this call would fall "
            "back to the Triton kernels"
        )
    if params.kv_cache_dtype == torch.uint8 or params.v_cache_dtype == torch.uint8:
        raise NotImplementedError(
            "an NVFP4 (uint8) KV cache runs only on the gfx1250 Gluon kernels, which do not support "
            "softcap, ALiBi slopes or qq_bias; this call would fall back to the Triton kernels"
        )


def _unified_attention_2d_triton(params: _UAParams):
    _reject_nvfp4_kv_on_triton(params)
    op = "attn_2d"
    if params.deterministic and not params.all_decode:
        op = "attn_2d_deterministic"
    config = get_unified_attention_config(op, params, backend="triton")
    if params.bidirectional_query_block:
        config["SPLIT_UNMASKED_LOOP"] = False
    config["BLOCK_M"] = max(
        config["BLOCK_M"], triton.next_power_of_2(params.num_queries_per_kv)
    )
    config["BLOCK_Q"] = config["BLOCK_M"] // params.num_queries_per_kv
    assert config["BLOCK_Q"] >= 1
    if params.shuffled_kv_cache and (
        params.q_dtype == e4m3_dtype and params.kv_cache_dtype == e4m3_dtype
    ):
        assert (
            config["TILE_SIZE"] >= 32
        ), "For A8W8 Unified Attention with pre-shuffled KV cache, only TILE_SIZE >= 32 is supported"
    if params.all_decode:
        total_num_q_blocks = params.num_seqs
    else:
        total_num_q_blocks = params.num_tokens // config["BLOCK_Q"] + params.num_seqs

    kernel_unified_attention[
        (
            params.num_kv_heads,
            total_num_q_blocks,
        )
    ](
        output_ptr=params.out,
        segm_output_ptr=None,
        segm_max_ptr=None,
        segm_expsum_ptr=None,
        query_ptr=params.q,
        key_cache_ptr=params.k,
        value_cache_ptr=params.v,
        sink_ptr=params.sinks,
        block_tables_ptr=params.block_table,
        seq_lens_ptr=params.seqused_k,
        alibi_slopes_ptr=params.alibi_slopes,
        qq_bias_ptr=params.qq_bias,
        scale=params.softmax_scale,
        q_descale_ptr=params.q_descale,
        k_descale_ptr=params.k_descale,
        v_descale_ptr=params.v_descale,
        out_scale_ptr=params.output_scale,
        softcap=params.softcap,
        num_query_heads=params.num_query_heads,
        num_queries_per_kv=params.num_queries_per_kv,
        block_table_stride=params.block_table.stride(0),
        query_stride_0=params.q.stride(0),
        query_stride_1=params.q.stride(1),
        output_stride_0=params.out.stride(0),
        output_stride_1=params.out.stride(1),
        qq_bias_stride_0=params.qq_bias.stride(0) if params.use_qq_bias else 0,
        BLOCK_SIZE=params.block_size,
        HEAD_SIZE=params.head_size,
        HEAD_SIZE_PADDED=triton.next_power_of_2(params.head_size),
        V_HEAD_SIZE=params.head_size_v,
        V_HEAD_SIZE_PADDED=triton.next_power_of_2(params.head_size_v),
        USE_ALIBI_SLOPES=params.use_alibi_slopes,
        USE_QQ_BIAS=params.use_qq_bias,
        USE_SOFTCAP=(params.softcap > 0),
        USE_SINKS=(params.sinks is not None),
        SLIDING_WINDOW=params.sliding_window,
        BIDIRECTIONAL_QUERY_BLOCK=params.bidirectional_query_block,
        stride_k_cache_0=params.k.stride(0),
        stride_k_cache_1=params.k.stride(1),
        stride_k_cache_2=params.k.stride(2),
        stride_k_cache_3=params.k.stride(3),
        stride_v_cache_0=params.v.stride(0),
        stride_v_cache_1=params.v.stride(1),
        stride_v_cache_2=params.v.stride(2),
        stride_v_cache_3=params.v.stride(3),
        query_start_len_ptr=params.cu_seqlens_q,
        num_seqs=params.num_seqs,
        ALL_DECODE=params.all_decode,
        SHUFFLED_KV_CACHE=params.shuffled_kv_cache,
        K_WIDTH=params.k_width,
        **config,
        enable_fp_fusion=True,
    )


def _unified_attention_3d_triton(
    params: _UAParams,
    segm_output,
    segm_max,
    segm_expsum,
    NUM_SEGMENTS,
    TILE_SIZE,
    split: _LengthAwareSplit | None = None,
    decode_config: dict | None = None,
):
    _reject_nvfp4_kv_on_triton(params)
    if split is None:
        config = get_unified_attention_config("attn_3d", params, backend="triton")
    else:
        config = dict(split.attn_3d_config)
    if decode_config is not None and NUM_SEGMENTS > 1:
        pipelined = (
            decode_config["NUM_SEGMENTS"]
            <= decode_config["SPLIT_DECODE_PIPELINE_MAX_SEGMENTS"]
        )
        if split is not None or pipelined:
            config["num_warps"] = decode_config["SPLIT_DECODE_NUM_WARPS"]
        if pipelined:
            config["num_stages"] = decode_config["SPLIT_DECODE_NUM_STAGES"]
    if params.bidirectional_query_block:
        config["SPLIT_UNMASKED_LOOP"] = False
    split_runs_per_xcd = config.pop("SPLIT_RUNS_PER_XCD", None)
    split_block_m = config.pop("SPLIT_BLOCK_M", None)
    config["BLOCK_M"] = _attn_3d_block_m(config, params)
    if split is not None and split_block_m is not None:
        # the length-aware split runs one query block per sequence, so a block
        # needs only the query rows; BLOCK_M still bounds them (_length_aware_split)
        query_rows = triton.next_power_of_2(
            params.max_seqlen_q * params.num_queries_per_kv
        )
        config["BLOCK_M"] = min(config["BLOCK_M"], max(split_block_m, query_rows))
    config["BLOCK_Q"] = config["BLOCK_M"] // params.num_queries_per_kv
    assert config["BLOCK_Q"] >= 1

    if params.all_decode:
        total_num_q_blocks = params.num_seqs
    else:
        total_num_q_blocks = params.num_tokens // config["BLOCK_Q"] + params.num_seqs
    grid = (total_num_q_blocks, params.num_kv_heads, NUM_SEGMENTS)
    length_aware = {}
    if split is not None and params.all_decode:
        group = 2 * NUM_SEGMENTS // split.decode_segments
        rows = triton.cdiv(params.num_seqs, group) * group
        grid = (rows, params.num_kv_heads, split.decode_segments)
        length_aware = {
            "DECODE_SEGMENTS": split.decode_segments,
            "DECODE_THRESHOLD": split.decode_threshold,
            "DECODE_TAIL": rows != params.num_seqs,
            "decode_widths_ptr": split.decode_widths,
        }
    elif split is not None:
        # At most split_budget + num_seqs - 1 (sequence, segment) items per KV head.
        # ITEM_RUN groups the heads of an item on one XCD so they share its L2.
        num_xcds = get_num_xcds()
        num_items = min(
            split.split_budget + params.num_seqs - 1, params.num_seqs * NUM_SEGMENTS
        )
        # a batch with fewer items than a full run takes a shorter one, so the
        # padding does not launch idle programs for every KV head
        runs = min(
            split_runs_per_xcd, triton.next_power_of_2(triton.cdiv(num_items, num_xcds))
        )
        item_run = runs * num_xcds
        num_items = triton.cdiv(num_items, item_run) * item_run
        grid = (num_items * params.num_kv_heads, 1, 1)
        length_aware = {
            "split_budget": split.split_budget,
            "LENGTH_AWARE_SPLIT": True,
            "SEQ_BLOCK": split.seq_block,
            "ITEM_RUN": item_run,
            "num_tokens": params.num_tokens,
        }

    # a split writes fp32 partials; reduce_segments applies output_scale
    partial = NUM_SEGMENTS > 1
    kernel_unified_attention[grid](
        output_ptr=None if partial else params.out,
        segm_output_ptr=segm_output if partial else None,
        segm_max_ptr=segm_max if partial else None,
        segm_expsum_ptr=segm_expsum if partial else None,
        query_ptr=params.q,
        key_cache_ptr=params.k,
        value_cache_ptr=params.v,
        sink_ptr=params.sinks,
        block_tables_ptr=params.block_table,
        seq_lens_ptr=params.seqused_k,
        alibi_slopes_ptr=params.alibi_slopes,
        qq_bias_ptr=params.qq_bias,
        scale=params.softmax_scale,
        q_descale_ptr=params.q_descale,
        k_descale_ptr=params.k_descale,
        v_descale_ptr=params.v_descale,
        out_scale_ptr=None if partial else params.output_scale,
        softcap=params.softcap,
        num_query_heads=params.num_query_heads,
        num_queries_per_kv=params.num_queries_per_kv,
        block_table_stride=params.block_table.stride(0),
        query_stride_0=params.q.stride(0),
        query_stride_1=params.q.stride(1),
        output_stride_0=params.out.stride(0),
        output_stride_1=params.out.stride(1),
        qq_bias_stride_0=params.qq_bias.stride(0) if params.use_qq_bias else 0,
        BLOCK_SIZE=params.block_size,
        HEAD_SIZE=params.head_size,
        HEAD_SIZE_PADDED=triton.next_power_of_2(params.head_size),
        V_HEAD_SIZE=params.head_size_v,
        V_HEAD_SIZE_PADDED=triton.next_power_of_2(params.head_size_v),
        USE_ALIBI_SLOPES=params.use_alibi_slopes,
        USE_QQ_BIAS=params.use_qq_bias,
        USE_SOFTCAP=(params.softcap > 0),
        USE_SINKS=(params.sinks is not None),
        SLIDING_WINDOW=params.sliding_window,
        BIDIRECTIONAL_QUERY_BLOCK=params.bidirectional_query_block,
        stride_k_cache_0=params.k.stride(0),
        stride_k_cache_1=params.k.stride(1),
        stride_k_cache_2=params.k.stride(2),
        stride_k_cache_3=params.k.stride(3),
        stride_v_cache_0=params.v.stride(0),
        stride_v_cache_1=params.v.stride(1),
        stride_v_cache_2=params.v.stride(2),
        stride_v_cache_3=params.v.stride(3),
        query_start_len_ptr=params.cu_seqlens_q,
        num_seqs=params.num_seqs,
        ALL_DECODE=params.all_decode,
        SHUFFLED_KV_CACHE=params.shuffled_kv_cache,
        K_WIDTH=params.k_width,
        GRID_3D=True,
        NUM_SEGMENTS_PER_SEQ=NUM_SEGMENTS,
        IS_Q_FP8=(params.q_dtype == e4m3_dtype),
        IS_KV_FP8=(params.kv_cache_dtype == e4m3_dtype),
        TILE_SIZE=TILE_SIZE,
        **length_aware,
        **config,
        enable_fp_fusion=True,
    )


def _reduce_segments_triton(
    params: _UAParams,
    segm_output,
    segm_max,
    segm_expsum,
    NUM_SEGMENTS,
    TILE_SIZE,
    split: _LengthAwareSplit | None = None,
    fast_decode: bool = False,
    output_gate=None,
    output_rows=None,
    segm_tiles=None,
):
    head_size_padded = triton.next_power_of_2(params.head_size)
    num_rows = params.num_tokens if output_rows is None else output_rows.shape[0]
    if num_rows == 0:
        return
    if split is None:
        config = get_unified_attention_config("reduce", params, backend="triton")
    else:
        config = dict(split.reduce_config)
    split_segment_block_min = config.pop("SPLIT_SEGMENT_BLOCK_MIN", None)
    length_aware = {}
    if split is not None and params.all_decode:
        length_aware = {
            "DECODE_SEGMENTS": split.decode_segments,
            "decode_widths_ptr": split.decode_widths,
        }
    elif split is not None:
        # merge as many slots per step as a sequence of an even batch uses, so
        # the usual merge is one step and only an outsized sequence loops
        even_share = triton.cdiv(split.split_budget, params.num_seqs)
        length_aware = {
            "split_budget": split.split_budget,
            "LENGTH_AWARE_SPLIT": True,
            "SEQ_BLOCK": split.seq_block,
            "LENGTH_AWARE_SEGMENT_BLOCK": min(
                NUM_SEGMENTS,
                max(split_segment_block_min, triton.next_power_of_2(even_share)),
            ),
            "num_tokens": params.num_tokens,
        }
    v_head_size_padded = triton.next_power_of_2(params.head_size_v)
    num_d_blocks = triton.cdiv(
        v_head_size_padded, config.get("BLOCK_D") or v_head_size_padded
    )

    reduce_segments[(num_rows, params.num_query_heads, num_d_blocks)](
        output_ptr=params.out,
        segm_output_ptr=segm_output,
        segm_max_ptr=segm_max,
        segm_expsum_ptr=segm_expsum,
        seq_lens_ptr=params.seqused_k,
        num_seqs=params.num_seqs,
        num_query_heads=params.num_query_heads,
        out_scale_ptr=params.output_scale,
        segm_tiles_ptr=segm_tiles,
        output_stride_0=params.out.stride(0),
        output_stride_1=params.out.stride(1),
        block_table_stride=params.block_table.stride(0),
        HEAD_SIZE=params.head_size,
        HEAD_SIZE_PADDED=head_size_padded,
        V_HEAD_SIZE=params.head_size_v,
        V_HEAD_SIZE_PADDED=triton.next_power_of_2(params.head_size_v),
        query_start_len_ptr=params.cu_seqlens_q,
        NUM_SEGMENTS_PER_SEQ=NUM_SEGMENTS,
        TILE_SIZE=TILE_SIZE,
        SLIDING_WINDOW=params.sliding_window,
        BLOCK_Q=None,
        FAST_DECODE=fast_decode,
        **length_aware,
        gate_ptr=output_gate,
        gate_stride_0=output_gate.stride(0) if output_gate is not None else None,
        rows_ptr=output_rows,
        **config,
        enable_fp_fusion=True,
    )


"""
Below are arch-specific Gluon kernel wrappers.
unified_attention() picks one per kernel through the is_*_gluon_available() gates,
so the wrappers for a given kernel follows the signature below:
```
_unified_attention_2d_{arch}(
    params: _UAParams,
): ...

_unified_attention_3d_{arch}(
    params: _UAParams,
    segm_output,
    segm_max,
    segm_expsum,
    NUM_SEGMENTS,
    TILE_SIZE,
): ...

_reduce_segments_{arch}(
    params: _UAParams,
    segm_output,
    segm_max,
    segm_expsum,
    NUM_SEGMENTS,
    TILE_SIZE,
): ...
```
"""


def _unified_attention_2d_gfx1250(params: _UAParams, output_gate=None):
    """
    Internal wrapper for the gfx1250 gluon kernel.

    loop_variant:
        0=plain double buffered version,
        1=2-stage version,
        2=4-stage version
        3=4-stage version with the fp8 P scale folded into the exponent
    """
    assert params.softcap == 0, "Softcap is not supported"

    config = get_unified_attention_config("attn_2d", params, backend="gluon")
    # TDM stores of LDS-staged output can corrupt some gfx1250 decode rows.
    # Those shapes set USE_TDM_STORE false; every other shape keeps TDM stores.
    USE_TDM_STORE = config.pop("USE_TDM_STORE", True)
    override = config.pop("FILL_OVERRIDE", None)
    if override and not (params.all_decode or params.spec_decode):
        # Over a long context, a batch the hint shows unevenly loaded runs faster on
        # a wider block and tile; an even one (a single long sequence) does not.
        ref = get_unified_attention_config("attn_3d", params, backend="gluon")
        fill = _gfx12_prefill_fill(
            params, *_gfx12_2d_prgms(params, ref.get("PREFILL_REF_BLOCK_M"))
        )
        if (
            fill is not None
            and fill < override["max_fill"]
            and params.max_seqlen_k >= override["min_kv"]
        ):
            config.update(override["config"])
    NUM_SEQS = params.num_seqs
    TILE_SIZE = config["TILE_SIZE"]
    BLOCK_M = max(config["BLOCK_M"], triton.next_power_of_2(params.num_queries_per_kv))
    num_warps = config["num_warps"]
    loop_variant = config["LOOP_VARIANT"]
    # Short queries (speculative-decode verify): size the block to the query rows
    # instead of padding them to the prefill BLOCK_M, one 16-row WMMA tile per warp.
    q_rows = triton.next_power_of_2(params.max_seqlen_q * params.num_queries_per_kv)
    if q_rows < BLOCK_M:
        BLOCK_M = max(q_rows, 16)
        num_warps = BLOCK_M // 16
        loop_variant = 0

    # Non-shuffled KV can't use TDM gather (KV layout), so a tile is one page
    if not params.shuffled_kv_cache or TILE_SIZE < params.block_size:
        TILE_SIZE = params.block_size
    num_kv_blocks = TILE_SIZE // params.block_size
    assert (
        num_kv_blocks & (num_kv_blocks - 1) == 0
    ), f"TILE_SIZE={TILE_SIZE} must be a power-of-2 multiple of PAGE_SIZE={params.block_size}"

    # the loop variants other than 0 mask at most twice at the end of the loop,
    # and need a tile wider than 32
    query_span = (BLOCK_M - 1) // params.num_queries_per_kv + 1
    if query_span > TILE_SIZE or TILE_SIZE <= 32:
        loop_variant = 0

    num_buffers = config["NUM_BUFFERS"]
    waves_per_eu = config["waves_per_eu"]
    kv_nvfp4 = params.kv_cache_dtype == torch.uint8
    v_fp4pt = _is_fp4pt_v(params.v_cache_dtype)
    if kv_nvfp4:
        num_buffers = 2
        if params.v_cache_dtype == torch.uint8:
            # an NVFP4 V (A8W4, BF16 PV) runs the double-buffered loop variant 0 with one 128-token page per tile
            TILE_SIZE = params.block_size
            loop_variant = 0
        elif loop_variant not in (0, 1, 2):
            # NVFP4 K with an fp8 V (A8K4V8) or an fp4pt V (A8K4V4PT): loop variants 0, 1 and 2, tiles of one
            # or more pages
            loop_variant = 1
        # the NVFP4 path (packed K, scale layouts; the V upcast for an NVFP4 V) needs the whole VGPR file:
        # one wave per SIMD (2 is 28x slower for A8K4V8 prefill, ~20x for A8W4 decode)
        waves_per_eu = 1

    BLOCK_Q = BLOCK_M // params.num_queries_per_kv
    assert BLOCK_Q >= 1
    # Each warp owns 16-row WMMA tiles of the BLOCK_M rows (warp_bases split the rows), so a
    # BLOCK_M below 16 * num_warps would leave a warp without rows.
    assert (
        BLOCK_M >= 16 * num_warps
    ), f"BLOCK_M={BLOCK_M} needs at least 16 rows per warp (num_warps={num_warps})"
    # Loop variant 0 is double-buffered only (static_assert in the kernel); a config that asks
    # for 3 buffers and is demoted to variant 0 above falls back to 2.
    if loop_variant == 0:
        num_buffers = 2
    # spec decode launches the exact block count, so the kernel needs no search
    SEQLEN_Q = int(params.max_seqlen_q) if params.spec_decode else 1
    if params.all_decode:
        total_query_blocks = NUM_SEQS
    elif params.spec_decode:
        # only the seqs with q rows behind them; the trailing pad seqs of a
        # DP-padded batch have none (and seqused_k == 0)
        total_query_blocks = min(NUM_SEQS, params.num_tokens // SEQLEN_Q) * triton.cdiv(
            SEQLEN_Q, BLOCK_Q
        )
    else:
        total_query_blocks = params.num_tokens // BLOCK_Q + NUM_SEQS

    # buffer ops need the tensor to fit a 32-bit offset; gfx1250 loads through TDM
    MAX_INT32 = 2**31 - 1
    USE_STORE_BUFFER_OP = params.out.nelement() * params.out.element_size() <= MAX_INT32
    if not USE_TDM_STORE:
        USE_STORE_BUFFER_OP = False  # gl.store, not the CDNA4 buffer_store, on gfx1250
    # A8K4V4PT: the kernel reads the fp4pt V cache as bytes; V_FP4PT says how
    v_cache = params.v.view(torch.uint8) if v_fp4pt else params.v
    _unified_attention_kernel_2d_gfx1250[(params.num_kv_heads, total_query_blocks)](
        query_ptr=params.q,
        key_cache_ptr=params.k,
        value_cache_ptr=v_cache,
        sink_ptr=params.sinks,
        output_ptr=params.out,
        block_tables_ptr=params.block_table,
        seq_lens_ptr=params.seqused_k,
        query_start_len_ptr=params.cu_seqlens_q,
        query_stride_0=params.q.stride(0),
        query_stride_1=params.q.stride(1),
        output_stride_0=params.out.stride(0),
        output_stride_1=params.out.stride(1),
        k_descale_ptr=params.k_descale,
        v_descale_ptr=params.v_descale,
        q_descale_ptr=params.q_descale,
        out_scale_ptr=params.output_scale,
        USE_SINKS=(params.sinks is not None),
        SLIDING_WINDOW=params.sliding_window,
        num_blocks=params.num_blocks,
        stride_k_cache_0=params.k.stride(0),
        stride_k_cache_1=params.k.stride(1),
        stride_k_cache_2=params.k.stride(2),
        stride_k_cache_3=params.k.stride(3),
        stride_v_cache_0=v_cache.stride(0),
        stride_v_cache_1=v_cache.stride(1),
        stride_v_cache_2=v_cache.stride(2),
        stride_v_cache_3=v_cache.stride(3),
        block_table_stride=params.block_table.stride(0),
        num_seqs=NUM_SEQS,
        SCALE=params.softmax_scale,
        NUM_QUERY_HEADS=params.num_query_heads,
        NUM_KV_HEADS=params.num_kv_heads,
        BLOCK_SIZE=params.block_size,
        TILE_SIZE=TILE_SIZE,
        HEAD_SIZE=params.head_size,
        BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M,
        ARCH_NAME=DEVICE_ARCH,
        waves_per_eu=waves_per_eu,
        USE_LOAD_BUFFER_OP=False,
        USE_STORE_BUFFER_OP=USE_STORE_BUFFER_OP,
        num_warps=num_warps,
        ALL_DECODE=params.all_decode,
        SPEC_DECODE=params.spec_decode,
        SEQLEN_Q=SEQLEN_Q,
        SHUFFLED_KV_CACHE=params.shuffled_kv_cache,
        CAUSAL=params.causal,
        # useful for debugging when needed
        REMOVE_INDIRECT_ACCESS=False,
        NUM_BUFFERS=num_buffers,
        LOOP_VARIANT=loop_variant,
        USE_TDM_STORE=USE_TDM_STORE,
        Q_NVFP4=params.q_dtype == torch.uint8,
        KV_NVFP4=kv_nvfp4,
        V_NVFP4=params.v_cache_dtype == torch.uint8,
        V_FP4PT=v_fp4pt,
        query_scales_ptr=params.q_scales,
        query_scales_stride_0=(
            params.q_scales.stride(0) if params.q_scales is not None else 0
        ),
        query_scales_stride_1=(
            params.q_scales.stride(1) if params.q_scales is not None else 0
        ),
        gate_ptr=output_gate,
        gate_stride_0=output_gate.stride(0) if output_gate is not None else None,
        GATE=output_gate is not None,
        enable_fp_fusion=True,
    )


def _unified_attention_3d_gfx1250(
    params: _UAParams,
    segm_output,
    segm_max,
    segm_expsum,
    NUM_SEGMENTS,
    TILE_SIZE,
    segm_tiles=None,
):
    # its split carves [0, seq_len), unlike reduce_segments for a sliding window;
    # use_2d_kernel keeps every sliding-window call on the 2d grid here
    assert params.sliding_window <= 0, "gfx1250 split-KV has no sliding-window carve"
    NUM_BLOCKS_GATHER_PER_TILE = 1
    QUERY_DTYPE = get_dtype_str(params.q_dtype)
    KV_CACHE_DTYPE = get_dtype_str(params.kv_cache_dtype)
    # A8K4V8: NVFP4 K, fp8 V
    V_CACHE_DTYPE = (
        get_dtype_str(params.v_cache_dtype)
        if params.v_cache_dtype != params.kv_cache_dtype
        else ""
    )
    config = get_unified_attention_config("attn_3d", params, backend="gluon")
    if config.get("num_stages", 2) != 2:
        raise ValueError(
            f"_unified_attention_gluon_kernel_3d requires num_stages==2 "
            f"(the pipeline is hard-wired for exactly one tile of prefetch); "
            f"got num_stages={config['num_stages']} from the attn_3d config"
        )
    for key in _GFX12_ROUTING_KEYS:
        config.pop(key, None)
    config["BLOCK_M"] = max(
        config["BLOCK_M"], triton.next_power_of_2(params.num_queries_per_kv)
    )
    config["BLOCK_Q"] = config["BLOCK_M"] // params.num_queries_per_kv
    assert config["BLOCK_Q"] >= 1
    # A8K4V4PT: the kernel reads the fp4pt V cache as bytes; V_CACHE_DTYPE "fp4pt" says how
    v_cache = params.v
    if _is_fp4pt_v(params.v_cache_dtype):
        v_cache = v_cache.view(torch.uint8)

    # spec decode launches the exact block count, so the kernel needs no search
    SEQLEN_Q = int(params.max_seqlen_q) if params.spec_decode else 1
    if params.all_decode:
        total_num_q_blocks = params.num_seqs
    elif params.spec_decode:
        # only the seqs with q rows behind them, as in the 2d launch
        total_num_q_blocks = min(
            params.num_seqs, params.num_tokens // SEQLEN_Q
        ) * triton.cdiv(SEQLEN_Q, config["BLOCK_Q"])
    else:
        total_num_q_blocks = params.num_tokens // config["BLOCK_Q"] + params.num_seqs

    _unified_attention_kernel_3d_gfx1250[
        (total_num_q_blocks, params.num_kv_heads, NUM_SEGMENTS)
    ](
        segm_output_ptr=segm_output,
        segm_max_ptr=segm_max,
        segm_expsum_ptr=segm_expsum,
        query_ptr=params.q,
        query_scales_ptr=params.q_scales,
        key_cache_ptr=params.k,
        value_cache_ptr=v_cache,
        sink_ptr=params.sinks,
        block_tables_ptr=params.block_table,
        seq_lens_ptr=params.seqused_k,
        alibi_slopes_ptr=params.alibi_slopes,
        qq_bias_ptr=params.qq_bias,
        q_scale_ptr=params.q_descale,
        k_scale_ptr=params.k_descale,
        v_scale_ptr=params.v_descale,
        out_scale_ptr=(
            params.output_scale
            if (params.output_scale is not None and NUM_SEGMENTS == 1)
            else None
        ),
        segm_tiles_ptr=segm_tiles,
        softcap=params.softcap,
        num_seqs=params.num_seqs,
        num_blocks=params.num_blocks,
        block_table_stride=params.block_table.stride(0),
        max_num_blocks_per_seq=params.block_table.shape[1],
        query_stride_0=params.q.stride(0),
        query_stride_1=params.q.stride(1),
        query_scales_stride_0=(
            params.q_scales.stride(0) if params.q_scales is not None else 0
        ),
        query_scales_stride_1=(
            params.q_scales.stride(1) if params.q_scales is not None else 0
        ),
        qq_bias_stride_0=params.qq_bias.stride(0) if params.use_qq_bias else 0,
        BLOCK_SIZE=params.block_size,
        HEAD_SIZE=params.head_size,
        USE_ALIBI_SLOPES=params.use_alibi_slopes,
        USE_QQ_BIAS=params.use_qq_bias,
        USE_SOFTCAP=(params.softcap > 0),
        USE_SINKS=(params.sinks is not None),
        SLIDING_WINDOW=params.sliding_window,
        stride_k_cache_0=params.k.stride(0),
        stride_k_cache_1=params.k.stride(1),
        stride_k_cache_2=params.k.stride(2),
        stride_k_cache_3=params.k.stride(3),
        stride_v_cache_0=v_cache.stride(0),
        stride_v_cache_1=v_cache.stride(1),
        stride_v_cache_2=v_cache.stride(2),
        stride_v_cache_3=v_cache.stride(3),
        query_start_len_ptr=params.cu_seqlens_q,
        SCALE=params.softmax_scale,
        NUM_QUERY_HEADS=params.num_query_heads,
        NUM_KV_HEADS=params.num_kv_heads,
        ALL_DECODE=params.all_decode,
        SPEC_DECODE=params.spec_decode,
        SEQLEN_Q=SEQLEN_Q,
        SHUFFLED_KV_CACHE=params.shuffled_kv_cache,
        K_WIDTH=params.k_width,
        SCALE_K_WIDTH=params.scale_k_width,
        FP8_PV=params.force_fp8_pv_on_fp4_kv_cache
        and params.v_cache_dtype == torch.uint8,
        V_CACHE_DTYPE=V_CACHE_DTYPE,
        USE_STORE_TDM=True,
        # experiment knob: NVFP4 KV + BF16 PV processed in 2 head-dim halves
        HEAD_SIZE_SPLIT=(
            int(os.environ.get("AITER_UA_FP4_HEAD_SPLIT", "1"))
            if params.v_cache_dtype == torch.uint8
            and not params.force_fp8_pv_on_fp4_kv_cache
            else 1
        ),
        WARP_SIZE=WARP_SIZE,
        NUM_BLOCKS_GATHER_PER_TILE=NUM_BLOCKS_GATHER_PER_TILE,
        QUERY_DTYPE=QUERY_DTYPE,
        KV_CACHE_DTYPE=KV_CACHE_DTYPE,
        BLOCK_SCALES_SIZE=params.block_scales_size,
        NUM_SEGMENTS_PER_SEQ=NUM_SEGMENTS,
        TILE_SIZE=TILE_SIZE,
        **config,
        enable_fp_fusion=True,
    )


def _reduce_segments_gfx1250(
    params: _UAParams,
    segm_output,
    segm_max,
    segm_expsum,
    NUM_SEGMENTS,
    TILE_SIZE,
    segm_tiles=None,
):
    head_size_padded = triton.next_power_of_2(params.head_size)
    gluon_num_warps = 8 if params.num_query_heads % 8 == 0 else 4
    config = get_unified_attention_config("reduce", params, backend="gluon")

    _reduce_segments_kernel_gfx1250[(params.num_tokens,)](
        output_ptr=params.out,
        segm_output_ptr=segm_output,
        segm_max_ptr=segm_max,
        segm_expsum_ptr=segm_expsum,
        seq_lens_ptr=params.seqused_k,
        num_query_heads=params.num_query_heads,
        out_scale_ptr=params.output_scale,
        segm_tiles_ptr=segm_tiles,
        output_stride_0=params.out.stride(0),
        output_stride_1=params.out.stride(1),
        H=params.num_query_heads,
        S=NUM_SEGMENTS,
        D=params.head_size,
        D_PAD=head_size_padded,
        TILE_SIZE=TILE_SIZE,
        IS_FP8_OUT=(params.out.dtype == e4m3_dtype),
        FP8_MIN=torch.finfo(e4m3_dtype).min,
        FP8_MAX=torch.finfo(e4m3_dtype).max,
        NUM_WARPS=gluon_num_warps,
        num_warps=gluon_num_warps,
        **config,
        enable_fp_fusion=True,
    )


def _reduce_segments_split_rebalance_gfx1250(
    params: _UAParams,
    segm_output,
    segm_max,
    segm_expsum,
    NUM_SEGMENTS,
    TILE_SIZE,
    segm_tiles=None,
    output_gate=None,
    output_rows=None,
):
    num_rows = params.num_tokens if output_rows is None else output_rows.shape[0]
    if num_rows == 0:
        return
    sb = min(_GFX12_UA_SPLIT_REBALANCE_REDUCE_SB, NUM_SEGMENTS)
    chunk = _GFX12_UA_SPLIT_REBALANCE_REDUCE_CHUNK
    chunk = max(sb, min(chunk, NUM_SEGMENTS) // sb * sb)
    spec = min(_GFX12_UA_SPLIT_REBALANCE_REDUCE_SPEC, chunk) // sb * sb
    num_warps = _GFX12_UA_SPLIT_REBALANCE_REDUCE_NUM_WARPS
    if params.head_size_v % (32 * num_warps) != 0:
        num_warps = 1
    _reduce_segments_split_rebalance_kernel_gfx1250[(num_rows, params.num_query_heads)](
        params.out,
        segm_output,
        segm_max,
        segm_expsum,
        params.seqused_k,
        params.num_seqs,
        segm_tiles,
        params.output_scale,
        output_gate,
        output_gate.stride(0) if output_gate is not None else 0,
        output_rows,
        params.out.stride(0),
        params.out.stride(1),
        H=params.num_query_heads,
        S=NUM_SEGMENTS,
        D=params.head_size_v,
        TILE_SIZE=TILE_SIZE,
        SEQLEN_Q=1 if params.all_decode else int(params.max_seqlen_q),
        SB=sb,
        CHUNK=chunk,
        SPEC=spec,
        NUM_WARPS=num_warps,
        IS_FP8_OUT=(params.out.dtype == e4m3_dtype),
        FP8_MIN=torch.finfo(e4m3_dtype).min,
        FP8_MAX=torch.finfo(e4m3_dtype).max,
        num_warps=num_warps,
    )


# gfx1250 two-KV-head decode (gpt-oss: GQA 8, head 64, 64-token pages, fp8 Q/K/V,
# plain KV cache). A program covers two adjacent KV heads, so it reads both halves of
# each 256-byte token row; the pages come in by TDM through an LDS ring. The
# attn_decode_2h entry turns it on: STREAMK runs the stream-K kernel (producer and
# reduce in one persistent launch) for MIN_SEQS sequences or more, PRODUCER runs the
# split-KV producer and then the split reduce. Without these rows, the default path runs.
_DECODE_2H_STREAMK_MAX_SEQS = 1024
# Per-device unit counters of the stream-K kernel. The kernel sets them back to zero,
# so they are allocated (zeroed) once, before graph capture (the warmup call). A
# captured graph keeps the buffer's address, so a buffer that grows keeps the old one
# alive.
_decode_2h_streamk_counter_bufs: dict = {}
_decode_2h_streamk_retired_bufs: list = []


def _decode_2h_supported(params: _UAParams, backend: str) -> bool:
    """The two-KV-head decode kernels support this call. The TDM descriptor views the
    cache as [num_blocks * 64, row] token rows, so a page must be a contiguous run of
    rows and the heads of a row must be contiguous."""
    k, v = params.k, params.v
    return (
        IS_DEVICE_ARCH_GFX12
        and backend == "gluon"
        and _decode_2h_kernel_gfx1250 is not None
        and params.all_decode
        and 0 < params.num_seqs == params.num_tokens
        and not params.shuffled_kv_cache
        and not params.skip_reduce
        and not params.deterministic
        and params.num_queries_per_kv == 8
        and params.num_kv_heads % 2 == 0
        and params.head_size == params.head_size_v == 64
        and params.block_size == 64
        and params.q_dtype == e4m3_dtype
        and params.kv_cache_dtype == params.v_cache_dtype == e4m3_dtype
        and params.sliding_window <= 0
        and not params.softcap
        and not params.use_alibi_slopes
        and not params.use_qq_bias
        and params.q_scales is None
        and params.q.stride(2) == 1
        and params.out.stride(2) == 1
        and k.stride(3) == v.stride(3) == 1
        and k.stride(2) == v.stride(2) == params.head_size
        and k.stride(1) == v.stride(1)
        and k.stride(0) == params.block_size * k.stride(1)
        and v.stride(0) == params.block_size * v.stride(1)
        and k.shape[0] * params.block_size < 2**31
        and params.block_table.stride(1) == 1
        and params.seqused_k.is_contiguous()
        and (params.sinks is None or params.sinks.is_contiguous())
    )


def _unified_attention_decode_2h_gfx1250(params: _UAParams) -> bool:
    """Run the two-KV-head decode into params.out. False if the attn_decode_2h entry
    does not turn it on for this call."""
    config = get_unified_attention_config("attn_decode_2h", params, backend="gluon")
    streamk = config.get("STREAMK")
    if (
        streamk is not None
        and _decode_2h_streamk_kernel_gfx1250 is not None
        and params.num_seqs >= streamk["MIN_SEQS"]
        and _decode_2h_streamk_seq_block(params.num_seqs) <= _DECODE_2H_STREAMK_MAX_SEQS
    ):
        _unified_attention_decode_2h_streamk_gfx1250(params, streamk)
        return True
    producer = config.get("PRODUCER")
    if producer is None:
        return False

    tile_size = params.block_size
    rebalance = config.get("SPLIT_REBALANCE")
    segm_tiles = None
    if rebalance is not None and params.num_seqs >= rebalance["MIN_SEQS"]:
        # every segment covers the same number of tiles; a program covers a KV-head
        # pair, so the tiles count over pairs. The grid covers the block table's
        # width at MIN_TILES a segment: no sequence is longer than its table, and a
        # CUDA graph keeps its capture's grid while the context grows. The spare
        # segments exit at once.
        segm_tiles = _gfx12_split_rebalance_tiles(
            params.seqused_k,
            params.num_kv_heads // 2,
            tile_size,
            min_tiles=rebalance["MIN_TILES"],
            programs=rebalance["PROGRAMS"],
            max_tiles=rebalance["MAX_TILES"],
        )
        num_segments = triton.next_power_of_2(
            max(
                2,
                triton.cdiv(
                    params.block_table.shape[1] * params.block_size,
                    rebalance["MIN_TILES"] * tile_size,
                ),
            )
        )
    else:
        num_segments = int(config.get("NUM_SEGMENTS", 1))
    # the producer always splits; one segment takes the default path
    if num_segments < 2:
        return False

    shape = (params.num_tokens, params.num_query_heads, num_segments)
    dev = params.q.device
    segm_output = torch.empty(
        *shape, params.head_size_v, dtype=torch.float32, device=dev
    )
    segm_max = torch.empty(*shape, dtype=torch.float32, device=dev)
    segm_expsum = torch.empty(*shape, dtype=torch.float32, device=dev)
    _decode_2h_kernel_gfx1250[
        (params.num_kv_heads // 2, params.num_seqs, num_segments)
    ](
        segm_output,
        segm_max,
        segm_expsum,
        params.q,
        params.k,
        params.v,
        params.sinks,
        params.block_table,
        params.seqused_k,
        segm_tiles,
        params.softmax_scale,
        params.q_descale,
        params.k_descale,
        params.v_descale,
        params.k.shape[0] * params.block_size,
        params.k.stride(1),
        params.block_table.stride(0),
        params.q.stride(0),
        params.q.stride(1),
        NUM_QUERY_HEADS=params.num_query_heads,
        NUM_KV_HEADS=params.num_kv_heads,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        USE_SINKS=params.sinks is not None,
        NUM_STAGES=producer["NUM_STAGES"],
        NUM_WARPS=producer["num_warps"],
        num_warps=producer["num_warps"],
    )

    if segm_tiles is not None and is_reduce_split_rebalance_gluon_available(
        params, num_segments, "gluon"
    ):
        _reduce_segments_split_rebalance_gfx1250(
            params,
            segm_output,
            segm_max,
            segm_expsum,
            num_segments,
            tile_size,
            segm_tiles=segm_tiles,
        )
    elif is_reduce_gluon_available(params, num_segments, "gluon"):
        _reduce_segments_gfx1250(
            params,
            segm_output,
            segm_max,
            segm_expsum,
            num_segments,
            tile_size,
            segm_tiles=segm_tiles,
        )
    else:
        _reduce_segments_triton(
            params,
            segm_output,
            segm_max,
            segm_expsum,
            num_segments,
            tile_size,
            segm_tiles=segm_tiles,
        )
    return True


def _decode_2h_streamk_seq_block(num_seqs: int) -> int:
    """The stream-K kernel's SEQ_BLOCK: the sequence lengths it holds in registers."""
    return max(32, triton.next_power_of_2(num_seqs))


def _decode_2h_streamk_counters(dev, n: int) -> torch.Tensor:
    buf = _decode_2h_streamk_counter_bufs.get(dev)
    if buf is None or buf.numel() < n:
        if buf is not None:
            _decode_2h_streamk_retired_bufs.append(buf)
        buf = torch.zeros(max(n, 1 << 14), dtype=torch.int32, device=dev)
        _decode_2h_streamk_counter_bufs[dev] = buf
    return buf


def _unified_attention_decode_2h_streamk_gfx1250(params: _UAParams, row: dict):
    """The stream-K two-KV-head decode: PROGRAMS_PER_CU x CUs persistent programs take
    equal slices of all the sequences' pages, so the grid ends together. A (sequence,
    KV-head pair) cut by a slice boundary leaves fp32 partials; the program that
    completes it merges them and writes the output."""
    dev = params.q.device
    programs = row["PROGRAMS_PER_CU"] * params.num_sms
    counters = _decode_2h_streamk_counters(
        dev, (params.num_kv_heads // 2) * params.num_seqs
    )
    part_o = torch.empty(programs, 2, 16, 64, dtype=torch.float32, device=dev)
    part_ml = torch.empty(programs, 2, 2, 16, dtype=torch.float32, device=dev)
    out = params.out
    _decode_2h_streamk_kernel_gfx1250[(programs,)](
        out,
        part_o,
        part_ml,
        counters,
        params.q,
        params.k,
        params.v,
        params.sinks,
        params.block_table,
        params.seqused_k,
        params.softmax_scale,
        params.q_descale,
        params.k_descale,
        params.v_descale,
        params.output_scale,
        params.num_seqs,
        params.k.shape[0] * params.block_size,
        params.k.stride(1),
        params.block_table.stride(0),
        params.q.stride(0),
        params.q.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_KV_HEADS=params.num_kv_heads,
        USE_SINKS=params.sinks is not None,
        NUM_STAGES=row["NUM_STAGES"],
        NUM_WARPS=row["num_warps"],
        MIN_TILES=row["MIN_TILES"],
        SEQ_BLOCK=_decode_2h_streamk_seq_block(params.num_seqs),
        IS_FP8_OUT=(out.dtype == e4m3_dtype),
        FP8_MIN=torch.finfo(e4m3_dtype).min,
        FP8_MAX=torch.finfo(e4m3_dtype).max,
        MERGE_PIECES=row["MERGE_PIECES"],
        num_warps=row["num_warps"],
    )


def _unified_attention_gfx950(
    params: _UAParams,
    config: dict,
    BLOCK_M: int,
    TILE_SIZE: int,
    num_warps: int,
    NUM_SEGMENTS: int = 1,
    partial_acc=None,
    partial_m=None,
    partial_l=None,
):
    """Single launch site for the gfx950 gluon kernel.

    One kernel serves both grids: ALL_DECODE selects the decode program order
    and, when NUM_SEGMENTS > 1, a third grid axis over the KV split. A split
    launch writes fp32 partials instead of the output, which reduce_segments
    then merges. With a sliding window both carve only the window's tiles.

    With shuffled_kv_cache the caches must be in the layout shuffle_kv_cache
    produces (op_tests/triton_tests/attention/test_unified_attention.py):

    K = [num_blocks, num_kv_heads, head_size // W, block_size, W]
    V = [num_blocks, num_kv_heads, block_size // W, head_size, W],
      where
      W = 16 // element_size.

    The W run has to sit on each dot's reduction axis,
    so K groups head_size and V groups tokens. The triton backend reads the same
    layout off the cache shape.
    """
    BLOCK_Q = BLOCK_M // params.num_queries_per_kv
    assert BLOCK_Q >= 1

    if params.all_decode:
        total_query_blocks = params.num_seqs
        grid = (total_query_blocks, params.num_kv_heads)
    else:
        total_query_blocks = params.num_tokens // BLOCK_Q + params.num_seqs
        grid = (params.num_kv_heads, total_query_blocks)
    if NUM_SEGMENTS > 1:
        grid = grid + (NUM_SEGMENTS,)

    # k and v are both staged, twice over for a double buffer; drop to one
    # buffer rather than overrun LDS.
    NUM_BUFFERS = config["NUM_BUFFERS"]
    if 4 * TILE_SIZE * params.head_size * params.k.element_size() > _GFX950_LDS_BUDGET:
        NUM_BUFFERS = 1

    # buffer ops need the tensor to fit a 32-bit offset. k and v can be strided
    # views of one packed cache, so use the span of the view, not its size.
    MAX_INT32 = 2**31 - 1
    USE_LOAD_BUFFER_OP = (
        max(max_addressable_bytes(params.k), max_addressable_bytes(params.v))
        <= MAX_INT32
    )
    USE_STORE_BUFFER_OP = params.out.nelement() * params.out.element_size() <= MAX_INT32

    _unified_attention_kernel_gfx950[grid](
        query_ptr=params.q,
        key_cache_ptr=params.k,
        value_cache_ptr=params.v,
        sink_ptr=params.sinks,
        output_ptr=params.out,
        block_tables_ptr=params.block_table,
        seq_lens_ptr=params.seqused_k,
        query_start_len_ptr=params.cu_seqlens_q,
        query_stride_0=params.q.stride(0),
        query_stride_1=params.q.stride(1),
        output_stride_0=params.out.stride(0),
        output_stride_1=params.out.stride(1),
        k_descale_ptr=params.k_descale,
        v_descale_ptr=params.v_descale,
        q_descale_ptr=params.q_descale,
        out_scale_ptr=params.output_scale,
        USE_SINKS=(params.sinks is not None),
        SLIDING_WINDOW=params.sliding_window,
        BIDIRECTIONAL_QUERY_BLOCK=params.bidirectional_query_block,
        num_blocks=params.num_blocks,
        stride_k_cache_0=params.k.stride(0),
        stride_k_cache_1=params.k.stride(1),
        stride_k_cache_2=params.k.stride(2),
        stride_k_cache_3=params.k.stride(3),
        stride_v_cache_0=params.v.stride(0),
        stride_v_cache_1=params.v.stride(1),
        stride_v_cache_2=params.v.stride(2),
        stride_v_cache_3=params.v.stride(3),
        block_table_stride=params.block_table.stride(0),
        PRELOAD_PAGES=config.get("PRELOAD_PAGES", 0),
        PRELOAD_TABLE_STRIDE=(
            int(params.block_table.stride(0)) if config.get("PRELOAD_PAGES", 0) else 0
        ),
        USE_EXPLICIT_FMA=config.get("USE_EXPLICIT_FMA", False),
        num_seqs=params.num_seqs,
        SCALE=params.softmax_scale,
        SOFTCAP=params.softcap,
        USE_SOFTCAP=(params.softcap > 0),
        NUM_QUERY_HEADS=params.num_query_heads,
        NUM_KV_HEADS=params.num_kv_heads,
        BLOCK_SIZE=params.block_size,
        TILE_SIZE=TILE_SIZE,
        HEAD_SIZE=params.head_size,
        BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M,
        MFMA_DIM=config["MFMA_DIM"],
        ARCH_NAME=DEVICE_ARCH,
        waves_per_eu=config["waves_per_eu"],
        USE_LOAD_BUFFER_OP=USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP=USE_STORE_BUFFER_OP,
        num_warps=num_warps,
        ALL_DECODE=params.all_decode,
        CAUSAL=params.causal,
        # useful for debugging when needed
        REMOVE_INDIRECT_ACCESS=False,
        NUM_BUFFERS=NUM_BUFFERS,
        SHUFFLED_KV_CACHE=params.shuffled_kv_cache,
        KV_SHUFFLE_WIDTH=params.k_width,
        NUM_SPLITS=NUM_SEGMENTS,
        partial_m_ptr=partial_m,
        partial_l_ptr=partial_l,
        partial_acc_ptr=partial_acc,
        enable_fp_fusion=True,
    )


def _unified_attention_2d_gfx950(params: _UAParams):
    """Prefill and mixed batches: one program per (kv head, query block)."""

    config = get_unified_attention_config("attn_2d", params, backend="gluon")
    BLOCK_M = max(config["BLOCK_M"], triton.next_power_of_2(params.num_queries_per_kv))
    _unified_attention_gfx950(
        params,
        config,
        BLOCK_M=BLOCK_M,
        TILE_SIZE=config["TILE_SIZE"],
        num_warps=config["num_warps"],
    )


def _unified_attention_3d_gfx950(
    params: _UAParams,
    segm_output,
    segm_max,
    segm_expsum,
    NUM_SEGMENTS,
    TILE_SIZE,
):
    """Decode and split batches: one program per (query block, kv head[, KV split]).

    num_warps is not tuned directly here; BLOCK_M rows are split MFMA_DIM to a
    warp, so the warp count follows the query group the launch has to cover.
    """

    config = get_unified_attention_config("attn_3d", params, backend="gluon")
    MFMA_DIM = config["MFMA_DIM"]
    BLOCK_M = max(config["BLOCK_M"], triton.next_power_of_2(params.num_queries_per_kv))
    q_rows = triton.next_power_of_2(params.max_seqlen_q * params.num_queries_per_kv)
    if not params.all_decode and q_rows <= 128:
        # short queries: one block covers the sequence
        BLOCK_M = max(BLOCK_M, q_rows)
    # An unsplit launch that already leaves CUs idle can afford a wider query
    # block, which buys back the warps the missing split axis would have used.
    # Not in deterministic mode: whether CUs are idle depends on the batch.
    if (
        NUM_SEGMENTS == 1
        and not params.deterministic
        and params.num_2d_prgms <= 2 * params.num_sms
    ):
        BLOCK_M = max(config.get("WIDE_BLOCK_M_MULT", 1) * MFMA_DIM, BLOCK_M)

    split = NUM_SEGMENTS > 1
    _unified_attention_gfx950(
        params,
        config,
        BLOCK_M=BLOCK_M,
        TILE_SIZE=TILE_SIZE,
        num_warps=BLOCK_M // MFMA_DIM,
        NUM_SEGMENTS=NUM_SEGMENTS,
        partial_acc=segm_output if split else None,
        partial_m=segm_max if split else None,
        partial_l=segm_expsum if split else None,
    )
