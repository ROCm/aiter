# The kernels in this file are adapted from vLLM:
# https://github.com/vllm-project/vllm/blob/main/vllm/attention/ops/triton_unified_attention.py
import math

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.mla import (
    _mla_decode_fwd_kernel as triton_mla_decode_fwd_kernel,
)
from aiter.ops.triton._triton_kernels.attention.mla import (
    _mla_decode_fwd_reduce_kernel as triton_mla_decode_fwd_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.attention.mla import (
    _mla_prefill_fwd_kernel as triton_mla_prefill_fwd_kernel,
)
from aiter.ops.triton.utils.device_info import get_num_sms

try:
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.mla import (
        _mla_decode_fwd_kernel as gluon_mla_decode_fwd_kernel,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.mla import (
        _mla_decode_fwd_kernel_non_pipelined as gluon_mla_decode_fwd_kernel_non_pipelined,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.mla import (
        _mla_decode_fwd_reduce_kernel as gluon_mla_decode_fwd_reduce_kernel,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.mla import (
        _mla_prefill_fwd_kernel_non_pipelined as gluon_mla_prefill_fwd_kernel_non_pipelined,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.mla_decode_h128_fp8_partitioned_lds import (
        mla_decode_h128_fp8_partitioned_lds as gluon_mla_decode_h128_fp8_partitioned_lds,
    )
except:  # noqa: E722
    gluon_mla_prefill_fwd_kernel_non_pipelined = None
    gluon_mla_decode_fwd_kernel_non_pipelined = None
    gluon_mla_decode_fwd_kernel = None
    gluon_mla_decode_fwd_reduce_kernel = None
    gluon_mla_decode_h128_fp8_partitioned_lds = None

from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)
from aiter.ops.triton.utils.types import e4m3_dtype

DEVICE_ARCH = arch_info.get_arch()
IS_DEVICE_ARCH_GFX12 = DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
WARP_SIZE = 32 if IS_DEVICE_ARCH_GFX12 else 64


def select_2d_config(
    block_size,
    head_size,
    max_seqlen_k,
    num_queries_per_kv,
    num_2d_prgms,
):
    TILE_SIZE = block_size
    num_stages_2d = 1
    num_warps = 8

    return {
        "TILE_SIZE": TILE_SIZE,
        "num_warps": num_warps,
        "num_stages": num_stages_2d,
        "waves_per_eu": 1,
    }


def select_3d_config(
    block_size,
    max_seqlen_k,
    target_num_prgms,
    num_2d_prgms,
    q_dtype,
    kv_dtype,
    shuffled_kv_cache,
    BLOCK_M,
):
    attn_num_warps = 2
    reduce_num_warps = 2
    attn_waves_per_eu = 1
    reduce_waves_per_eu = 2
    num_segments = 0
    TILE_SIZE = block_size
    seg_cap = 128
    tuned = None
    if IS_DEVICE_ARCH_GFX12:
        # If we cannot infer max_seqlen_k during graph capture
        maybe_guess_max_seqlen_k = 128000 if max_seqlen_k == 0 else max_seqlen_k
        if BLOCK_M > 32:
            attn_num_warps = 4
        reduce_num_warps = 4
        attn_waves_per_eu = 1
        # Apply measured reduce occupancy when this dispatch arch has a config;
        # otherwise retain the selector's default.
        cfg_dir = resolve_config_dir(
            "attention", "MLA-DECODE", backend="gluon", arch=DEVICE_ARCH
        )
        table = load_config_json(f"{cfg_dir}/DEFAULT.json", required=False)
        if table is not None:
            reduce_waves_per_eu = table.get(
                "triton_mla_decode_fwd_reduce_kernel", {}
            ).get("waves_per_eu", reduce_waves_per_eu)
        if shuffled_kv_cache and kv_dtype == torch.uint8:
            assert (
                block_size == 128
            ), "Only block_size == 128 is supported for FP4 KV cache"

        occ = attn_waves_per_eu * 4 // attn_num_warps
        MAX_SEGMENTS = max(1, math.ceil(maybe_guess_max_seqlen_k / TILE_SIZE))
        num_segments = max(1, target_num_prgms // 4 * occ // max(1, num_2d_prgms))
        num_segments = min(MAX_SEGMENTS, num_segments)
        num_segments = triton.next_power_of_2(num_segments)
    else:
        # Tuned split-KV launch values, per KV cache dtype. Only archs and KV
        # dtypes with a tuned entry use them.
        tuned = load_config_json(
            f"{resolve_config_dir('attention', 'MLA_DECODE')}/DEFAULT.json",
            required=False,
        )
        if tuned is not None:
            tuned = tuned.get(str(kv_dtype).removeprefix("torch."))
        if tuned is not None:
            # Optional per-tile override: {block_size: {BLOCK_M: num_warps}}.
            attn_num_warps = (
                tuned["attn"]
                .get("num_warps_by_block_size_block_m", {})
                .get(str(block_size), {})
                .get(str(BLOCK_M), tuned["attn"]["num_warps"])
            )
            seg_cap = tuned["attn"]["MAX_SEGMENTS"]

    MAX_SEGMENTS = min(128, math.ceil(max_seqlen_k / TILE_SIZE))
    if num_segments == 0:
        num_segments = math.ceil(target_num_prgms / num_2d_prgms) * 2
        num_segments = min(num_segments, MAX_SEGMENTS)
        num_segments = triton.next_power_of_2(num_segments)
        num_segments = min(num_segments, seg_cap)
        MIN_SEGMENTS = max(8, num_segments)
        num_segments = max(num_segments, MIN_SEGMENTS)

        if num_segments == MIN_SEGMENTS:
            reduce_num_warps = 1
        if tuned is not None:
            # The reduce kernel holds a [NUM_SEGMENTS, KV_LORA_RANK] fp32 tile.
            # One warp spills it to scratch from 16 segments, much more from 32.
            # Use the per-segment-count value if listed, else the tuned default.
            reduce_num_warps = (
                tuned["reduce"]
                .get("num_warps_by_num_segments", {})
                .get(str(num_segments), tuned["reduce"]["num_warps"])
            )

    attn_config = {
        "TILE_SIZE": TILE_SIZE,
        "NUM_SEGMENTS_PER_SEQ": num_segments,
        "num_warps": attn_num_warps,
        "waves_per_eu": attn_waves_per_eu,
        "num_stages": (
            2 if DEVICE_ARCH in ("gfx1250", "gfx1250-strict", "gfx950") else 1
        ),
    }
    reduce_config = {
        "TILE_SIZE": TILE_SIZE,
        "NUM_SEGMENTS_PER_SEQ": num_segments,
        "num_warps": reduce_num_warps,
        "waves_per_eu": reduce_waves_per_eu,
        "num_stages": 1,
    }
    return attn_config, reduce_config


def mla_prefill_fwd(
    q,  # [num_tokens_per_seq * num_seqs, num_query_heads, qk_lora_rank + qk_rope_head_dim]
    kv_buffer,  # [num_blocks, block_size, num_kv_heads, qk_lora_rank + qk_rope_head_dim]
    out,
    cu_seqlens_q,  # [num_seqs + 1]
    seqused_k,  # [num_seqs]
    max_seqlen_kv: int,
    block_tables,  # [batch_size, max_num_blocks_per_seq]
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    causal: bool,
    q_descale,
    kv_descale,
    out_scale=None,
    shuffled_kv_cache: bool = False,
):
    assert causal, "Only causal attention is supported"
    assert (
        not shuffled_kv_cache
    ), "Shuffled kv cache is not supported in mla_prefill_fwd"

    _total_num_tokens, num_query_heads, qk_head_dim = q.shape
    _num_blocks, block_size, num_kv_heads, _ = kv_buffer.shape
    num_seqs = len(seqused_k)
    num_queries_per_kv = num_query_heads // num_kv_heads
    q_dtype = q.dtype
    kv_buffer_dtype = kv_buffer.dtype
    K_WIDTH = 16 if kv_buffer_dtype == e4m3_dtype else 8
    QUERY_DTYPE = "fp8" if q_dtype == e4m3_dtype else "bf16"
    KV_CACHE_DTYPE = "fp8" if kv_buffer_dtype == e4m3_dtype else "bf16"

    assert (
        kv_lora_rank + qk_rope_head_dim == qk_head_dim
    ), "qk_head_dim must be equal to kv_lora_rank + qk_rope_head_dim"

    # BLOCK_M = 128
    BLOCK_M = 16
    BLOCK_Q = BLOCK_M // num_queries_per_kv
    assert BLOCK_Q >= 1 or (num_queries_per_kv > BLOCK_M)
    BLOCK_Q = max(BLOCK_Q, 1)
    # When num_queries_per_kv > BLOCK_M the query heads of a single KV head do
    # not fit into one BLOCK_M tile, so we split them across NUM_HEAD_BLOCKS
    # blocks along the head dimension.
    NUM_HEAD_BLOCKS = (num_queries_per_kv + BLOCK_M - 1) // BLOCK_M
    # Ideally we would launch with kernel with:
    # \sum_i[ceil(query_len[i] / BLOCK_Q)] blocks.
    # However, it is slow to realize the query_lens on cpu.
    # Instead we use upper-bound:
    # \sum_i[ceil(query_len[i] / BLOCK_Q)]
    #   <= \sum_i[floor(query_len[i] / BLOCK_Q) + 1]
    #    = \sum_i[floor(query_len[i] / BLOCK_Q)] + num_seqs
    #   <= floor(\sum_i(query_len[i]) / BLOCK_Q) + num_seqs
    #    = floor(q.shape[0] / BLOCK_Q) + num_seqs
    # cu_count = get_num_sms()
    total_num_q_blocks = (q.shape[0] // BLOCK_Q + num_seqs) * NUM_HEAD_BLOCKS
    num_2d_prgms = total_num_q_blocks * num_kv_heads
    # if batch contains a prefill
    attn_config = select_2d_config(
        block_size,
        kv_lora_rank,
        max_seqlen_kv,
        num_queries_per_kv,
        num_2d_prgms,
    )

    if IS_DEVICE_ARCH_GFX12:
        gluon_mla_prefill_fwd_kernel_non_pipelined[(num_kv_heads, total_num_q_blocks)](
            output_ptr=out,
            query_ptr=q,
            kv_buffer_ptr=kv_buffer,
            block_tables_ptr=block_tables,
            seq_lens_ptr=seqused_k,
            SCALE=softmax_scale,
            q_scale_ptr=q_descale,
            kv_scale_ptr=kv_descale,
            out_scale_ptr=out_scale,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            block_tables_stride=block_tables.stride(0),
            query_stride_0=q.stride(0),
            query_stride_1=q.stride(1),
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            KV_LORA_RANK=kv_lora_rank,
            QK_ROPE_HEAD_DIM=qk_rope_head_dim,
            stride_kv_buffer_0=kv_buffer.stride(0),
            stride_kv_buffer_1=kv_buffer.stride(1),
            stride_kv_buffer_2=kv_buffer.stride(2),
            stride_kv_buffer_3=kv_buffer.stride(3),
            query_start_len_ptr=cu_seqlens_q,
            num_seqs=num_seqs,
            BLOCK_Q=BLOCK_Q,
            BLOCK_M=BLOCK_M,
            NUM_HEAD_BLOCKS=NUM_HEAD_BLOCKS,
            WARP_SIZE=WARP_SIZE,
            QUERY_DTYPE=QUERY_DTYPE,
            KV_CACHE_DTYPE=KV_CACHE_DTYPE,
            K_WIDTH=K_WIDTH,
            **attn_config,
        )
    else:
        triton_mla_prefill_fwd_kernel[(num_kv_heads, total_num_q_blocks)](
            output_ptr=out,
            query_ptr=q,
            kv_buffer_ptr=kv_buffer,
            block_tables_ptr=block_tables,
            seq_lens_ptr=seqused_k,
            scale=softmax_scale,
            q_scale_ptr=q_descale,
            kv_scale_ptr=kv_descale,
            out_scale_ptr=out_scale,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            block_tables_stride=block_tables.stride(0),
            query_stride_0=q.stride(0),
            query_stride_1=q.stride(1),
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            KV_LORA_RANK=kv_lora_rank,
            QK_ROPE_HEAD_DIM=qk_rope_head_dim,
            stride_kv_buffer_0=kv_buffer.stride(0),
            stride_kv_buffer_1=kv_buffer.stride(1),
            stride_kv_buffer_2=kv_buffer.stride(2),
            stride_kv_buffer_3=kv_buffer.stride(3),
            query_start_len_ptr=cu_seqlens_q,
            num_seqs=num_seqs,
            BLOCK_Q=BLOCK_Q,
            BLOCK_M=BLOCK_M,
            NUM_HEAD_BLOCKS=NUM_HEAD_BLOCKS,
            **attn_config,
        )
    return out


def _pipelined_unshuffled_lds_bytes(
    block_size,
    block_m,
    kv_lora_rank,
    qk_rope_head_dim,
    kv_elem_size,
    q_elem_size,
    num_stages=2,
    q_from_lds=False,
):
    # num_stages TDM stages of KV, whose LoRA and RoPE rows are each padded by
    # 16 bytes, plus the Q tile, whose LoRA and RoPE rows are each padded by 8
    # elements, or by 16 when the kernel reads Q from LDS inside the loop.
    kv_row = (kv_lora_rank + qk_rope_head_dim) * kv_elem_size + 2 * 16
    q_pad = 16 if q_from_lds else 8
    q_row = (kv_lora_rank + qk_rope_head_dim + 2 * q_pad) * q_elem_size
    return num_stages * block_size * kv_row + block_m * q_row


def _tuned_decode_config(
    kernel, query_dtype, kv_cache_dtype, num_queries_per_kv, num_seqs, max_seqlen_kv
):
    """Measured overrides of select_3d_config's attention config, keyed on query
    heads per KV head (H), sequences (B) and max_seqlen_kv (KV). Empty where
    nothing was measured. Only the 96-CU gfx1250 tree has a table."""
    cfg_dir = resolve_config_dir(
        "attention", "MLA-DECODE", backend="gluon", arch=DEVICE_ARCH
    )
    table = load_config_json(f"{cfg_dir}/DEFAULT.json", required=False)
    if table is None:
        return {}
    # Zero means max_seqlen_kv is unknown (graph capture), not a short context.
    # The kernel reads each sequence length at run time. Thus the table can
    # supply the entry of a fixed KV, if the arch's table gives that KV.
    if max_seqlen_kv == 0:
        max_seqlen_kv = table.get("unknown_max_seqlen_kv", {}).get("KV", 0)
        if max_seqlen_kv == 0:
            return {}
    entries = table.get(kernel, {}).get(f"{query_dtype}_{kv_cache_dtype}")
    if entries is None:
        return {}
    return select_leq_config(
        entries,
        axes=("H", "B", "KV"),
        H=num_queries_per_kv,
        B=num_seqs,
        KV=max_seqlen_kv,
    )


def _fits_int32_offsets(tensor):
    # Kernels receive a pointer to the view origin, so storage_offset is not
    # part of the relative index. numel alone does not bound a strided view.
    strides = tensor.stride()
    return (
        all(0 <= stride < 2**31 for stride in strides)
        and sum((size - 1) * stride for size, stride in zip(tensor.shape, strides))
        < 2**31
    )


def mla_decode_fwd(
    q,  # [num_tokens_per_seq * num_seqs, num_query_heads, qk_lora_rank + qk_rope_head_dim]
    kv_buffer,  # [num_blocks, block_size, num_kv_heads, qk_lora_rank + qk_rope_head_dim]
    out,
    cu_seqlens_q,  # [num_seqs + 1]
    seqused_k,  # [num_seqs]
    max_seqlen_kv: int,
    block_tables,  # [batch_size, max_num_blocks_per_seq]
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    causal: bool,
    q_descale,
    kv_descale,
    q_scales=None,
    out_scale=None,
    shuffled_kv_cache: bool = False,
    skip_reduce: bool = False,
    pages_per_block: int = 1,
):
    assert causal, "Only causal attention is supported"
    q_dtype = q.dtype
    kv_buffer_dtype = kv_buffer.dtype
    total_num_tokens, num_query_heads, qk_head_dim = q.shape

    BLOCK_SCALES_SIZE = 16
    if q_dtype == torch.uint8:
        # A4W4
        assert q_scales is not None and q_scales.dtype == e4m3_dtype
        qk_head_dim = qk_head_dim * 2
        QUERY_DTYPE = "nvfp4"
    elif q_dtype == e4m3_dtype:
        QUERY_DTYPE = "fp8"
    else:
        QUERY_DTYPE = "bf16"

    if kv_buffer_dtype == torch.uint8:
        # A8W4 A4W4
        assert IS_DEVICE_ARCH_GFX12, "FP4 KV cache is only supported on GFX12"
        KV_CACHE_DTYPE = "nvfp4"
    elif kv_buffer_dtype == e4m3_dtype:
        KV_CACHE_DTYPE = "fp8"
    else:
        KV_CACHE_DTYPE = "bf16"

    SCALE_K_WIDTH_LORA = 0
    SCALE_K_WIDTH_ROPE = 0
    if shuffled_kv_cache:
        SCALE_K_WIDTH_LORA = 4
        SCALE_K_WIDTH_ROPE = 4
        if kv_buffer_dtype == torch.uint8:
            num_blocks, num_kv_heads, block_size, _ = kv_buffer.shape
            K_WIDTH = 16
            SCALE_K_LORA = kv_lora_rank // 16
            SCALE_K_ROPE = qk_rope_head_dim // 16
            SCALE_K_WIDTH_LORA = (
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
            num_blocks, num_kv_heads, block_size, _ = kv_buffer.shape
            K_WIDTH = 16 if kv_buffer_dtype == e4m3_dtype else 8
    else:
        num_blocks, block_size, num_kv_heads, _ = kv_buffer.shape
        K_WIDTH = 16 if kv_buffer_dtype == e4m3_dtype else 8

    page_kwargs = {}
    if pages_per_block != 1:
        assert IS_DEVICE_ARCH_GFX12 and not shuffled_kv_cache
        assert pages_per_block > 1 and block_size % pages_per_block == 0
        block_size //= pages_per_block
        num_blocks *= pages_per_block
        page_kwargs["PAGES_PER_BLOCK"] = pages_per_block

    num_seqs = len(seqused_k)
    num_tokens_per_seq = total_num_tokens // num_seqs
    num_queries_per_kv = num_query_heads // num_kv_heads

    assert (
        kv_lora_rank + qk_rope_head_dim == qk_head_dim
    ), "qk_head_dim must be equal to kv_lora_rank + qk_rope_head_dim"

    MAX_BLOCK_M = 128 if kv_buffer_dtype == e4m3_dtype else 64
    if num_queries_per_kv <= 16:
        BLOCK_M = 16
    else:
        BLOCK_M = min(triton.next_power_of_2(num_queries_per_kv), MAX_BLOCK_M)
    BLOCK_Q = BLOCK_M // num_queries_per_kv
    assert BLOCK_Q >= 1 or (num_queries_per_kv > BLOCK_M)
    BLOCK_Q = max(BLOCK_Q, 1)
    NUM_HEAD_BLOCKS = (num_queries_per_kv + BLOCK_M - 1) // BLOCK_M
    cu_count = get_num_sms()
    target_num_prgms = cu_count * 4
    ALL_DECODE = num_tokens_per_seq == 1
    if ALL_DECODE:
        total_num_q_blocks = num_seqs * NUM_HEAD_BLOCKS
    else:
        total_num_q_blocks = (
            ((num_tokens_per_seq + BLOCK_Q - 1) // BLOCK_Q) * num_seqs * NUM_HEAD_BLOCKS
        )
    num_2d_prgms = total_num_q_blocks * num_kv_heads
    # if batch contains a prefill

    attn_config, reduce_config = select_3d_config(
        block_size,
        max_seqlen_kv,
        target_num_prgms,
        num_2d_prgms,
        q_dtype,
        kv_buffer_dtype,
        shuffled_kv_cache,
        BLOCK_M,
    )

    selected_num_segments = attn_config["NUM_SEGMENTS_PER_SEQ"]
    use_lds_pipeline = (
        DEVICE_ARCH in ("gfx1250", "gfx1250-strict")
        and ALL_DECODE
        and total_num_tokens == num_seqs
        and shuffled_kv_cache
        and QUERY_DTYPE == "fp8"
        and KV_CACHE_DTYPE == "fp8"
        and kv_lora_rank == 512
        and qk_rope_head_dim == 64
        and block_size == 64
        and num_query_heads == 128 * num_kv_heads
        and NUM_HEAD_BLOCKS == 1
        and (
            selected_num_segments == 1
            # Zero means unknown, not a short context. Preserve partial-output
            # semantics when skip_reduce requests multiple segments.
            or (not skip_reduce and 0 < max_seqlen_kv <= 3 * block_size)
        )
        and q_scales is None
        and q.stride(2) == 1
        and kv_buffer.stride(3) == 1
        and 0 < kv_buffer.stride(1) < 2**31
        and num_blocks * num_kv_heads < 2**31
        and out.stride(2) == 1
        and block_tables.stride(1) == 1
        and _fits_int32_offsets(q)
        and _fits_int32_offsets(out)
        and _fits_int32_offsets(block_tables)
    )
    # Within the LDS-pipeline envelope, one KV head with BF16 output and no output
    # scale runs the partitioned-LDS kernel; the rest stays on _mla_decode_fwd_kernel.
    if (
        use_lds_pipeline
        and gluon_mla_decode_h128_fp8_partitioned_lds is not None
        and num_kv_heads == 1
        and out.dtype == torch.bfloat16
        and out_scale is None
        and q_descale is not None
        and kv_descale is not None
    ):
        return gluon_mla_decode_h128_fp8_partitioned_lds(
            q,
            kv_buffer,
            out,
            seqused_k,
            block_tables,
            softmax_scale,
            q_descale,
            kv_descale,
        )
    # The pipelined kernel reads unshuffled pages as tiles of one flat token
    # table. Multi-token decode stays on the non-pipelined kernel: the pipelined
    # epilogue always processes a tile, even in a segment past a query's prefix.
    use_pipelined_unshuffled = (
        IS_DEVICE_ARCH_GFX12
        and not shuffled_kv_cache
        # Strided blocks (pages_per_block > 1) are read by the non-pipelined kernel only.
        and pages_per_block == 1
        and ALL_DECODE
        and KV_CACHE_DTYPE in ("bf16", "fp8")
        and block_size in (64, 128)
        and q.stride(2) == 1
        and out.stride(2) == 1
        and block_tables.stride(1) == 1
        and kv_buffer.stride(3) == 1
        and kv_buffer.stride(0) == block_size * kv_buffer.stride(1)
        and (
            num_kv_heads == 1 or kv_buffer.stride(2) == kv_lora_rank + qk_rope_head_dim
        )
        and num_blocks * block_size < 2**31
        # Leave headroom in gfx1250's 320 KB LDS for layout-conversion scratch.
        and _pipelined_unshuffled_lds_bytes(
            block_size,
            BLOCK_M,
            kv_lora_rank,
            qk_rope_head_dim,
            kv_buffer.element_size(),
            q.element_size(),
        )
        <= 256 * 1024
    )
    use_bf16_partial_output = False
    if use_pipelined_unshuffled:
        tuned = _tuned_decode_config(
            "pipelined_unshuffled",
            QUERY_DTYPE,
            KV_CACHE_DTYPE,
            num_queries_per_kv,
            num_seqs,
            max_seqlen_kv,
        )
        # The keys below apply only to page 64, rank 512 and RoPE 64.
        # Other geometries keep NUM_SEGMENTS_PER_SEQ and the default path.
        exact_num_segments = tuned.pop("EXACT_NUM_SEGMENTS_PER_SEQ", 0)
        use_bf16_partial_output = bool(tuned.pop("USE_BF16_PARTIAL_OUTPUT", False))
        if (block_size, kv_lora_rank, qk_rope_head_dim) != (64, 512, 64):
            for key in (
                "FUSED_P_ALPHA_LDS_EXCHANGE",
                "PREFETCH_KV_BEFORE_Q_LOAD",
                "A16W8_FP8_WMMA_SPLIT",
            ):
                tuned.pop(key, None)
            exact_num_segments, use_bf16_partial_output = 0, False
        if exact_num_segments:
            tuned["NUM_SEGMENTS_PER_SEQ"] = exact_num_segments
        # skip_reduce returns the partials to the caller, so keep them FP32.
        use_bf16_partial_output = use_bf16_partial_output and not skip_reduce
        # Overrides may increase stages or Q padding even when the heuristic fits.
        # Reject the whole override before changing tiles or either segment count.
        if (
            _pipelined_unshuffled_lds_bytes(
                block_size,
                tuned.get("BLOCK_M", BLOCK_M),
                kv_lora_rank,
                qk_rope_head_dim,
                kv_buffer.element_size(),
                q.element_size(),
                tuned.get("num_stages", attn_config["num_stages"]),
                tuned.get("Q_FROM_LDS", attn_config.get("Q_FROM_LDS", False)),
            )
            > 256 * 1024
        ):
            tuned = {}
            exact_num_segments, use_bf16_partial_output = 0, False
        if "BLOCK_M" in tuned:
            # A smaller head tile needs less LDS, so the gate above still holds.
            assert (
                tuned["BLOCK_M"] <= BLOCK_M
            ), f"tuned BLOCK_M {tuned['BLOCK_M']} exceeds the default {BLOCK_M}"
            BLOCK_M = tuned.pop("BLOCK_M")
            BLOCK_Q = max(BLOCK_M // num_queries_per_kv, 1)
            NUM_HEAD_BLOCKS = (num_queries_per_kv + BLOCK_M - 1) // BLOCK_M
            total_num_q_blocks = num_seqs * NUM_HEAD_BLOCKS
        # A16W8_FP8_WMMA_SPLIT puts the lo split parts in the padding rows 8-15
        # of a 16-row tile: valid only for A16W8, one query token per sequence,
        # and 8 query heads per KV head.
        if tuned.get("A16W8_FP8_WMMA_SPLIT") and not (
            QUERY_DTYPE == "bf16"
            and KV_CACHE_DTYPE == "fp8"
            and total_num_tokens == num_seqs
            and BLOCK_M == 16
            and num_query_heads == 8 * num_kv_heads
            and tuned.get("PREFETCH_KV_BEFORE_Q_LOAD")
            and tuned.get("num_stages", attn_config["num_stages"]) == 2
        ):
            tuned.pop("A16W8_FP8_WMMA_SPLIT")
        if "NUM_SEGMENTS_PER_SEQ" in tuned:
            # EXACT_NUM_SEGMENTS_PER_SEQ keeps its count. Else use a power of 2.
            # The reduce kernel pads its segment aranges to a power of 2.
            num_segments = tuned["NUM_SEGMENTS_PER_SEQ"]
            # An unknown length (zero) gives no limit. Splits after the end of
            # a sequence do not run, and the reduce does not read them.
            if max_seqlen_kv > 0:
                num_segments = min(num_segments, triton.cdiv(max_seqlen_kv, block_size))
            tuned["NUM_SEGMENTS_PER_SEQ"] = (
                num_segments
                if exact_num_segments
                else triton.next_power_of_2(num_segments)
            )
            reduce_config["NUM_SEGMENTS_PER_SEQ"] = tuned["NUM_SEGMENTS_PER_SEQ"]
        attn_config.update(tuned)
        assert (
            _pipelined_unshuffled_lds_bytes(
                block_size,
                BLOCK_M,
                kv_lora_rank,
                qk_rope_head_dim,
                kv_buffer.element_size(),
                q.element_size(),
                attn_config["num_stages"],
                attn_config.get("Q_FROM_LDS", False),
            )
            <= 256 * 1024
        ), f"tuned config {tuned} exceeds the pipelined kernel's LDS budget"
        selected_num_segments = attn_config["NUM_SEGMENTS_PER_SEQ"]
    NUM_SEGMENTS = 1 if use_lds_pipeline else selected_num_segments
    if NUM_SEGMENTS > 1:
        segm_output = torch.empty(
            total_num_tokens,
            num_query_heads,
            NUM_SEGMENTS,
            triton.next_power_of_2(kv_lora_rank),
            # USE_BF16_PARTIAL_OUTPUT: store BF16 partial outputs.
            dtype=torch.bfloat16 if use_bf16_partial_output else torch.float32,
            device=q.device,
        )
        segm_max = torch.empty(
            total_num_tokens,
            num_query_heads,
            NUM_SEGMENTS,
            dtype=torch.float32,
            device=q.device,
        )
        segm_expsum = torch.empty(
            total_num_tokens,
            num_query_heads,
            NUM_SEGMENTS,
            dtype=torch.float32,
            device=q.device,
        )
    else:
        segm_output = out
        segm_max = out  # dummy ptr
        segm_expsum = out  # dummy ptr

    if use_lds_pipeline:
        attn_config.update(
            NUM_SEGMENTS_PER_SEQ=1,
            num_warps=4,
            num_stages=4,
            waves_per_eu=1,
            USE_LDS_PIPELINE=True,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            # TDM needs aligned BF16 rows. Other output views use direct stores.
            TDM_STORE=(
                out.dtype == torch.bfloat16
                and out.data_ptr() % 16 == 0
                and out.stride(0) % 8 == 0
                and out.stride(1) % 8 == 0
            ),
        )
    if IS_DEVICE_ARCH_GFX12:
        if shuffled_kv_cache or use_pipelined_unshuffled:
            impl = gluon_mla_decode_fwd_kernel
        else:
            impl = gluon_mla_decode_fwd_kernel_non_pipelined

        impl[(total_num_q_blocks, num_kv_heads, NUM_SEGMENTS)](
            segm_output_ptr=segm_output,
            segm_max_ptr=segm_max,
            segm_expsum_ptr=segm_expsum,
            query_ptr=q,
            query_scales_ptr=q_scales,
            kv_buffer_ptr=kv_buffer,
            block_tables_ptr=block_tables,
            seq_lens_ptr=seqused_k,
            SCALE=softmax_scale,
            q_scale_ptr=q_descale,
            kv_scale_ptr=kv_descale,
            out_scale_ptr=(
                out_scale if (out_scale is not None and NUM_SEGMENTS == 1) else None
            ),
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            block_tables_stride=block_tables.stride(0),
            query_stride_0=q.stride(0),
            query_stride_1=q.stride(1),
            query_scales_stride_0=q_scales.stride(0) if q_scales is not None else 0,
            query_scales_stride_1=q_scales.stride(1) if q_scales is not None else 0,
            KV_LORA_RANK=kv_lora_rank,
            QK_ROPE_HEAD_DIM=qk_rope_head_dim,
            stride_kv_buffer_0=kv_buffer.stride(0),
            stride_kv_buffer_1=kv_buffer.stride(1),
            stride_kv_buffer_2=kv_buffer.stride(2),
            stride_kv_buffer_3=kv_buffer.stride(3),
            query_start_len_ptr=cu_seqlens_q,
            num_tokens_per_seq=num_tokens_per_seq,
            num_blocks=num_blocks,
            WARP_SIZE=WARP_SIZE,
            BLOCK_Q=BLOCK_Q,
            BLOCK_M=BLOCK_M,
            ALL_DECODE=ALL_DECODE,
            SHUFFLED_KV_CACHE=shuffled_kv_cache,
            K_WIDTH=K_WIDTH,
            SCALE_K_WIDTH_LORA=SCALE_K_WIDTH_LORA,
            SCALE_K_WIDTH_ROPE=SCALE_K_WIDTH_ROPE,
            QUERY_DTYPE=QUERY_DTYPE,
            KV_CACHE_DTYPE=KV_CACHE_DTYPE,
            BLOCK_SCALES_SIZE=BLOCK_SCALES_SIZE,
            NUM_HEAD_BLOCKS=NUM_HEAD_BLOCKS,
            **page_kwargs,
            **attn_config,
        )
    else:
        triton_mla_decode_fwd_kernel[(total_num_q_blocks, num_kv_heads, NUM_SEGMENTS)](
            segm_output_ptr=segm_output,
            segm_max_ptr=segm_max,
            segm_expsum_ptr=segm_expsum,
            query_ptr=q,
            query_scales_ptr=q_scales,
            kv_buffer_ptr=kv_buffer,
            block_tables_ptr=block_tables,
            seq_lens_ptr=seqused_k,
            scale=softmax_scale,
            q_scale_ptr=q_descale,
            kv_scale_ptr=kv_descale,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            block_tables_stride=block_tables.stride(0),
            query_stride_0=q.stride(0),
            query_stride_1=q.stride(1),
            query_scales_stride_0=q_scales.stride(0) if q_scales is not None else 0,
            query_scales_stride_1=q_scales.stride(1) if q_scales is not None else 0,
            KV_LORA_RANK=kv_lora_rank,
            QK_ROPE_HEAD_DIM=qk_rope_head_dim,
            stride_kv_buffer_0=kv_buffer.stride(0),
            stride_kv_buffer_1=kv_buffer.stride(1),
            stride_kv_buffer_2=kv_buffer.stride(2),
            stride_kv_buffer_3=kv_buffer.stride(3),
            query_start_len_ptr=cu_seqlens_q,
            num_tokens_per_seq=num_tokens_per_seq,
            BLOCK_Q=BLOCK_Q,
            BLOCK_M=BLOCK_M,
            NUM_HEAD_BLOCKS=NUM_HEAD_BLOCKS,
            ALL_DECODE=ALL_DECODE,
            SHUFFLED_KV_CACHE=shuffled_kv_cache,
            IS_Q_FP8=(q_dtype == e4m3_dtype),
            IS_KV_FP8=(kv_buffer_dtype == e4m3_dtype),
            **attn_config,
        )

    if NUM_SEGMENTS == 1:
        return segm_output
    elif skip_reduce:
        return segm_output, segm_max, segm_expsum

    # Temporarily disable gluon reduce kernel, optimize later
    # if IS_DEVICE_ARCH_GFX12:
    #     _reduce_kernel = gluon_mla_decode_fwd_reduce_kernel
    # else:
    #     _reduce_kernel = triton_mla_decode_fwd_reduce_kernel

    _reduce_kernel = triton_mla_decode_fwd_reduce_kernel

    _reduce_kernel[(total_num_tokens, num_query_heads)](
        output_ptr=out,
        segm_output_ptr=segm_output,
        segm_max_ptr=segm_max,
        segm_expsum_ptr=segm_expsum,
        seq_lens_ptr=seqused_k,
        out_scale_ptr=out_scale,
        num_seqs=num_seqs,
        num_query_heads=num_query_heads,
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        block_tables_stride=block_tables.stride(0),
        num_tokens_per_seq=num_tokens_per_seq,
        total_num_tokens=total_num_tokens,
        KV_LORA_RANK=kv_lora_rank,
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=BLOCK_Q,
        ALL_DECODE=ALL_DECODE,
        NUM_SEGMENTS_POW2=triton.next_power_of_2(reduce_config["NUM_SEGMENTS_PER_SEQ"]),
        **reduce_config,
    )
    return out
