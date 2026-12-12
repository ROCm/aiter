import functools
import sys
import warnings

import torch
import triton

from aiter.ops.triton.attention.pa_decode import paged_attention_decode
from aiter.ops.triton.utils.types import torch_to_triton_dtype
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    get_dtype_bytes,
    get_model_configs,
    print_vgpr,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)


def input_helper(
    B,
    H_Q,
    H_KV,
    D,
    KV_BLK_SZ,
    SEQ_LEN,
    dtype,
    kv_cache_dtype,
    output_type,
    num_blocks=4,
    layout="plain",
    D_V=None,
):
    """Helper function to generate input tensors for paged attention testing.

    ``D_V`` is the value head size (default ``D``); the output uses it too.
    ``layout`` selects the KV cache layout;
    - "vllm"
        K: [num_blocks, H_KV, D // x, KV_BLK_SZ, x]
        V: [num_blocks, H_KV, D_V, KV_BLK_SZ]
    - "plain"
        K: [num_blocks, H_KV, KV_BLK_SZ, D]
        V: [num_blocks, H_KV, KV_BLK_SZ, D_V]
    """
    if D_V is None:
        D_V = D
    assert layout in ("vllm", "plain"), f"Unknown KV cache layout: {layout!r}"
    # Query tensor generation
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        query = torch.randn(
            B, H_Q, D, dtype=torch.float16, device="cuda"
        )  # assumption dtype is 8bits or lower
        query = query.to(dtype=dtype)
    else:
        query = torch.randn(B, H_Q, D, dtype=dtype, device="cuda")

    if kv_cache_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        x = min(
            D,
            16 // torch.tensor([], dtype=kv_cache_dtype, device="cuda").element_size(),
        )
        key_cache = torch.randn(
            num_blocks, H_KV, D // x, KV_BLK_SZ, x, dtype=torch.float16, device="cuda"
        )
        value_cache = torch.randn(
            num_blocks, H_KV, D_V, KV_BLK_SZ, dtype=torch.float16, device="cuda"
        )
        key_cache = torch.clamp(
            key_cache, min=1e-3
        )  # For FP8 case, this is needed to prevent NANs
        value_cache = torch.clamp(
            value_cache, min=1e-3
        )  # For FP8 case, this is needed to prevent NANs

        # torch doesn't have randn for fp8 data type, so we convert here
        key_cache = key_cache.to(dtype=kv_cache_dtype)
        value_cache = value_cache.to(dtype=kv_cache_dtype)
    else:
        x = min(
            D,
            16 // torch.tensor([], dtype=kv_cache_dtype, device="cuda").element_size(),
        )
        key_cache = torch.randn(
            num_blocks, H_KV, D // x, KV_BLK_SZ, x, dtype=kv_cache_dtype, device="cuda"
        )
        value_cache = torch.randn(
            num_blocks, H_KV, D_V, KV_BLK_SZ, dtype=kv_cache_dtype, device="cuda"
        )
        key_cache = torch.clamp(
            key_cache, min=1e-3
        )  # For FP8 case, this is needed to prevent NANs
        value_cache = torch.clamp(
            value_cache, min=1e-3
        )  # For FP8 case, this is needed to prevent NANs

    if layout == "plain":
        key_cache = key_cache.permute(0, 1, 3, 2, 4).flatten(3, 4).contiguous()
        value_cache = value_cache.permute(0, 1, 3, 2).contiguous()

    context_lens = torch.full((B,), SEQ_LEN, device="cuda")
    max_context_len = SEQ_LEN
    max_num_blks_per_seq = (max_context_len + KV_BLK_SZ - 1) // KV_BLK_SZ

    if num_blocks >= B * max_num_blks_per_seq:
        # Distinct pages, so the KV cache is read from HBM and not re-read from cache.
        block_tables = torch.randperm(num_blocks, dtype=torch.int32, device="cuda")[
            : B * max_num_blks_per_seq
        ].view(B, max_num_blks_per_seq)
    else:
        # Built on the GPU: a host-to-device copy of this table faults on gfx1250.
        block_tables = torch.randint(
            0, num_blocks, (B, max_num_blks_per_seq), dtype=torch.int32, device="cuda"
        )

    output = torch.zeros(B, H_Q, D_V, dtype=output_type, device="cuda")

    return (
        query,
        output,
        key_cache,
        value_cache,
        context_lens,
        block_tables,
        max_context_len,
    )


def _generate_pa_decode_pool_inputs(
    B,
    H_Q,
    H_KV,
    D,
    KV_BLK_SZ,
    SEQ_LEN,
    dtype,
    kv_cache_dtype,
    output_type,
    num_blocks,
    backend,
    output_gate="none",
    D_V=None,
):
    if D_V is None:
        D_V = D
    (
        query,
        output,
        key_cache,
        value_cache,
        context_lens,
        block_tables,
        _max_context_len,
    ) = input_helper(
        B,
        H_Q,
        H_KV,
        D,
        KV_BLK_SZ,
        SEQ_LEN,
        dtype,
        kv_cache_dtype,
        output_type,
        num_blocks,
        layout="vllm" if backend == "gluon" else "plain",
        D_V=D_V,
    )
    if backend == "gluon":
        context_lens = context_lens.to(torch.int32)
    # The gate is the second half of each head of a fused [B, H, 2 * D_V] projection.
    gate = (
        torch.randn(B, H_Q, 2 * D_V, dtype=output_type, device="cuda")[..., D_V:]
        if output_gate != "none"
        else None
    )
    # Don't return max_context_len. It always equals SEQ_LEN as context_lens
    # is uniformly filled; Otherwise, deriving it from context_lens inside _run
    # would sync the device during graph capture.
    return (
        query,
        output,
        key_cache,
        value_cache,
        context_lens,
        block_tables,
        gate,
    )


def model_benchmark_configs(args):
    config_file = args.model_configs
    configs = get_model_configs(
        config_path=config_file,
        models="llama3,deepseek" if args.model is None else args.model,
    )
    fa_configs = []
    BS = args.b if args.b else 1024
    SEQ_LEN = args.sq if args.sq else 8192
    if args.hq:
        HEAD_DIM = args.d if args.d else 128
        HEAD_DIM_V = args.dv if args.dv else HEAD_DIM
        HK = args.hk if args.hk else args.hq
        return [("custom", BS, args.hq, HK, SEQ_LEN, HEAD_DIM, HEAD_DIM_V)]

    for model_name, config in configs.items():
        HQ = config["num_attention_heads"]
        HK = (
            HQ
            if config["num_key_value_heads"] is None
            else config["num_key_value_heads"]
        )
        HEAD_DIM = config["hidden_size"] // HQ
        fa_configs.append((model_name, BS, HQ, HK, SEQ_LEN, HEAD_DIM, HEAD_DIM))

    return fa_configs


def triton_max_blocks(HK, KV_BLK_SZ, HEAD_DIM):
    """Most pages a cache can hold with Triton's signed int32 cache offsets."""
    return (1 << 31) // (HK * KV_BLK_SZ * HEAD_DIM)


def kv_pool_pages(HK, KV_BLK_SZ, HEAD_DIM, kv_cache_dtype, free_bytes):
    """Pages for the KV pool: at most 4 GB per cache, and input_helper's peak in half the free memory."""
    page_elems = HK * KV_BLK_SZ * HEAD_DIM
    kv = get_dtype_bytes(kv_cache_dtype)
    # 8-bit caches are built from fp16 tensors.
    src = kv if kv_cache_dtype in (torch.bfloat16, torch.float16, torch.float32) else 2
    # Live bytes per element at the clamp, at the conversion and with the Triton copies.
    peak = max(3 * src, 2 * src + kv, src + 2 * kv, 4 * kv)
    return min((4 << 30) // (page_elems * kv), free_bytes // 2 // (page_elems * peak))


def run_benchmark(args):
    dtype = arg_to_torch_dtype[args.dtype]
    kv_cache_dtype = arg_to_torch_dtype[args.kv_cache_dtype]
    compute_type = arg_to_torch_dtype[args.compute_type]
    if args.backend == "triton":
        compute_type = torch_to_triton_dtype[compute_type]
    output_type = arg_to_torch_dtype[args.output_type]
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    x_vals_list = model_benchmark_configs(args)
    x_names = ["model", "BS", "HQ", "HK", "SEQ_LEN", "HEAD_DIM", "HEAD_DIM_V"]
    # TODO tune this
    KV_BLK_SZ = 16 if args.backend == "gluon" else 128

    # Check every row before the sweep, so a bad -num_blocks cannot lose earlier rows.
    if args.backend == "triton" and args.num_blocks:
        for model, _, _, HK, _, HEAD_DIM, _ in x_vals_list:
            max_blocks = triton_max_blocks(HK, KV_BLK_SZ, HEAD_DIM)
            if args.num_blocks > max_blocks:
                raise ValueError(
                    f"-num_blocks must be <= {max_blocks} for {model} "
                    "to keep Triton cache offsets within signed int32."
                )

    line_names = ["Time_(ms)", "TFLOPS", "Bandwidth_(GB/s)"]
    line_vals = ["time", "tflops", "bandwidth"]

    benchmark = triton.testing.Benchmark(
        x_names=x_names,
        x_vals=x_vals_list,
        line_arg="metric",
        line_vals=line_vals,
        line_names=line_names,
        styles=[("red", "-"), ("blue", "-"), ("yellow", "-")],
        ylabel="ms / TFLOPS / GB/s",
        plot_name=get_caller_name_no_ext(),
        args={},
    )

    pools = {}  # One pool size per row, so every metric of a row reads the same cache.

    @triton.testing.perf_report([benchmark])
    def bench_paged_attn_decode(
        BS, HQ, HK, SEQ_LEN, HEAD_DIM, HEAD_DIM_V, metric, model=None
    ):
        kv_bytes = get_dtype_bytes(kv_cache_dtype)
        pages_needed = BS * triton.cdiv(SEQ_LEN, KV_BLK_SZ)
        row = (BS, HQ, HK, SEQ_LEN, HEAD_DIM, HEAD_DIM_V)
        if row not in pools:
            if args.num_blocks:
                num_blocks = args.num_blocks
            else:
                # One page per (sequence, block slot), as far as memory allows.
                torch.cuda.empty_cache()  # Cached blocks of earlier rows are not free.
                free_bytes, _ = torch.cuda.mem_get_info()
                # Every rotating-buffer pool entry holds its own KV cache, and
                # the pool keeps at least min_pool_len entries alive at once.
                num_blocks = min(
                    pages_needed,
                    kv_pool_pages(
                        HK,
                        KV_BLK_SZ,
                        max(HEAD_DIM, HEAD_DIM_V),
                        kv_cache_dtype,
                        free_bytes // bencher.min_pool_len,
                    ),
                )
            if args.backend == "triton":
                num_blocks = min(num_blocks, triton_max_blocks(HK, KV_BLK_SZ, HEAD_DIM))
            if num_blocks < 1:
                raise ValueError(
                    f"{model}: not enough free GPU memory for one KV page. "
                    "Free memory or reduce the batch size or sequence length."
                )
            pools[row] = num_blocks
        num_blocks = pools[row]
        if num_blocks < pages_needed and metric == "time":  # once per row
            print(
                f"{model}: KV pool is {num_blocks} pages for {pages_needed} needed, "
                f"so pages are reused {pages_needed / num_blocks:.1f}x"
            )
        attn_scale = 1.0 / (HEAD_DIM**0.5)

        _p_gen = functools.partial(
            _generate_pa_decode_pool_inputs,
            BS,
            HQ,
            HK,
            HEAD_DIM,
            KV_BLK_SZ,
            SEQ_LEN,
            dtype,
            kv_cache_dtype,
            output_type,
            num_blocks,
            args.backend,
            args.output_gate,
            HEAD_DIM_V,
        )
        if args.backend == "gluon":
            from aiter.ops.triton.gluon.pa_decode_gluon import (
                get_recommended_splits,
                pa_decode_gluon,
            )

            num_splits = get_recommended_splits(BS, HK, max_context_length=SEQ_LEN)
            if args.output_gate != "none" and num_splits < 2:
                # The gate needs the PS reduce (2+ partitions), so both gated modes skip.
                warnings.warn(
                    f"Skipping BS={BS} HK={HK} SEQ_LEN={SEQ_LEN}: one recommended "
                    "partition, where output_gate is rejected."
                )
                return float("nan")

        _out_val_keys = [
            "query",
            "output",
            "key_cache",
            "value_cache",
            "context_lens",
            "block_tables",
            "gate",
        ]
        bencher.build_pool([_p_gen], [_out_val_keys])

        if args.backend == "gluon":
            gluon_scale = torch.ones(1, dtype=torch.float32, device="cuda")
            if args.output_gate == "separate":
                # What an engine runs without the fusion: one compiled elementwise kernel.
                gate_mul = torch.compile(lambda out, g: out * torch.sigmoid(g))

            def _run(
                query,
                output,
                key_cache,
                value_cache,
                context_lens,
                block_tables,
                gate,
            ):
                gate_kwargs = (
                    {"output_gate": gate} if args.output_gate == "fused" else {}
                )
                pa_decode_gluon(
                    output=output,
                    query=query,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    context_lengths=context_lens,
                    block_tables=block_tables,
                    softmax_scale=attn_scale,
                    query_length=1,
                    max_context_partition_num=num_splits,
                    compute_type=compute_type,
                    key_scale=gluon_scale,
                    value_scale=gluon_scale,
                    **gate_kwargs,
                )
                if args.output_gate == "separate":
                    gate_mul(output, gate)

        else:
            # Keep on the CPU: the wrapper calls .item() on the scales in CUDA graph capture.
            k_scale = torch.tensor([1.0], dtype=torch.float32, device="cpu")
            v_scale = torch.tensor([1.0], dtype=torch.float32, device="cpu")

            def _run(
                query,
                output,
                key_cache,
                value_cache,
                context_lens,
                block_tables,
                gate,
            ):
                paged_attention_decode(
                    output=output,
                    query=query,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    seq_lens=context_lens,
                    block_tables=block_tables,
                    attn_scale=attn_scale,
                    max_seq_len=SEQ_LEN,
                    compute_type=compute_type,
                    k_scale=k_scale,
                    v_scale=v_scale,
                )

        ms = bencher.bench(_run)

        # query and output
        mem = BS * HQ * HEAD_DIM * get_dtype_bytes(dtype)
        mem += BS * HQ * HEAD_DIM_V * get_dtype_bytes(output_type)
        # K and V of every attended token
        mem += BS * SEQ_LEN * HK * (HEAD_DIM + HEAD_DIM_V) * kv_bytes
        # block_tables int32
        mem += BS * ((SEQ_LEN + KV_BLK_SZ - 1) // KV_BLK_SZ) * 4
        # context_lens fp32
        mem += BS * 4
        # output gate read; the separate kernel also re-reads and re-writes the output
        if args.output_gate != "none":
            mem += BS * HQ * HEAD_DIM_V * get_dtype_bytes(output_type)
        if args.output_gate == "separate":
            mem += 2 * BS * HQ * HEAD_DIM_V * get_dtype_bytes(output_type)

        # bhd bhsd => bhs, then bhs bhsd => bhd: 2 flops (multiply and add) per
        # element of each gemm; Q.K^T uses HEAD_DIM and P.V uses HEAD_DIM_V
        flops = 2.0 * BS * HQ * SEQ_LEN * (HEAD_DIM + HEAD_DIM_V)

        bandwidth = mem / (ms * 1e-3) * 1e-9  # GB/s
        tflops = flops / ms * 1e-9

        # Return exactly one scalar depending on which metric is active
        if metric == "time":
            return ms
        elif metric == "tflops":
            return tflops
        elif metric == "bandwidth":
            return bandwidth
        else:
            raise ValueError("Unknown metric: " + metric)

    bench_paged_attn_decode.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="Paged Attention decode")
    parser.add_argument(
        "-model_configs",
        type=str,
        default="utils/model_configs.json",
        help="Model config json file.",
    )
    parser.add_argument("-b", type=int, default=0)
    parser.add_argument("-hq", type=int, default=0)
    parser.add_argument("-hk", type=int, default=0)
    parser.add_argument("-sq", type=int, default=0)
    parser.add_argument(
        "-d", type=int, default=0, help="Head size for -hq (default 128)."
    )
    parser.add_argument(
        "-dv",
        type=int,
        default=0,
        help="gluon only: value head size for -hq (default -d), e.g. -d 192 -dv 128. "
        "A value head size different from -d needs -hk 1.",
    )
    parser.add_argument(
        "-num_blocks",
        type=int,
        default=0,
        help="Physical KV pages. 0 = one page per sequence block slot (capped at 4 GB per cache tensor and by half of the free memory per rotating-buffer pool entry, counting the peak buffers of input creation).",
    )
    parser.add_argument("-dtype", default="fp16")
    parser.add_argument("-kv_cache_dtype", default="fp16")
    parser.add_argument("-compute_type", default="fp16")
    parser.add_argument("-output_type", default="fp16")
    override_parser_action(parser, "--backend", default="triton")
    parser.add_argument(
        "--output_gate",
        choices=["none", "fused", "separate"],
        default="none",
        help="gluon only: out * sigmoid(gate) fused into pa_decode_gluon, or as a separate kernel.",
    )

    parser.add_argument(
        "-o", action="store_true", help="Write performance results to CSV file"
    )
    parser.add_argument(
        "-print_vgpr",
        action="store_true",
        default=False,
        help="Print VGPR usage for Triton kernels.",
    )
    args = parser.parse_args()
    if args.output_gate != "none" and args.backend != "gluon":
        parser.error("--output_gate needs --backend gluon")
    if args.dv:
        if not args.hq:
            parser.error("-dv needs -hq")
        if args.backend != "gluon" and args.dv != (args.d or 128):
            parser.error(
                "-dv different from -d needs --backend gluon: "
                "only gluon supports asymmetric K/V heads"
            )
    return args


arg_to_torch_dtype = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "e5m2fnuz": torch.float8_e5m2fnuz,
    "e4m3fnuz": torch.float8_e4m3fnuz,
    "e4m3fn": torch.float8_e4m3fn,
}


def main():
    args = parse_args()
    if args.print_vgpr:
        print("Retrieving VGPR usage for Triton kernels...")
        fun = lambda: run_benchmark(args)
        print_vgpr(fun, get_caller_name_no_ext())
        return 0
    run_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
