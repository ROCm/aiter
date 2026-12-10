import argparse

import torch
import triton

from aiter.ops.triton.attention.mla_decode_rope import decode_attention_fwd_grouped_rope
from aiter.ops.triton.utils.types import str_to_torch_dtype
from op_tests.op_benchmarks.triton.utils.argparse import get_parser
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    get_model_configs,
    print_vgpr,
)
from op_tests.triton_tests.attention.test_mla_decode_rope import input_helper


def ref_preprocess(kv_cache, kv_lora_rank):
    latent_cache = kv_cache
    v_input = latent_cache[..., :kv_lora_rank]
    v_input = v_input.contiguous().unsqueeze(1)
    k_input = latent_cache.unsqueeze(1)
    k_input[..., :kv_lora_rank] = v_input
    return k_input, v_input


# Model families in model_configs.json that this benchmark supports.
# The benchmark reads only "num_attention_heads" from the model config. It
# hardcodes the MLA dimensions (kv_lora_rank=512, qk_rope_head_dim=64,
# rotary_dim=64), which are the DeepSeek-V3 dimensions. Only add a family
# whose model uses these MLA dimensions:
# - deepseek: DeepSeek-V3, DeepSeek-R1 (deepseek-V3 config).
# - kimik25: Kimi-K2 family. kimik25-tp4 has the full head count (64), and
#   --tensor-parallelism divides it, so this config works with any TP degree.
#   The tp4 suffix doesn't apply to MLA.
# - kimik3: Kimi-K3. It has 96 heads and the same MLA dimensions. K3 uses no
#   RoPE, but this benchmark still applies it.
# --model all expands to MLA_MODEL_ALL (explicit <family>-<size> entries, not
# bare families: a bare kimik25 would also pull kimik25-ep4 and duplicate rows).
# A long term solution would be to add "kv_lora_rank", "qk_rope_head_dim" and
# "rotary_dim" to the model config file or make this benchmark model agnostic,
# i.e. accept only shapes instead of models.
MLA_MODEL_FAMILIES = ("deepseek", "kimik25", "kimik3")
MLA_MODEL_ALL = ("deepseek-V3", "kimik25-tp4", "kimik3-tp1")


def _mla_model_family(name: str) -> str:
    """Return the model family, with the same split as get_model_configs."""
    delimiter = "_" if "_" in name else "-"
    return name.split(delimiter)[0]


def model_benchmark_configs(args):
    # Shared get_parser() --model help advertises "all". Expand it to the
    # configs this benchmark can run instead of asserting before any load.
    models = args.model
    if models == "all":
        models = ",".join(MLA_MODEL_ALL)
    # Check each entry. A search of the joined string accepts a mixed list
    # such as "deepseek-V3,llama3-8B", then Llama runs with DeepSeek MLA dims.
    entries = [name.strip() for name in models.split(",") if name.strip()]
    unsupported = [
        name for name in entries if _mla_model_family(name) not in MLA_MODEL_FAMILIES
    ]
    assert not unsupported, (
        "Only these model families are supported for this benchmark: "
        f"{', '.join(MLA_MODEL_FAMILIES)}. "
        f"Unsupported model entries: {', '.join(unsupported)}."
    )
    config_file = args.model_configs
    configs = get_model_configs(config_path=config_file, models=models)

    batch_size = args.b if args.b else 1

    x_names = [
        "model",
        "B",
        "H",
        "S",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "rotary_dim",
        "num_kv_splits",
    ]

    x_vals_list = []

    for model_name, config in configs.items():
        H = config["num_attention_heads"] // args.tensor_parallelism
        S = args.seqlen
        # MLA dimensions are hardcoded, see MLA_MODEL_FAMILIES.
        # TODO: Evaluate other `num_kv_splits` values, according to TP degree.
        # attn_impl = args.attn_impl if args.attn_impl else "non-absorb"
        x_vals_list.append((model_name, batch_size, H, S, 512, 64, 64, 32))

    return x_names, x_vals_list


def benchmark(args):
    dtype = str_to_torch_dtype[args.dtype]

    configs = []

    if args.model:
        x_names, x_vals_list = model_benchmark_configs(args)

    line_vals = ["mla_decode_fwd"]

    configs.append(
        triton.testing.Benchmark(
            x_names=x_names,
            x_vals=x_vals_list,
            line_arg="provider",
            line_vals=line_vals,
            line_names=line_vals,
            styles=[("red", "-"), ("green", "-")],
            ylabel="ms",
            plot_name=get_caller_name_no_ext(),
            args={"sm_scale": 1.0, "logit_cap": 0.0, "device": args.device},
        )
    )

    @triton.testing.perf_report(configs)
    def bench_MLA(
        B,
        H,
        S,
        kv_lora_rank,
        qk_rope_head_dim,
        rotary_dim,
        num_kv_splits,
        sm_scale,
        logit_cap,
        device,
        provider=None,
        model=None,
    ):
        warmup = 25
        rep = 100
        is_neox_style = True

        k_pe_tokens = torch.empty(B, qk_rope_head_dim, dtype=dtype, device=device)

        kv_indptr, kv_indices, q, kv_cache, attn_logits, rotary_emb, positions, o = (
            input_helper(
                B,
                H,
                S,
                kv_lora_rank,
                rotary_dim,
                qk_rope_head_dim,
                num_kv_splits,
                dtype,
                device,
                is_neox_style=is_neox_style,
                equal_seqlens=args.equal_seqlens,
            )
        )
        k_input, v_input = ref_preprocess(kv_cache, kv_lora_rank)

        def fn():
            return decode_attention_fwd_grouped_rope(
                q,
                k_input,
                v_input,
                o,
                kv_indptr,
                kv_indices,
                k_pe_tokens,
                kv_lora_rank,
                rotary_dim,
                rotary_emb.cos_sin_cache,
                positions,
                attn_logits,
                num_kv_splits,
                sm_scale,
                logit_cap,
                args.use_rope,
                is_neox_style,
            )

        ms = triton.testing.do_bench(fn, warmup=warmup, rep=rep)

        return ms

    bench_MLA.run(save_path="." if args.o else None, print_data=True, show_plots=False)
    return x_vals_list, x_names, line_vals


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = get_parser(kernel_name="MLA Prefill")
    parser.add_argument("-b", type=int, default=0, help="Batch size")
    parser.add_argument("--seqlen", type=int, default=0, help="Sequence length")
    parser.add_argument(
        "-equal_seqlens",
        action="store_true",
        default=False,
        help="Equal sequence lengths, i.e. total (prefix|extend) tokens = B * (prefix|extend). Otherwise we have randint(1, (prefix|extend), (B,)) as sequence lengths.",
    )
    parser.add_argument(
        "-tp",
        "--tensor-parallelism",
        type=int,
        choices=[1, 2, 4, 8],
        default=8,
        help="tensor parallelism degree (default: 8)",
    )
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "-print_vgpr",
        action="store_true",
        default=False,
        help="Prints the VGPR usage of the compiled triton kernel.",
    )
    parser.add_argument("-causal", action="store_true", default=False)
    parser.add_argument("-use_rope", action="store_true", default=False)
    parser.add_argument(
        "-o",
        action="store_true",
        default=False,
        help="Write performance results to CSV file",
    )
    return parser.parse_args(args=args)


def run_bench(args):
    torch.manual_seed(0)
    benchmark(args)


def main(args: list[str] | None = None) -> None:
    parsed_args = parse_args(args=args)
    if parsed_args.print_vgpr:  # print the vgpr usage of the kernel
        print_vgpr(lambda: run_bench(parsed_args), table_start=get_caller_name_no_ext())
        return
    run_bench(parsed_args)


if __name__ == "__main__":
    main()
