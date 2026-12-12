# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Benchmark the DeepSeek-V4 Q/KV producer and the standalone Q pack.

fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert does, per token, a per-head
RMSNorm and GPT-J RoPE on Q, and RoPE + UE8M0 FP8 quant + paged insert on KV.
With ``pack_q`` it also emits the a8w8 Q pair off the same registers, which is
the alternative to calling fused_deepseek_v4_mxfp8_quant_q_pack as a second
pass. Benching all three together is what says whether fusing the pack is
worth it -- the question VLLM_DSV4_QPACK_FUSION exists to answer:

    pack=on            producer emits the pair itself
    pack=off + q_pack  producer writes bf16 Q, a second kernel packs it

    python bench_fused_deepseek_v4_qnorm_rope_kv_insert.py --tokens 256 1024

``--no-write-q`` measures the pure-decode shortcut, where the bf16 Q is never
read back and the producer may skip writing it.

``--variant fused|unfused|split`` times one variant and prints one row of
``tokens``, microseconds and GB/s. ``split`` is the unfused producer plus the
standalone Q pack. The default, ``all``, prints the comparison table.
"""

import functools
import sys

import torch

from aiter.ops.triton.quant.fused_mxfp8_quant import (
    fused_deepseek_v4_mxfp8_quant_q_pack,
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)

_QK, _NOPE, _ROPE = 512, 448, 64
_REC = 640  # the producer writes the aligned record only

_PRODUCER_OUT_VAL_KEYS = [
    "q",
    "kv",
    "kv_cache",
    "kv_slot_mapping",
    "positions",
    "cos_sin_cache",
]
_Q_PACK_OUT_VAL_KEYS = ["q"]


def build(tokens, heads, padded, nb, block, device="cuda"):
    torch.manual_seed(0)
    q = (
        torch.randn(tokens, heads, _QK, device=device, dtype=torch.float32) * 0.125
    ).to(torch.bfloat16)
    kv = (torch.randn(tokens, _QK, device=device, dtype=torch.float32) * 0.4).to(
        torch.bfloat16
    )
    cache = torch.zeros(nb, block, _REC, dtype=torch.uint8, device=device)
    slot = torch.randperm(nb * block, device=device, dtype=torch.int32)[:tokens]
    pos = torch.randint(0, 128, (tokens,), device=device, dtype=torch.int64)
    cos_sin = torch.randn(256, _ROPE, device=device, dtype=torch.float32)
    return q, kv, cache, slot, pos, cos_sin


def _generate_q_pack_pool_inputs(
    tokens, heads, padded, nb, block, apply_q_norm, write_q
):
    """A realistic packer input: run the (untimed) unfused producer once per
    entry to get the bf16 Q it would actually emit, rather than random data."""
    q, kv, cache, slot, pos, cs = build(tokens, heads, padded, nb, block)
    q_out = fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        q,
        kv,
        cache,
        slot,
        pos,
        cs,
        block,
        1e-6,
        padded,
        apply_q_norm=apply_q_norm,
        pack_q=False,
        write_q=write_q,
    )
    return (q_out,)


def producer_bytes(tokens, heads, padded, pack, write_q):
    """read Q and KV; write the bf16 Q, the KV record, and maybe the pair."""
    n = tokens * heads * _QK * 2 + tokens * _QK * 2  # read
    n += tokens * _REC  # the KV record
    if write_q:
        n += tokens * padded * _QK * 2
    if pack:
        n += tokens * padded * _QK + tokens * padded * _ROPE * 2
    return n


def pack_bytes(rows):
    """read bf16 Q, write the fp8 record plus the untouched bf16 RoPE."""
    return rows * (_QK * 2 + _QK + _ROPE * 2)


def main(args: list[str] | None = None):
    p = get_parser(kernel_name="DSv4 Q/KV producer and Q pack")
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 64, 256, 1024])
    p.add_argument("--heads", type=int, default=16, help="local Q heads")
    p.add_argument(
        "--padded-heads",
        type=int,
        default=16,
        help="head count the attention kernel wants; >= --heads",
    )
    p.add_argument("--block", type=int, default=64, help="paged cache block size")
    p.add_argument(
        "--no-q-norm",
        dest="q_norm",
        action="store_false",
        help="skip the per-head RMSNorm on Q",
    )
    p.add_argument(
        "--no-write-q",
        dest="write_q",
        action="store_false",
        help="do not write the bf16 Q (pure-decode shortcut)",
    )
    p.add_argument(
        "--variant",
        choices=["all", "fused", "unfused", "split"],
        default="all",
        help="all: compare the variants. Another value times that variant only.",
    )
    p.add_argument(
        "--rep",
        type=int,
        default=20,
        help="Unused: RotatingBufferBench.bench's replay count is a fixed "
        "constant, not an adaptive rep target. Kept for CLI compatibility.",
    )
    a = p.parse_args(args=args)

    if not torch.cuda.is_available():
        sys.exit("needs a GPU")
    if a.padded_heads < a.heads:
        sys.exit("--padded-heads must be >= --heads")

    print(
        f"dsv4 producer  heads={a.heads} padded={a.padded_heads} "
        f"block={a.block} q_norm={a.q_norm} write_q={a.write_q}"
    )
    if a.variant == "all":
        print(
            f"{'tokens':<8} {'pack=on us':<11} {'pack=off us':<11} "
            f"{'q_pack us':<11} {'fused GB/s':<11} fused vs split"
        )
    else:
        print(f"{'tokens':<8} {a.variant + ' us':<11} {a.variant + ' GB/s':<11}")

    bencher_producer = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(a), **get_do_bench_graph_kwargs(a)}
    )
    bencher_q_pack = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(a), **get_do_bench_graph_kwargs(a)}
    )

    for t in a.tokens:
        nb = max(1, (t + a.block - 1) // a.block * 2)

        _p_gen_producer = functools.partial(
            build, t, a.heads, a.padded_heads, nb, a.block
        )
        bencher_producer.build_pool([_p_gen_producer], [_PRODUCER_OUT_VAL_KEYS])

        kernel_fn_fused = functools.partial(
            fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
            kv_cache_block_size=a.block,
            eps=1e-6,
            padded_heads=a.padded_heads,
            apply_q_norm=a.q_norm,
            pack_q=True,
            write_q=a.write_q,
        )
        kernel_fn_unfused = functools.partial(
            fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
            kv_cache_block_size=a.block,
            eps=1e-6,
            padded_heads=a.padded_heads,
            apply_q_norm=a.q_norm,
            pack_q=False,
            write_q=a.write_q,
        )

        if a.variant in ("fused", "unfused"):
            pack = a.variant == "fused"
            kernel_fn = kernel_fn_fused if pack else kernel_fn_unfused
            us = bencher_producer.bench(kernel_fn) * 1e3
            nbytes = producer_bytes(t, a.heads, a.padded_heads, pack, a.write_q)
            print(f"{t:<8d} {us:<11.2f} {nbytes / (us * 1e-6) / 1e9:<11.1f}")
            continue

        _p_gen_q_pack = functools.partial(
            _generate_q_pack_pool_inputs,
            t,
            a.heads,
            a.padded_heads,
            nb,
            a.block,
            a.q_norm,
            a.write_q,
        )
        bencher_q_pack.build_pool([_p_gen_q_pack], [_Q_PACK_OUT_VAL_KEYS])

        u = bencher_producer.bench(kernel_fn_unfused) * 1e3
        k = bencher_q_pack.bench(fused_deepseek_v4_mxfp8_quant_q_pack) * 1e3
        if a.variant == "split":
            nbytes = producer_bytes(
                t, a.heads, a.padded_heads, False, a.write_q
            ) + pack_bytes(t * a.padded_heads)
            us = u + k
            print(f"{t:<8d} {us:<11.2f} {nbytes / (us * 1e-6) / 1e9:<11.1f}")
            continue
        f = bencher_producer.bench(kernel_fn_fused) * 1e3
        gbs = (
            producer_bytes(t, a.heads, a.padded_heads, True, a.write_q)
            / (f * 1e-6)
            / 1e9
        )
        print(
            f"{t:<8d} {f:<11.2f} {u:<11.2f} {k:<11.2f} {gbs:<11.1f} {(u + k) / f:.2f}x"
        )


if __name__ == "__main__":
    main()
