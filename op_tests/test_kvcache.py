# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.test_common import assertAllclose, benchmark, perftest

MAX_TOKEN_SUPPORTED = 16384
CACHE_NAMES = ["k_cache", "v_cache", "k_scale", "v_scale"]


def random_bytes(shape, dtype, device):
    """Random bytes, so a slot the kernel never writes does not hold the value
    the reference puts there."""
    *lead, last = shape
    raw = torch.randint(
        0, 256, (*lead, last * dtype.itemsize), dtype=torch.uint8, device=device
    )
    return raw.view(dtype)


def token_rows(name, t, asm_layout, num_heads, head_size):
    """One row per slot, in the layout run_torch indexes with slot_mapping."""
    if name == "k_cache":
        return t.permute(0, 3, 1, 2, 4).reshape(-1, num_heads, head_size)
    if name == "v_cache":
        order = (0, 2, 4, 1, 3) if asm_layout else (0, 3, 1, 2)
        return t.permute(*order).reshape(-1, num_heads, head_size)
    if asm_layout:
        return t.permute(0, 2, 1).reshape(-1, num_heads)
    return t.permute(1, 0).reshape(-1, num_heads)


def check_caches(out_ref, out_a, initial, slot_mapping, asm_layout, kvhead, head_size):
    """Compare the slots in slot_mapping numerically, and require every other
    slot to keep its initial bytes. Comparing the whole tensor would divide a
    wrong write by up to MAX_TOKEN_SUPPORTED slots per batch."""
    for name, ref, out, init in zip(CACHE_NAMES, out_ref, out_a, initial):
        if ref is None:
            continue
        ref_rows, out_rows, init_rows = (
            token_rows(name, t, asm_layout, kvhead, head_size) for t in (ref, out, init)
        )
        assertAllclose(
            ref_rows[slot_mapping].to(dtypes.fp32),
            out_rows[slot_mapping].to(dtypes.fp32),
            msg=f"{name} written slots {tuple(ref.shape)}",
        )
        untouched = torch.ones(
            out_rows.shape[0], dtype=torch.bool, device=out_rows.device
        )
        untouched[slot_mapping] = False
        assertAllclose(
            init_rows[untouched].view(torch.uint8).to(dtypes.fp32),
            out_rows[untouched].view(torch.uint8).to(dtypes.fp32),
            rtol=0,
            atol=0,
            tol_err_ratio=0,
            msg=f"{name} untouched slots, bytes",
        )


@perftest()
def run_torch(
    key, value, k_cache, v_cache, slot_mapping, block_size, x, asm_layout, quantCfg=None
):
    if quantCfg is None:
        quantCfg = {}
    num_batch, num_tokens, num_heads, head_size = key.shape
    num_blocks = k_cache.shape[0]

    k_scale = None
    v_scale = None
    key = key.contiguous()
    value = value.contiguous()

    if quantCfg:
        k_scale = quantCfg["k_scale"]
        v_scale = quantCfg["v_scale"]
        key, k_scale_ = aiter.pertoken_quant(key, quant_dtype=quantCfg["quant_dtype"])
        k_scale_ = (
            k_scale_.permute(0, 1, 3, 2)
            .view(num_batch * num_tokens, num_heads)
            .contiguous()
        )
        if asm_layout:
            k_scale = k_scale.permute(0, 2, 1).contiguous().view(-1, num_heads)
            k_scale[slot_mapping] = k_scale_
            k_scale = (
                k_scale.view(num_blocks, block_size, num_heads)
                .permute(0, 2, 1)
                .contiguous()
            )
        else:
            k_scale = k_scale.permute(1, 0).contiguous()
            k_scale[slot_mapping] = k_scale_
            k_scale = k_scale.permute(1, 0).contiguous()

    k_cache = k_cache.permute(0, 3, 1, 2, 4).contiguous().view(-1, num_heads, head_size)
    k_cache[slot_mapping] = key.view(-1, num_heads, head_size)
    k_cache = k_cache.view(
        num_blocks, block_size, num_heads, head_size // x, x
    ).permute(0, 2, 3, 1, 4)

    if quantCfg:
        value, v_scale_ = aiter.pertoken_quant(
            value, quant_dtype=quantCfg["quant_dtype"]
        )
        v_scale_ = (
            v_scale_.permute(0, 1, 3, 2)
            .view(num_batch * num_tokens, num_heads)
            .contiguous()
        )
        if asm_layout:
            v_scale = v_scale.permute(0, 2, 1).contiguous().view(-1, num_heads)
            v_scale[slot_mapping] = v_scale_
            v_scale = (
                v_scale.view(num_blocks, block_size, num_heads)
                .permute(0, 2, 1)
                .contiguous()
            )
        else:
            v_scale = v_scale.permute(1, 0).contiguous()
            v_scale[slot_mapping] = v_scale_
            v_scale = v_scale.permute(1, 0).contiguous()

    if asm_layout:
        v_cache = (
            v_cache.permute(0, 2, 4, 1, 3).contiguous().view(-1, num_heads, head_size)
        )
    else:
        v_cache = (
            v_cache.permute(0, 3, 1, 2).contiguous().view(-1, num_heads, head_size)
        )
    v_cache[slot_mapping] = value.view(-1, num_heads, head_size)
    if asm_layout:
        v_cache = v_cache.view(
            num_blocks, block_size // x, x, num_heads, head_size
        ).permute(0, 3, 1, 4, 2)
    else:
        # [num_blocks, num_heads, head_size, block_size]
        v_cache = v_cache.view(num_blocks, block_size, num_heads, head_size).permute(
            0, 2, 3, 1
        )

    return k_cache, v_cache, k_scale, v_scale


@perftest()
def run_aiter(
    key, value, k_cache, v_cache, slot_mapping, block_size, x, asm_layout, quantCfg=None
):
    if quantCfg is None:
        quantCfg = {}
    if quantCfg:
        k_scale = quantCfg["k_scale"]
        v_scale = quantCfg["v_scale"]
        aiter.reshape_and_cache_with_pertoken_quant(
            key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping, asm_layout
        )
    else:
        k_scale = None
        v_scale = None
        aiter.reshape_and_cache(
            key, value, k_cache, v_cache, slot_mapping, "auto", asm_layout=asm_layout
        )
    return k_cache, v_cache, k_scale, v_scale


@benchmark()
def test_reshape_and_cache(
    ctx_lens: int,
    bs: int,
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    DType_KV: torch.dtype,
    DType_KVCache: torch.dtype,
    DType_Slot: torch.dtype = torch.int64,
):
    ret = {}
    quantCfg = (
        {}
        if DType_KVCache in [dtypes.bf16, dtypes.fp16]
        else {"quant_dtype": DType_KVCache}
    )
    asm_layout = True
    qhead, kvhead = num_heads
    num_blocks = (MAX_TOKEN_SUPPORTED + block_size - 1) // block_size
    # num_blocks = (ctx_lens+1+block_size-1)//block_size
    max_token_num_support = num_blocks * block_size
    x = 16 // DType_KVCache.itemsize
    if asm_layout:
        k_cache_shape = (bs * num_blocks, kvhead, head_size // x, block_size, x)
        v_cache_shape = (bs * num_blocks, kvhead, block_size // x, head_size, x)
        kv_scale_shape = (bs * num_blocks, kvhead, block_size)
    else:
        k_cache_shape = (bs * num_blocks, kvhead, head_size // x, block_size, x)
        v_cache_shape = (bs * num_blocks, kvhead, head_size, block_size)
        kv_scale_shape = (kvhead, bs * max_token_num_support)

    # ##################################################### prefill part
    qkv = torch.randn(
        bs * ctx_lens, qhead + 2 * kvhead, head_size, dtype=DType_KV, device="cuda"
    )
    _, key, value = torch.split(qkv, [qhead, kvhead, kvhead], dim=1)
    device = key.device
    k_cache = random_bytes(k_cache_shape, DType_KVCache, device)
    v_cache = random_bytes(v_cache_shape, DType_KVCache, device)
    k_scale = v_scale = None
    if quantCfg:
        k_scale = random_bytes(kv_scale_shape, dtypes.fp32, device)
        v_scale = random_bytes(kv_scale_shape, dtypes.fp32, device)
        quantCfg["k_scale"] = k_scale.clone()
        quantCfg["v_scale"] = v_scale.clone()
    slot_mapping = torch.tensor(
        [
            bsID * max_token_num_support + i
            for bsID in range(bs)
            for i in range(ctx_lens)
        ]
    ).cuda()
    # The kernels accept int32 as well as int64: the torch stacks keep
    # slot_mapping in int64, while JAX front ends produce int32. The torch
    # reference keeps its own int64 copy, since advanced indexing has its own
    # index-dtype rules and this test is about the kernel, not about torch.
    slot_mapping_kernel = slot_mapping.to(DType_Slot)

    k_cache_ref = k_cache.clone()
    v_cache_ref = v_cache.clone()
    out_ref, us_ref = run_torch(
        key.view(bs, ctx_lens, kvhead, head_size),
        value.view(bs, ctx_lens, kvhead, head_size),
        k_cache_ref,
        v_cache_ref,
        slot_mapping,
        block_size,
        x,
        asm_layout,
        quantCfg,
    )

    k_cache_a = k_cache.clone()
    v_cache_a = v_cache.clone()
    if quantCfg:
        quantCfg["k_scale"] = k_scale.clone()
        quantCfg["v_scale"] = v_scale.clone()
    out_a, us_a = run_aiter(
        key,
        value,
        k_cache_a,
        v_cache_a,
        slot_mapping_kernel,
        block_size,
        x,
        asm_layout,
        quantCfg,
    )
    ret["us_prefill"] = us_a

    print(f"prefill part: ref vs aiter {us_ref:>8.2f}us vs {us_a:>8.2f}us")
    check_caches(
        out_ref,
        out_a,
        (k_cache, v_cache, k_scale, v_scale),
        slot_mapping,
        asm_layout,
        kvhead,
        head_size,
    )

    # ##################################################### decode part
    qkv = torch.randn(bs, qhead + 2 * kvhead, head_size, dtype=DType_KV, device="cuda")
    _, key, value = torch.split(qkv, [qhead, kvhead, kvhead], dim=1)

    if quantCfg:
        quantCfg["k_scale"] = k_scale.clone()
        quantCfg["v_scale"] = v_scale.clone()
    slot_mapping = torch.tensor(
        [bsID * max_token_num_support + ctx_lens for bsID in range(bs)]
    ).cuda()
    slot_mapping_kernel = slot_mapping.to(DType_Slot)

    k_cache_ref = k_cache.clone()
    v_cache_ref = v_cache.clone()
    out_ref, us_ref = run_torch(
        key.view(bs, 1, kvhead, head_size),
        value.view(bs, 1, kvhead, head_size),
        k_cache_ref,
        v_cache_ref,
        slot_mapping,
        block_size,
        x,
        asm_layout,
        quantCfg,
    )

    k_cache_a = k_cache.clone()
    v_cache_a = v_cache.clone()
    if quantCfg:
        quantCfg["k_scale"] = k_scale.clone()
        quantCfg["v_scale"] = v_scale.clone()
    out_a, us_a = run_aiter(
        key,
        value,
        k_cache_a,
        v_cache_a,
        slot_mapping_kernel,
        block_size,
        x,
        asm_layout,
        quantCfg,
    )
    ret["us_decode"] = us_a

    print(f"decode part: ref vs aiter {us_ref:>8.2f}us vs {us_a:>8.2f}us")
    check_caches(
        out_ref,
        out_a,
        (k_cache, v_cache, k_scale, v_scale),
        slot_mapping,
        asm_layout,
        kvhead,
        head_size,
    )
    print(
        f"finish test {ctx_lens=} {bs=} {num_heads=} {head_size=} {block_size=} {DType_KV=} {DType_KVCache=} {DType_Slot=}"
    )
    return ret


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="Test different data types of quant.",
)
parser.add_argument(
    "-t",
    "--test",
    type=str,
    choices=["bf16tobf16", "bf16tobf16_slot_i32", "fp16tofp8", "fp16toi8", "bf16toi8"],
    default=[
        "bf16tobf16",
        "bf16tobf16_slot_i32",
        "fp16tofp8",
        "fp16toi8",
        "bf16toi8",
    ],
    nargs="*",
    help="""select which test to run, default is all
    e.g.: -t fp16tofp8""",
)
parser.add_argument(
    "-b",
    "--batch_size",
    type=int,
    nargs="*",
    default=[64, 128, 257],
    help="""Batch size. Default is 2.
    e.g.: -b 16""",
)
parser.add_argument(
    "-c",
    "--ctx",
    type=int,
    nargs="*",
    default=[4097, 12800],
    help="""num of context lenth.
    e.g.: -c 32""",
)

args = parser.parse_args()
df = []
for (
    test,
    bs,
    ctx,
) in itertools.product(args.test, args.batch_size, args.ctx):
    if test == "bf16tobf16":
        print("\nstart quant bf16->bf16")
        ret = test_reshape_and_cache(
            ctx,
            bs,
            (8, 1),
            128,
            16,
            dtypes.bf16,
            dtypes.bf16,
        )
    elif test == "bf16tobf16_slot_i32":
        # Same case as bf16tobf16 with an int32 slot_mapping, which is what JAX
        # front ends produce.
        print("\nstart quant bf16->bf16, int32 slot_mapping")
        ret = test_reshape_and_cache(
            ctx,
            bs,
            (8, 1),
            128,
            16,
            dtypes.bf16,
            dtypes.bf16,
            torch.int32,
        )
    elif test == "fp16tofp8":
        print("\nstart quant fp16->fp8")
        ret = test_reshape_and_cache(
            ctx,
            bs,
            (8, 1),
            128,
            16,
            dtypes.fp16,
            dtypes.fp8,
        )
    elif test == "fp16toi8":
        print("\nstart quant fp16->i8")
        ret = test_reshape_and_cache(
            ctx,
            bs,
            (8, 1),
            128,
            16,
            dtypes.fp16,
            dtypes.i8,
        )
    elif test == "bf16toi8":
        print("\nstart quant bf16->i8")
        ret = test_reshape_and_cache(
            ctx,
            bs,
            (10, 1),
            128,
            16,
            dtypes.bf16,
            dtypes.i8,
        )
    else:
        raise ValueError(f"Unknown test type: {test}")
    df.append(ret)
df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("kvcache summary (markdown):\n%s", df_md)
