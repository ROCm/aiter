# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Per-rank workloads from the 111 varlen and 141 batch-prefill benchmarks.

Keep benchmark order, including repeats (different models or page IDs can
request the same object). Deduplication happens after runtime selection.
"""

# (batch, query lengths, KV lengths). A scalar repeats over the batch.
_LENGTHS = {
    "ctx1": (1, 2048, 8192),
    "ctx8": (8, 512, 4096),
    "ctxL": (1, 8192, 32768),
    "ctxT": (4, 128, 16384),
    "ctxXL": (1, 16384, 32768),
    "ctx4x8k": (4, 4096, 8192),
    "p1k": (1, 1024, 1024),
    "p4k": (1, 4096, 4096),
    "p16k": (1, 16384, 16384),
    "p32k": (1, 32768, 32768),
    "p64k": (1, 65536, 65536),
    "p128k": (1, 131072, 131072),
    "p256k": (1, 262144, 262144),
    "mix4": (4, (300, 1200, 2500, 4000), (300, 1200, 2500, 4000)),
    "short32": (32, 256, 256),
    "ext8": (8, 200, 4200),
    "chunk": (1, 8192, 24576),
    "8x1k": (8, 1024, 1024),
    "frames": (64, 256, 256),
    "mixed": (4, (576, 1024, 2304, 4096), (576, 1024, 2304, 4096)),
    "tiny16": (16, 16, 8192),
    "q1x32": (32, 1, 4096),
    "mixlong": (3, (1024, 8192, 32768), (1024, 8192, 32768)),
    "c16@128": (1, 16384, 131072),
    "c32@128": (1, 32768, 131072),
    "ext4@128": (4, 256, 131072),
    "c16@256": (1, 16384, 262144),
    "c32@256": (1, 32768, 262144),
    "c16@512": (1, 16384, 524288),
    "c16@1m": (1, 16384, 1048576),
}


def shape_from_lengths(op, b, h, hk, d, dv, q, k, page=1):
    """Keep the maxima and totals separately. The selector sees both."""
    if min(b, h, hk, d, dv, page) < 1 or h % hk:
        raise ValueError("expected positive sizes and H divisible by Hkv")

    def lengths(x):
        if isinstance(x, int):
            return (x,) * b
        if len(x) != b:
            raise ValueError("expected one length or B lengths")
        return x

    q, k = lengths(q), lengths(k)
    if min(q) < 1 or min(k) < 1:
        raise ValueError("expected positive sequence lengths")
    if op == "dense" and (min(q) != max(q) or min(k) != max(k)):
        raise ValueError("dense requires uniform lengths")
    if op == "packed" and (q != k or d != dv):
        raise ValueError("packed QKV requires matching sequence and head dimensions")
    return {
        "op": {"vllm": "prefill", "packed": "varlen"}.get(op, op),
        "batch": b,
        "h": h,
        "hk": hk,
        "d": d,
        "dv": dv,
        "q": max(q),
        "k": max(k),
        "page": page,
        "total_q": sum(q),
        "total_k": sum(k),
        "pages": sum(-(-n // page) for n in k),
        "packed": op == "packed",
        "vllm": op == "vllm",
    }


def model_shapes():
    def group(heads, scenarios, *, op="varlen", **flags):
        for h, hk, d in heads:
            for scenario in scenarios.split():
                b, q, k = _LENGTHS[scenario]
                shape = shape_from_lengths(op, b, h, hk, d, d, q, k)
                yield dict(shape, dtype="bf16", causal=True, return_lse=False) | flags

    # Qwen3.5 context, ATOM prefill, Qwen3-Next, ViT and Llama-3.2.
    context = [
        (h, hk, 256)
        for h, hk in ((32, 2), (16, 1), (8, 1), (4, 1), (16, 2), (24, 4), (6, 1))
    ]
    atom = [context[i] for i in (1, 2, 4)]
    yield from group(context, "ctx1 ctx8 ctxL ctxT", causal=False, return_lse=True)
    yield from group(atom, "p4k p16k mix4 short32 ext8 chunk")
    yield from group(atom, "p32k p64k c16@128 c16@256 c32@256 p128k")
    yield from group([context[2]], "p256k")
    yield from group(
        [context[i] for i in (0, 2, 3, 6)],
        "ctxXL ctx4x8k",
        causal=False,
        return_lse=True,
    )
    yield from group([(2, 1, 256)], "p4k mix4")
    for heads in [(16, 16, 80), (8, 8, 80), (4, 4, 80), (16, 16, 64), (12, 12, 64)]:
        scenarios = (
            "p4k frames mixed"
            if heads[0] == 4
            else "p1k 8x1k p4k p16k frames mixed p32k"
        )
        yield from group([heads], scenarios, causal=False, packed=True)
    llama = [(32, 8, 64)]
    yield from group(llama, "p4k mix4", packed=True)
    yield from group(llama, "ext8")
    yield from group(llama, "p32k", packed=True)
    yield from group(llama, "c16@128")

    # Batch prefill uses a flat page list. Randomizing IDs changes no strides.
    llama8, llama70 = (32, 8, 128), (32, 4, 128)
    glm4, glm8 = (24, 2, 128), (12, 1, 128)
    minimax = (8, 1, 128)
    qwen4, qwen8, qwen27 = (8, 1, 256), (4, 1, 256), (12, 2, 256)
    heads = [
        llama8,
        (64, 8, 128),
        llama70,
        (16, 1, 128),
        glm4,
        glm8,
        (96, 8, 128),
        (16, 1, 128),
        minimax,
        qwen4,
        qwen8,
        qwen27,
        *llama,
    ]
    yield from group(heads, "p4k mix4 ext8 tiny16", op="prefill")
    yield from group([llama8, glm8, qwen8], "p16k short32 chunk q1x32", op="prefill")
    yield from group([llama8, glm4, qwen8], "mix4 ext8", op="prefill")
    yield from group(
        [llama8, llama70, glm4, glm8, minimax, qwen4, qwen8],
        "p32k p64k p128k mixlong c16@128 c32@128 ext4@128",
        op="prefill",
    )
    yield from group([qwen4], "c16@256 c32@256", op="prefill")
    yield from group([qwen8], "c16@256 p256k", op="prefill")
    yield from group([minimax], "c16@512 c16@1m", op="prefill")
    yield from group([llama8], "ext8", op="prefill", big_pool=True)
    yield from group([qwen8], "c16@128", op="prefill", big_pool=True)
    yield from group([glm4, glm8], "p4k mix4 ext8 tiny16", op="prefill", dtype="fp8")
    yield from group([qwen27], "p4k ext8", op="prefill", dtype="fp8")
    yield from group([glm8], "p32k p128k c16@128", op="prefill", dtype="fp8")
    yield from group([qwen27], "c16@256", op="prefill", dtype="fp8")
