# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.asm import mla_sparse_decode as asm

DEVICE = "cuda"
SCALE = 512**-0.5


def make_cache(blocks, rows, dtype):
    count = blocks * rows
    nope = torch.randn(count, 448, device=DEVICE).to(dtype)
    rope = torch.randn(count, 64, device=DEVICE).to(torch.bfloat16)
    exponent = torch.randint(-3, 2, (count, 7), device=DEVICE)
    data = torch.cat((nope.view(torch.uint8), rope.view(torch.uint8)), 1)
    scales = F.pad((exponent + 127).to(torch.uint8), (0, 1))
    cache = torch.cat((data.view(blocks, -1), scales.view(blocks, -1)), 1)
    scale = torch.exp2(exponent.double()).repeat_interleave(64, 1)
    dense = torch.cat((nope.double() * scale, rope.double()), 1)
    return cache.view(blocks, rows, 584), dense


def make_rows(queries, max_len, num_rows):
    lens = torch.randint(max_len * 3 // 4, max_len + 1, (queries,), device=DEVICE)
    indptr = F.pad(lens.cumsum(0), (1, 0)).to(torch.int32)
    indices = torch.randint(0, num_rows, (int(indptr[-1]),), device=DEVICE)
    indices[::7] = -1
    return indices.to(torch.int32), indptr


def make_inputs(heads, queries, num_splits, extra_len):
    torch.manual_seed(0)
    main_cache, main = make_cache(16, 256, torch.float8_e4m3fnuz)
    extra_cache, extra = make_cache(64, 64, torch.float8_e4m3fn)
    main_indices, main_indptr = make_rows(queries, 128, len(main))
    extra_indices, extra_indptr = make_rows(queries, extra_len, len(extra))
    angle = torch.rand(4096, 32, device=DEVICE) * 6.28
    args = {
        "q": torch.randn(queries, heads, 512, device=DEVICE).to(torch.bfloat16),
        "main_cache": main_cache,
        "main_indices": main_indices,
        "main_indptr": main_indptr,
        "extra_cache": extra_cache,
        "extra_indices": extra_indices,
        "extra_indptr": extra_indptr,
        "attn_sink": torch.randn(heads, device=DEVICE),
        "positions": torch.randint(0, 4096, (queries,), device=DEVICE),
        "cos_sin": torch.cat((angle.cos(), angle.sin()), 1),
        "scale": SCALE,
        "num_splits": num_splits,
    }
    if not asm.mla_sparse_decode_supports(
        args["q"], main_cache, extra_cache, num_splits
    ):
        pytest.skip("needs a gfx942 GPU with 304 compute units")
    return args, main, extra


def reference(args, main, extra):
    q = args["q"].double()
    sink = args["attn_sink"].double()[:, None]
    out = torch.empty_like(q)
    for i in range(len(q)):
        rows = []
        for name, dense in (("main", main), ("extra", extra)):
            begin, end = args[f"{name}_indptr"][i : i + 2].tolist()
            index = args[f"{name}_indices"][begin:end]
            rows.append(dense[index[index >= 0]])
        kv = torch.cat(rows)
        weight = torch.cat((q[i] @ kv.T * SCALE, sink), 1).softmax(-1)
        out[i] = weight[:, :-1] @ kv
    cos, sin = args["cos_sin"][args["positions"]].double()[:, None].chunk(2, -1)
    even, odd = out[..., 448::2].clone(), out[..., 449::2].clone()
    out[..., 448::2] = even * cos + odd * sin
    out[..., 449::2] = odd * cos - even * sin
    return out


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# One case per main kernel; 32 heads and one query take h32_s with every reduce.
CASES = [
    ("h16_l_out", 8, 5, 1, 512),
    ("h16_s", 16, 5, 4, 128),
    ("h16_l", 16, 5, 2, 512),
    ("h32_l_out", 32, 256, 1, 128),
    ("h32_l", 32, 160, 2, 128),
    ("h64_s4_out", 64, 160, 4, 128),
    ("h64_l_out", 128, 96, 1, 128),
    ("h64_l", 64, 160, 2, 0),
    *(("h32_s", 32, 1, splits, 512) for splits in range(1, 17)),
]


@needs_cuda
@pytest.mark.parametrize(("kernel", "heads", "queries", "splits", "extra_len"), CASES)
def test_matches_reference(kernel, heads, queries, splits, extra_len):
    args, main, extra = make_inputs(heads, queries, splits, extra_len)
    rows = args["main_indices"].numel() + args["extra_indices"].numel()
    chosen = asm._select(heads, queries, splits, rows / (queries * splits))
    assert chosen.name == kernel
    ref = reference(args, main, extra)
    out = asm.mla_sparse_decode(**args)
    assert (out.double() - ref).abs().max() < 2**-7 * ref.abs().max()


@needs_cuda
@pytest.mark.parametrize(
    ("heads", "queries", "splits"),
    [(32, 1, 4), (32, 256, 1), (64, 1, 8), (64, 4, 4), (64, 16, 4), (64, 160, 4)],
)
def test_fp32_weights(heads, queries, splits):
    args, main, extra = make_inputs(heads, queries, splits, 512)
    ref = reference(args, main, extra)
    old = (asm.mla_sparse_decode(**args).double() - ref).abs()
    new = (asm.mla_sparse_decode(**args, fp32_weights=True).double() - ref).abs()
    assert new.max() < 2**-7 * ref.abs().max()
    assert new.mean() < old.mean()


@needs_cuda
def test_compiles():
    args, _, _ = make_inputs(16, 4, 4, 128)
    compiled = torch.compile(asm.mla_sparse_decode, fullgraph=True)
    assert torch.equal(compiled(**args), asm.mla_sparse_decode(**args))


@needs_cuda
@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("q", lambda t: t[..., None]),
        ("q", lambda t: t.cpu()),
        ("main_cache", lambda t: t.cpu()),
        ("extra_cache", lambda t: t[0]),
        ("extra_cache", lambda t: t[:, :0]),
        ("extra_cache", lambda t: t[:1].expand((1 << 24) + 1, -1, -1)),
        ("cos_sin", lambda t: t[0]),
        ("cos_sin", lambda t: t[:1].as_strided((1, 64), (1 << 32, 1))),
    ],
)
def test_rejects_unsupported_operands(name, change):
    args, _, _ = make_inputs(16, 4, 4, 128)
    args[name] = change(args[name])
    with pytest.raises(ValueError):
        asm.mla_sparse_decode(**args)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
