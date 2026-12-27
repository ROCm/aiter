# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import subprocess
import sys

import pandas as pd
import torch

import aiter
from aiter import dtypes, get_gfx
from aiter.test_common import (
    benchmark,
    checkAllclose,
    run_perftest,
)
from aiter.utility.fp4_utils import f32_to_mxfp4, mxfp4_to_f32

torch.set_default_device("cuda")


def tensor_nbytes(*tensors: torch.Tensor) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def bandwidth_tbs(num_bytes: int, us: float) -> float:
    return num_bytes / us / 1e6


# Byte the padding of a strided output holds; a kernel that honours the row
# stride never writes it.
PAD_BYTE = 0x5A


def make_input(M, head_num, N, dtype, strided=False):
    """[M, head_num, N]. strided: the first N columns of a [M, head_num, 2 * N]
    tensor, so rows are 2 * N elements apart (a head slice of a wider tensor)."""
    if not strided:
        return torch.randn((M, head_num, N), dtype=dtype, device="cuda")
    return torch.randn((M, head_num, 2 * N), dtype=dtype, device="cuda")[..., :N]


def make_output(shape, dtype, strided=False):
    """An output of `shape`, and its padding. strided: the first half of rows
    twice as wide, the second half (the padding, uint8) set to PAD_BYTE."""
    if not strided:
        return torch.empty(shape, dtype=dtype, device="cuda"), None
    row_bytes = shape[-1] * torch.empty((), dtype=dtype).element_size()
    buf = torch.full(
        (*shape[:-1], 2 * row_bytes), PAD_BYTE, dtype=torch.uint8, device="cuda"
    )
    return buf.view(dtype)[..., : shape[-1]], buf[..., row_bytes:]


def check_pad(pad):
    """Error ratio of the padding columns a strided output must leave alone."""
    if pad is None:
        return 0
    got = pad.to(torch.int16)
    return checkAllclose(
        torch.full_like(got, PAD_BYTE), got, atol=0, rtol=0, msg="padding"
    )


def fp4_act_quant(x: torch.Tensor, block_size: int = 32):
    fp4_max = 6.0
    fp4_max_inv = 1.0 / fp4_max
    eps_amax = 6.0 * (2.0**-126)

    *prefix, n = x.shape
    assert n % block_size == 0, f"last dim {n} not divisible by block_size {block_size}"

    blocks = x.reshape(*prefix, n // block_size, block_size).float()
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=eps_amax)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax * fp4_max_inv)))

    normalized = (blocks / scale).clamp(min=-fp4_max, max=fp4_max)

    return f32_to_mxfp4(normalized.reshape(*prefix, n)), scale.squeeze(-1).to(
        dtypes.fp8_e8m0
    )


def dsv4_shuffle_scale(scale: torch.Tensor):
    *prefix, head_num, groups_per_row = scale.shape
    assert head_num % 16 == 0, f"head_num {head_num} not divisible by 16"
    assert (
        groups_per_row % 4 == 0
    ), f"groups_per_row {groups_per_row} not divisible by 4"

    m_tiles = head_num // 16
    k_tiles = groups_per_row // 4
    qs_pad = ((m_tiles + 3) // 4) * 4
    prefix_dims = tuple(range(len(prefix)))
    scale_real = scale.view(torch.uint8).reshape(*prefix, m_tiles, 16, k_tiles, 4)
    scale_real = scale_real.permute(
        *prefix_dims,
        len(prefix) + 2,
        len(prefix) + 3,
        len(prefix) + 1,
        len(prefix),
    ).contiguous()
    return (
        torch.nn.functional.pad(scale_real, (0, qs_pad - m_tiles))
        .contiguous()
        .view(dtypes.fp8_e8m0)
    )


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"last dim {n} must be a power of 2"

    *prefix, _ = x.shape
    flat = x.reshape(-1, n).float().contiguous()

    h = 1
    while h < n:
        view = flat.view(-1, n // (2 * h), 2, h)
        a = view[..., 0, :]
        b = view[..., 1, :]
        flat = torch.stack([a + b, a - b], dim=-2).reshape(-1, n)
        h *= 2

    flat = flat * (n**-0.5)
    return flat.reshape(*prefix, n)


def rotate_fp4quant_torch(
    x: torch.Tensor, block_size: int = 32, shuffle_scale: bool = False
):
    x = rotate_activation(x)
    x_q, scale = fp4_act_quant(x, block_size)
    if shuffle_scale:
        scale = dsv4_shuffle_scale(scale)
    return x_q, scale


def rope_torch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
):
    x = x.float()
    rope = x[..., -rope_dim:]
    rope_complex = torch.view_as_complex(rope.float().unflatten(-1, (-1, 2)))
    freqs = torch.complex(cos[positions].float(), sin[positions].float())
    rope_out = torch.view_as_real(rope_complex * freqs.view(-1, 1, rope_dim // 2))
    x[..., -rope_dim:] = rope_out.flatten(-2)
    return x


def rope_rotate_fp4quant_torch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    block_size: int = 32,
    shuffle_scale: bool = False,
):
    x = rope_torch(x, cos, sin, positions, rope_dim)
    x = rotate_activation(x)
    x_q, scale = fp4_act_quant(x, block_size)
    if shuffle_scale:
        scale = dsv4_shuffle_scale(scale)
    return x_q, scale


def rmsnorm_torch(
    x: torch.Tensor, norm_weight: torch.Tensor, epsilon: float
) -> torch.Tensor:
    x = x.float()
    norm_weight = norm_weight.float()
    var = (x * x).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + epsilon) * norm_weight


def kv_fp4_preshuffle_layout(
    kv_fp4_dense: torch.Tensor,
    kv_scale_dense: torch.Tensor,
    kv_block_size: int,
    slot_mapping: torch.Tensor,
    num_blocks: int,
):
    """Scatter dense per-token FP4 rows into the paged preshuffle KV layout.

    Each token ``t`` is written to flat paged slot ``slot_mapping[t]``
    (``block = slot // kv_block_size``, ``pos = slot % kv_block_size``); a
    negative slot marks a padded token that is skipped. Matches the kernel's
    ``kv_fp4_preshuffle_offset`` / ``kv_scale_preshuffle_offset`` addressing.
    """
    _num_tokens, d_packed = kv_fp4_dense.shape
    d = d_packed * 2
    k_tiles = d // 128

    kv_cache = torch.zeros(
        num_blocks, k_tiles, 4, kv_block_size, 16, dtype=torch.uint8, device="cuda"
    )
    kv_scale = torch.zeros(
        num_blocks, k_tiles, 4, kv_block_size, dtype=torch.uint8, device="cuda"
    )

    valid = slot_mapping >= 0
    sm = slot_mapping[valid].long()
    if sm.numel() == 0:
        return kv_cache, kv_scale
    fp4_v = kv_fp4_dense[valid].view(-1, k_tiles, 4, 16)
    scale_v = kv_scale_dense[valid].view(-1, k_tiles, 4)
    block = sm // kv_block_size
    pos = sm % kv_block_size
    kv_cache[block, :, :, pos, :] = fp4_v
    # Scale axis is INTERLEAVED (sflat = (pos%16)*(kv_block_size/16) + pos//16)
    # so the pa_mqa_logits_fp4 reader's packed-dword load is contiguous. Matches
    # the kernel's kv_scale_preshuffle_offset. Degenerates to linear `pos` for
    # kv_block_size==16; for the indexer's k1_csa==64 it is (pos%16)*4 + pos//16.
    tiles_per_block = kv_block_size // 16
    sflat = (pos % 16) * tiles_per_block + (pos // 16)
    kv_scale[block, :, :, sflat] = scale_v
    return kv_cache, kv_scale


def rmsnorm_rope_rotate_fp4quant_torch(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    epsilon: float,
    slot_mapping: torch.Tensor = None,
    num_blocks: int = 0,
    block_size: int = 32,
    shuffle_scale: bool = False,
    do_rotate_act: bool = False,
    kv_block_size: int = 16,
):
    x = rmsnorm_torch(x, norm_weight, epsilon)
    x = rope_torch(x, cos, sin, positions, rope_dim)
    if do_rotate_act:
        x = rotate_activation(x)
    num_tokens = x.shape[0]
    x_kv = x[:, 0, :].reshape(num_tokens, -1)
    x_q, scale = fp4_act_quant(x_kv, block_size)
    if shuffle_scale:
        return kv_fp4_preshuffle_layout(
            x_q.view(torch.uint8).reshape(num_tokens, -1),
            scale.view(torch.uint8).reshape(num_tokens, -1),
            kv_block_size,
            slot_mapping,
            num_blocks,
        )
    return x_q, scale


@benchmark()
def test_rotate_fp4quant(
    M, head_num, N, dtype=torch.bfloat16, shuffle_scale=False, strided=False
):
    if get_gfx() == "gfx942":
        aiter.logger.info("gfx942 is not supported")
        return {}
    x = make_input(M, head_num, N, dtype, strided)
    y_ref, scale_ref = rotate_fp4quant_torch(
        x.clone(), block_size=32, shuffle_scale=shuffle_scale
    )
    y, pad = make_output((*x.shape[:-1], N // 2), dtypes.fp4x2, strided)
    scale = torch.empty_like(scale_ref)
    _, us = run_perftest(
        aiter.rotate_activation,
        y,
        x,
        scale=scale,
        group_size=32,
        shuffle_scale=shuffle_scale,
    )
    err = checkAllclose(
        mxfp4_to_f32(y_ref),
        mxfp4_to_f32(y),
        atol=0,
        rtol=0,
        msg="y",
    )
    scale_err = checkAllclose(
        scale_ref.view(torch.uint8).to(torch.int16),
        scale.view(torch.uint8).to(torch.int16),
        atol=0,
        rtol=0,
        msg="scale",
    )
    ret = {}
    ret["op"] = "rotate"
    ret["shuffle_scale"] = shuffle_scale
    ret["strided"] = strided
    ret["err"] = err
    ret["scale_err"] = scale_err
    ret["pad_err"] = check_pad(pad)
    ret["us"] = us
    ret["TB/s"] = bandwidth_tbs(tensor_nbytes(x, y, scale), us)
    return ret


@benchmark()
def test_rotate_bf16(M, head_num, N, dtype=torch.bfloat16, rope=False, strided=False):
    """The plain (unquantized) path: out has the input's dtype. rope: RoPE on
    the trailing 64 columns first (rope_rotate_activation)."""
    rope_dim = 64
    max_pos = 2048
    x = make_input(M, head_num, N, dtype, strided)
    y, pad = make_output(x.shape, dtype, strided)
    if rope:
        positions = torch.randint(0, max_pos, (M,), dtype=torch.int64, device="cuda")
        freqs = torch.randn(
            (max_pos, rope_dim // 2), dtype=torch.float32, device="cuda"
        )
        cos = torch.cos(freqs).to(dtype)
        sin = torch.sin(freqs).to(dtype)
        y_ref = rotate_activation(rope_torch(x.clone(), cos, sin, positions, rope_dim))
        _, us = run_perftest(
            aiter.rope_rotate_activation, y, x, cos, sin, positions, rope_dim
        )
    else:
        y_ref = rotate_activation(x.clone())
        _, us = run_perftest(aiter.rotate_activation, y, x)
    err = checkAllclose(y_ref.to(dtype).float(), y.float(), msg="y")
    return {
        "op": "rope_rotate_bf16" if rope else "rotate_bf16",
        "strided": strided,
        "err": err,
        "pad_err": check_pad(pad),
        "us": us,
    }


_REFUSE_SETUP = (
    "import torch, aiter\n"
    "from aiter import dtypes\n"
    "x = torch.randn((1, 16, 128), dtype=torch.bfloat16, device='cuda')\n"
    "pos = torch.zeros((1,), dtype=torch.int64, device='cuda')\n"
    "cos = torch.ones((1, 32), dtype=torch.bfloat16, device='cuda')\n"
    "sin = torch.zeros_like(cos)\n"
)

# (case, call, message the host check must give): input rows that cannot be
# reached with one row stride; outputs with as many elements as the input but a
# last dim the kernel does not write; cos/sin tables whose rows are not
# rope_dim / 2 apart (a chunk of a [max_pos, rope_dim] cache, a wider table).
_REFUSE_CASES = [
    (
        "non_collapsible_input",
        (
            "x = torch.randn((4, 16, 128), dtype=torch.bfloat16, device='cuda')[:, :8, :]\n"
            "aiter.rotate_activation(torch.empty((4, 8, 128), dtype=x.dtype, device='cuda'), x)\n"
        ),
        "leading dims must continue the row stride",
    ),
    (
        "rotate_out_last_dim",
        "aiter.rotate_activation(torch.empty((1, 32, 64), dtype=x.dtype, device='cuda'), x)\n",
        "out last dim must equal input dim",
    ),
    (
        "rope_bf16_out_last_dim",
        (
            "y = torch.empty((1, 32, 64), dtype=x.dtype, device='cuda')\n"
            "aiter.rope_rotate_activation(y, x, cos, sin, pos, 64)\n"
        ),
        "out last dim must equal input dim",
    ),
    (
        "rope_fp8_out_last_dim",
        (
            "y = torch.empty((1, 32, 64), dtype=dtypes.fp8, device='cuda')\n"
            "s = torch.empty((16, 1), dtype=torch.float32, device='cuda')\n"
            "aiter.rope_rotate_activation(y, x, cos, sin, pos, 64, out_scale=s, group_size=128)\n"
        ),
        "out last dim must equal input dim",
    ),
    (
        "cos_sin_chunk",
        (
            "cs = torch.ones((2048, 64), dtype=x.dtype, device='cuda')\n"
            "c, s = cs.chunk(2, dim=-1)\n"
            "aiter.rope_rotate_activation(torch.empty_like(x), x, c, s, pos, 64)\n"
        ),
        "cos rows must be exactly rope_dim / 2",
    ),
    (
        "cos_sin_wide",
        (
            "c = torch.ones((2048, 64), dtype=x.dtype, device='cuda')\n"
            "aiter.rope_rotate_activation(torch.empty_like(x), x, c, c, pos, 64)\n"
        ),
        "cos rows must be exactly rope_dim / 2",
    ),
]


def test_refused_layouts():
    """Layouts the kernels cannot write or read correctly are refused with the
    host check's message. A failed check in this module ends the process, so
    each call runs in a child process. A case that is not refused fails the
    script, so a regression in the host checks cannot exit 0."""
    has_fp8 = dtypes.has_hw_fp8_cvt()
    rets, not_refused = [], []
    for case, call, message in _REFUSE_CASES:
        expected = (
            message
            if has_fp8 or case != "rope_fp8_out_last_dim"
            else "requires hardware fp8 conversion"
        )
        child = subprocess.run(
            [sys.executable, "-c", _REFUSE_SETUP + call],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        refused = child.returncode != 0 and expected in child.stderr
        if refused:
            aiter.logger.info(f"{case}: refused as expected")
        else:
            aiter.logger.error(f"{case}: not refused (exit {child.returncode})")
            not_refused.append(case)
        rets.append({"op": f"refuse_{case}", "err": 0 if refused else 1})
    assert not not_refused, f"host checks did not refuse: {', '.join(not_refused)}"
    return rets


def view_of(shape, dtype, width, offset=0):
    """A `shape` view into rows `width` elements wide, starting `offset`
    elements in: a row stride other than shape[-1] and, with an odd offset, a
    base pointer that is not 16-byte aligned."""
    nbytes = torch.empty((), dtype=dtype).element_size()
    buf = torch.zeros((*shape[:-1], width * nbytes), dtype=torch.uint8, device="cuda")
    return buf.view(dtype)[..., offset : offset + shape[-1]]


def same_bytes(a, b):
    if a.element_size() == 1:
        a, b = a.view(torch.uint8), b.view(torch.uint8)
    return torch.equal(a, b)


def run_layout_op(op, x, y=None):
    """Run op on x, writing y (a contiguous output if None); returns the
    outputs. cos/sin/positions are seeded so that two runs see the same."""
    rope_dim, max_pos, N = 64, 2048, x.shape[-1]
    tokens, rows = x.shape[0], x.numel() // N
    g = torch.Generator(device="cuda").manual_seed(0)
    freqs = torch.randn((max_pos, rope_dim // 2), generator=g, device="cuda")
    cos, sin = torch.cos(freqs).to(x.dtype), torch.sin(freqs).to(x.dtype)
    positions = torch.randint(0, max_pos, (tokens,), generator=g, device="cuda")
    if op == "kvcache":
        y = torch.empty((tokens, N // 2), dtype=dtypes.fp4x2) if y is None else y
        scale = torch.empty((tokens, N // 32), dtype=dtypes.fp8_e8m0)
        norm_weight = torch.randn((N,), generator=g, device="cuda").to(x.dtype)
        slots = torch.arange(tokens, dtype=torch.int64, device="cuda")
        aiter.rmsnorm_rope_rotate_activation_fp4quant_kvcache(
            y,
            scale,
            x,
            norm_weight,
            cos,
            sin,
            positions,
            slots,
            1e-6,
            rope_dim,
            16,
            group_size=32,
            shuffle_scale=False,
            do_rotate_act=False,
        )
        return y, scale
    if op.endswith("fp4"):
        if y is None:
            y = torch.empty((*x.shape[:-1], N // 2), dtype=dtypes.fp4x2)
        scale = torch.empty((rows, N // 32), dtype=dtypes.fp8_e8m0)
        # Natural scale rows: the shuffled layouts need head_num % 16 == 0.
        if op == "rope_fp4":
            aiter.rope_rotate_activation(
                y,
                x,
                cos,
                sin,
                positions,
                rope_dim,
                out_scale=scale,
                group_size=32,
                scale_layout="none",
            )
        else:
            aiter.rotate_activation(
                y, x, scale=scale, group_size=32, shuffle_scale=False
            )
        return y, scale
    y = torch.empty_like(x, memory_format=torch.contiguous_format) if y is None else y
    if op == "rope_bf16":
        aiter.rope_rotate_activation(y, x, cos, sin, positions, rope_dim)
    else:
        aiter.rotate_activation(y, x)
    return (y,)


def test_layouts():
    """Views the host checks accept are read and written as their contiguous
    copies are, bit for bit: a dim of size 1 (head_num 1) with any stride,
    rows not a multiple of 16 bytes apart, and base pointers that are not
    16-byte aligned. A mismatch fails the script."""
    T, H, N, dtype = 64, 16, 128, torch.bfloat16
    fp4_ops = [] if get_gfx() == "gfx942" else ["rotate_fp4", "rope_fp4"]
    wide = torch.randn((T, 2 * N), dtype=dtype, device="cuda")
    # (case, ops, input, output maker or None for a contiguous output)
    cases = [
        ("unit_dim_none_index", fp4_ops + ["rotate_bf16"], wide[:, None, :N], None),
        (
            "unit_dim_unsqueeze",
            fp4_ops
            + ["rotate_bf16", "rope_bf16"]
            + ([] if get_gfx() == "gfx942" else ["kvcache"]),
            wide[:, :N].unsqueeze(1),
            None,
        ),
        (
            "unit_dim_out",
            ["rotate_bf16"],
            wide[:, None, :N],
            lambda: torch.empty((T, 2 * N), dtype=dtype)[:, :N].unsqueeze(1),
        ),
        (
            "row_stride_132",
            fp4_ops + ["rotate_bf16", "rope_bf16"],
            torch.randn((T, H, 132), dtype=dtype, device="cuda")[..., :N],
            None,
        ),
        (
            "out_row_stride_132",
            ["rotate_bf16", "rope_bf16"],
            torch.randn((T, H, N), dtype=dtype, device="cuda"),
            lambda: view_of((T, H, N), dtype, 132),
        ),
        (
            "misaligned_base",
            fp4_ops + ["rotate_bf16", "rope_bf16"],
            torch.randn((T, H, 2 * N), dtype=dtype, device="cuda")[..., 1 : N + 1],
            None,
        ),
        (
            "out_misaligned_base",
            ["rotate_bf16", "rope_bf16"],
            torch.randn((T, H, N), dtype=dtype, device="cuda"),
            lambda: view_of((T, H, N), dtype, 2 * N, offset=1),
        ),
        (
            "fp4_out_misaligned_base",
            fp4_ops,
            torch.randn((T, H, N), dtype=dtype, device="cuda"),
            lambda: view_of((T, H, N // 2), dtypes.fp4x2, N, offset=1),
        ),
    ]
    rets, mismatched = [], []
    for case, ops, x, make_out in cases:
        for op in ops:
            got = run_layout_op(op, x, None if make_out is None else make_out())
            want = run_layout_op(op, x.contiguous())
            same = all(same_bytes(a, b) for a, b in zip(got, want))
            if not same:
                aiter.logger.error(f"layout {case} {op}: differs from contiguous")
                mismatched.append(f"{case}/{op}")
            rets.append({"op": f"layout_{case}_{op}", "err": 0 if same else 1})
    assert not mismatched, f"views differ from contiguous: {', '.join(mismatched)}"
    return rets


def test_fp4_guard_rows():
    """An fp4 output followed by guard rows: a last partial block of rows
    (m % m_block != 0) must not write past the end of the output."""
    if get_gfx() == "gfx942":
        return []
    rets, overwritten = [], []
    for op in ("rotate_fp4", "rope_fp4"):
        for N in (128, 512):
            for m in (1, 3, 5, 9):
                guard = 8
                buf = torch.full((m + guard, N // 2), PAD_BYTE, dtype=torch.uint8)
                y = buf[:m].view(dtypes.fp4x2).view(m, 1, N // 2)
                x = torch.randn((m, 1, N), dtype=torch.bfloat16, device="cuda")
                run_layout_op(op, x, y)
                pad_err = check_pad(buf[m:])
                if pad_err:
                    overwritten.append(f"{op} N={N} m={m}")
                rets.append({"op": f"guard_{op}", "N": N, "M": m, "pad_err": pad_err})
    assert not overwritten, f"fp4 writes past the output: {', '.join(overwritten)}"
    return rets


@benchmark()
def test_rope_fp4quant_round_rope(
    M, head_num, N, dtype=torch.bfloat16, shuffle_scale=True, strided=False
):
    """RoPE alone (no Hadamard) with round_rope: the rotated values rounded to
    the input dtype before the FP4 quant, as a model whose RoPE writes its
    output back in that dtype (DeepSeek-V4.1's index query) quantizes them."""
    if get_gfx() == "gfx942":
        aiter.logger.info("gfx942 is not supported")
        return {}
    rope_dim = 64
    max_pos = 2048
    x = make_input(M, head_num, N, dtype, strided)
    positions = torch.randint(0, max_pos, (M,), dtype=torch.int64, device="cuda")
    freqs = torch.randn((max_pos, rope_dim // 2), dtype=torch.float32, device="cuda")
    cos = torch.cos(freqs).to(dtype)
    sin = torch.sin(freqs).to(dtype)
    rotated = rope_torch(x.clone(), cos, sin, positions, rope_dim).to(dtype)
    y_ref, scale_ref = fp4_act_quant(rotated.float(), 32)
    if shuffle_scale:
        scale_ref = dsv4_shuffle_scale(scale_ref)
    y, pad = make_output((*x.shape[:-1], N // 2), dtypes.fp4x2, strided)
    scale = torch.empty_like(scale_ref)
    _, us = run_perftest(
        aiter.rope_rotate_activation,
        y,
        x,
        cos,
        sin,
        positions,
        rope_dim,
        out_scale=scale,
        group_size=32,
        scale_layout="flydsl" if shuffle_scale else "none",
        do_rotate_act=False,
        round_rope=True,
    )
    err = checkAllclose(mxfp4_to_f32(y_ref), mxfp4_to_f32(y), atol=0, rtol=0, msg="y")
    scale_err = checkAllclose(
        scale_ref.view(torch.uint8).to(torch.int16),
        scale.view(torch.uint8).to(torch.int16),
        atol=0,
        rtol=0,
        msg="scale",
    )
    return {
        "op": "rope_round_fp4quant",
        "head_num": head_num,
        "shuffle_scale": shuffle_scale,
        "strided": strided,
        "err": err,
        "scale_err": scale_err,
        "pad_err": check_pad(pad),
        "us": us,
    }


@benchmark()
def test_rope_rotate_fp4quant(
    M, head_num, N, dtype=torch.bfloat16, shuffle_scale=False, strided=False
):
    if get_gfx() == "gfx942":
        aiter.logger.info("gfx942 is not supported")
        return {}
    rope_dim = 64
    max_pos = 2048
    x = make_input(M, head_num, N, dtype, strided)
    positions = torch.randint(0, max_pos, (M,), dtype=torch.int64, device="cuda")
    freqs = torch.randn((max_pos, rope_dim // 2), dtype=torch.float32, device="cuda")
    cos = torch.cos(freqs).to(dtype)
    sin = torch.sin(freqs).to(dtype)
    y_ref, scale_ref = rope_rotate_fp4quant_torch(
        x.clone(),
        cos,
        sin,
        positions,
        rope_dim,
        block_size=32,
        shuffle_scale=shuffle_scale,
    )
    y, pad = make_output((*x.shape[:-1], N // 2), dtypes.fp4x2, strided)
    scale = torch.empty_like(scale_ref)
    _, us = run_perftest(
        aiter.rope_rotate_activation,
        y,
        x,
        cos,
        sin,
        positions,
        rope_dim,
        out_scale=scale,
        group_size=32,
        scale_layout="flydsl" if shuffle_scale else "none",
    )
    err = checkAllclose(
        mxfp4_to_f32(y_ref),
        mxfp4_to_f32(y),
        atol=0,
        rtol=0,
        msg="y",
    )
    scale_err = checkAllclose(
        scale_ref.view(torch.uint8).to(torch.int16),
        scale.view(torch.uint8).to(torch.int16),
        atol=0,
        rtol=0,
        msg="scale",
    )
    ret = {}
    ret["op"] = "rope_rotate"
    ret["head_num"] = head_num
    ret["rope_dim"] = rope_dim
    ret["shuffle_scale"] = shuffle_scale
    ret["strided"] = strided
    ret["err"] = err
    ret["scale_err"] = scale_err
    ret["pad_err"] = check_pad(pad)
    ret["us"] = us
    rope_bytes = M * head_num * rope_dim * cos.element_size()
    position_bytes = M * positions.element_size()
    ret["TB/s"] = bandwidth_tbs(
        tensor_nbytes(x, y, scale) + rope_bytes + position_bytes, us
    )
    return ret


@benchmark()
def test_rmsnorm_rope_rotate_fp4quant_kvcache(
    M,
    head_num,
    N,
    dtype=torch.bfloat16,
    shuffle_scale=True,
    do_rotate_act=False,
    epsilon=1e-6,
    kv_block_size=16,
    strided=False,
):
    if get_gfx() == "gfx942":
        aiter.logger.info("gfx942 is not supported")
        return {}
    rope_dim = 64
    max_pos = 2048
    k_tiles = N // 128
    x = make_input(M, head_num, N, dtype, strided)
    norm_weight = torch.randn((N,), dtype=dtype, device="cuda")
    positions = torch.randint(0, max_pos, (M,), dtype=torch.int64, device="cuda")
    freqs = torch.randn((max_pos, rope_dim // 2), dtype=torch.float32, device="cuda")
    cos = torch.cos(freqs).to(dtype)
    sin = torch.sin(freqs).to(dtype)

    # Build the paged slot_mapping. The shuffle path exercises a real paged
    # scatter: an extra block of headroom, a randomly permuted slot per token,
    # and the last token marked as padding (slot = -1, skipped). The dense
    # (non-shuffle) path keeps an identity mapping (slot == token row).
    if shuffle_scale:
        num_blocks = (M + kv_block_size - 1) // kv_block_size + 1
        total_slots = num_blocks * kv_block_size
        g = torch.Generator(device="cuda").manual_seed(0)
        slot_mapping = torch.randperm(total_slots, generator=g, device="cuda")[:M].to(
            torch.int64
        )
        if M > 1:
            slot_mapping[-1] = -1  # padded token: must be skipped
    else:
        num_blocks = (M + kv_block_size - 1) // kv_block_size
        slot_mapping = torch.arange(M, dtype=torch.int64, device="cuda")

    kvcache_ref, scale_ref = rmsnorm_rope_rotate_fp4quant_torch(
        x.clone(),
        norm_weight,
        cos,
        sin,
        positions,
        rope_dim,
        epsilon,
        slot_mapping=slot_mapping,
        num_blocks=num_blocks,
        block_size=32,
        shuffle_scale=shuffle_scale,
        do_rotate_act=do_rotate_act,
        kv_block_size=kv_block_size,
    )
    if shuffle_scale:
        # fp4x2 can't be fill_'d directly; allocate uint8 zeros and reinterpret
        # (both are 1 byte/elem, packing two fp4 nibbles per byte).
        kvcache = torch.zeros(
            num_blocks, k_tiles, 4, kv_block_size, 16, dtype=torch.uint8, device="cuda"
        ).view(dtypes.fp4x2)
        scale = torch.zeros(
            num_blocks, k_tiles, 4, kv_block_size, dtype=torch.uint8, device="cuda"
        )
    else:
        kvcache = torch.empty((M, N // 2), dtype=dtypes.fp4x2, device="cuda")
        scale = torch.empty((M, N // 32), dtype=dtypes.fp8_e8m0, device="cuda")
    _, us = run_perftest(
        aiter.rmsnorm_rope_rotate_activation_fp4quant_kvcache,
        kvcache,
        scale,
        x,
        norm_weight,
        cos,
        sin,
        positions,
        slot_mapping,
        epsilon,
        rope_dim,
        kv_block_size,
        group_size=32,
        shuffle_scale=shuffle_scale,
        do_rotate_act=do_rotate_act,
    )
    if shuffle_scale:
        err = checkAllclose(
            kvcache_ref.view(torch.uint8).to(torch.int16),
            kvcache.view(torch.uint8).to(torch.int16),
            atol=0,
            rtol=0,
            msg="kvcache",
        )
    else:
        err = checkAllclose(
            mxfp4_to_f32(kvcache_ref),
            mxfp4_to_f32(kvcache),
            atol=0,
            rtol=0,
            msg="kvcache",
        )
    scale_err = checkAllclose(
        scale_ref.view(torch.uint8).to(torch.int16),
        scale.view(torch.uint8).to(torch.int16),
        atol=0,
        rtol=0,
        msg="scale",
    )
    ret = {}
    ret["op"] = "rmsnorm_rope_rotate_kvcache"
    ret["head_num"] = head_num
    ret["rope_dim"] = rope_dim
    ret["shuffle_scale"] = shuffle_scale
    ret["do_rotate_act"] = do_rotate_act
    ret["strided"] = strided
    ret["err"] = err
    ret["scale_err"] = scale_err
    ret["us"] = us
    rope_bytes = M * head_num * rope_dim * cos.element_size()
    position_bytes = M * positions.element_size()
    ret["TB/s"] = bandwidth_tbs(
        tensor_nbytes(x, kvcache, scale, norm_weight) + rope_bytes + position_bytes,
        us,
    )
    return ret


def rope_rotate_fp8quant_torch(x, cos, sin, positions, rope_dim, group_size=128):
    """Torch reference for the fused rope+hadamard+fp8 path.

    Mirrors dynamic_per_group_scaled_quant in fp32:
      absMax = max(1e-10, group_max|x|); scale = absMax / fp8_max;
      q      = round_to_nearest(x / scale). Returns (dequant, scale[m, dim/group]).
    """
    x = rope_torch(x, cos, sin, positions, rope_dim)
    x = rotate_activation(x)
    fp8_max = torch.finfo(dtypes.fp8).max
    inv_fp8_max = 1.0 / fp8_max
    *prefix, n = x.shape
    assert n % group_size == 0
    g = n // group_size
    xf = x.float().reshape(-1, g, group_size)
    absmax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    scale = absmax * inv_fp8_max
    q = (xf * scale.reciprocal()).to(dtypes.fp8)
    deq = (q.float() * scale).reshape(*prefix, n).to(x.dtype)
    return deq, scale.reshape(-1, g)


@benchmark()
def test_rope_rotate_fp8quant(M, head_num, N, dtype=torch.bfloat16, strided=False):
    rope_dim = 64
    group_size = 128
    max_pos = 2048
    x = make_input(M, head_num, N, dtype, strided)
    positions = torch.randint(0, max_pos, (M,), dtype=torch.int64, device="cuda")
    freqs = torch.randn((max_pos, rope_dim // 2), dtype=torch.float32, device="cuda")
    cos = torch.cos(freqs).to(dtype)
    sin = torch.sin(freqs).to(dtype)

    ref_deq, ref_scale = rope_rotate_fp8quant_torch(
        x.clone(), cos, sin, positions, rope_dim, group_size=group_size
    )

    g = N // group_size
    q_fp8, pad = make_output(x.shape, dtypes.fp8, strided)
    q_scale = torch.empty((M * head_num, g), dtype=torch.float32, device="cuda")
    _, us = run_perftest(
        aiter.rope_rotate_activation,
        q_fp8,
        x,
        cos,
        sin,
        positions,
        rope_dim,
        out_scale=q_scale,
        group_size=group_size,
    )

    got_deq = (
        q_fp8.float().reshape(M * head_num, g, group_size)
        * q_scale.reshape(M * head_num, g, 1)
    ).reshape(M, head_num, N)
    err = checkAllclose(ref_deq.float(), got_deq, atol=1e-2, rtol=1e-2)
    scale_err = checkAllclose(
        ref_scale, q_scale.reshape(M * head_num, g), atol=1e-3, rtol=1e-3
    )
    ret = {}
    ret["op"] = "rope_rotate_fp8"
    ret["head_num"] = head_num
    ret["rope_dim"] = rope_dim
    ret["strided"] = strided
    ret["err"] = err
    ret["scale_err"] = scale_err
    ret["pad_err"] = check_pad(pad)
    ret["us"] = us
    return ret


# Each mode: its test and the arguments it adds. With no mode flag every mode
# runs, as CI runs the script.
MODES = {
    "rotate": (test_rotate_fp4quant, {}),
    "rotate_shuffle": (test_rotate_fp4quant, {"shuffle_scale": True}),
    "rope": (test_rope_rotate_fp4quant, {}),
    "rope_shuffle": (test_rope_rotate_fp4quant, {"shuffle_scale": True}),
    "round_rope": (test_rope_fp4quant_round_rope, {"shuffle_scale": False}),
    "round_rope_shuffle": (test_rope_fp4quant_round_rope, {"shuffle_scale": True}),
    "norm_cache": (test_rmsnorm_rope_rotate_fp4quant_kvcache, {"shuffle_scale": False}),
    "norm_cache_rotate": (
        test_rmsnorm_rope_rotate_fp4quant_kvcache,
        {"shuffle_scale": False, "do_rotate_act": True},
    ),
    "norm_cache_shuffle": (
        test_rmsnorm_rope_rotate_fp4quant_kvcache,
        {"shuffle_scale": True},
    ),
    "norm_cache_shuffle_rotate": (
        test_rmsnorm_rope_rotate_fp4quant_kvcache,
        {"shuffle_scale": True, "do_rotate_act": True},
    ),
    "fp8": (test_rope_rotate_fp8quant, {}),
    "bf16": (test_rotate_bf16, {}),
    "rope_bf16": (test_rotate_bf16, {"rope": True}),
}
# Sizes when every mode runs: each dim, and one token, a token count that is
# not a power of 2, and many tokens.
ALL_MODES_M = [1, 33, 2048]
ALL_MODES_DIM = [128, 256, 512, 1024]
# checkAllclose's default: an error ratio at or above it is a failure.
ERR_RATIO = 0.05

parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["fp16"], dtypes.d_dtypes["bf16"]],
    nargs="*",
    metavar="{fp16, bf16}",
    default=[dtypes.d_dtypes["bf16"]],
    help="""Data type.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-m",
    type=int,
    nargs="*",
    default=None,
    help="""M. Default: 1 32 64 128 256 512 1024 2048 8192 65536 for one mode,
    1 33 2048 when every mode runs.
    e.g.: -m 32""",
)

parser.add_argument(
    "-hn",
    "--head_num",
    type=int,
    nargs="*",
    default=[16],
    help="""head_num.
    e.g.: -hn 16""",
)

parser.add_argument(
    "-n",
    "--dim",
    type=int,
    nargs="*",
    choices=[128, 256, 512, 1024],
    default=None,
    help="""dim. Default: 128 for one mode, all four when every mode runs.
    e.g.: -n 128""",
)
parser.add_argument(
    "-r",
    "--rope",
    action="store_true",
    help="""rope. Default: False.
    --rope # True""",
)
parser.add_argument(
    "--round-rope",
    dest="round_rope",
    action="store_true",
    help="""rope alone, its output rounded to the input dtype, then fp4 quant
    (round_rope; no Hadamard). Default: False.""",
)
parser.add_argument(
    "--norm_cache",
    action="store_true",
    help="""rmsnorm + rope + fp4 kvcache. Default: False.""",
)
parser.add_argument(
    "--fp8",
    action="store_true",
    help="""run the fused rope + hadamard + fp8 quant path. Default: False.""",
)
parser.add_argument(
    "--rotate-act",
    action="store_true",
    help="""apply Hadamard rotate after rmsnorm+rope. Default: False.""",
)
parser.add_argument(
    "-s",
    "--shuffle",
    "--shuffle_scale",
    "--shuffle-scale",
    dest="shuffle_scale",
    action="store_true",
    help="""shuffle scale. Default: False.
    --shuffle # True""",
)
parser.add_argument(
    "--bf16-out",
    dest="bf16_out",
    action="store_true",
    help="""the unquantized path (out in the input dtype); with --rope, rope +
    hadamard. Default: False.""",
)
parser.add_argument(
    "--strided",
    type=int,
    nargs="*",
    choices=[0, 1],
    default=[0, 1],
    help="""1: input and out are head slices of wider tensors (rows 2 * dim
    apart), checked against the same reference. Default: both.
    e.g.: --strided 1""",
)

parser.add_argument(
    "--mode",
    nargs="*",
    choices=list(MODES),
    default=None,
    help="""modes to run, instead of the flags above. Default: the mode the
    flags above select, or every mode if none is given.
    e.g.: --mode rope fp8""",
)

args = parser.parse_args()


def flag_mode(args):
    """The one mode the flags select, or None if no flag selects one."""
    if args.bf16_out:
        return "rope_bf16" if args.rope else "bf16"
    if args.fp8:
        return "fp8"
    if args.round_rope:
        mode = "round_rope"
    elif args.norm_cache:
        mode = "norm_cache"
    elif args.rope:
        mode = "rope"
    elif args.shuffle_scale:
        mode = "rotate"
    else:
        return None
    if args.shuffle_scale:
        mode += "_shuffle"
    if args.norm_cache and args.rotate_act:
        mode += "_rotate"
    return mode


mode = flag_mode(args)
modes = args.mode or ([mode] if mode else None)
if modes is None:
    modes = list(MODES)
    ms = args.m or ALL_MODES_M
    dims = args.dim or ALL_MODES_DIM
else:
    ms = args.m or [1, 32, 64, 128, 256, 512, 1024, 2048, 8192, 65536]
    dims = args.dim or [128]

df = test_refused_layouts() + test_layouts() + test_fp4_guard_rows()
for mode in modes:
    test, mode_args = MODES[mode]
    for dtype in args.dtype:
        for head_num in args.head_num:
            for dim in dims:
                for m in ms:
                    for strided in map(bool, args.strided):
                        ret = test(
                            m, head_num, dim, dtype=dtype, strided=strided, **mode_args
                        )
                        ret["mode"] = mode
                        df.append(ret)

df = pd.DataFrame(df)
df_md = df.to_markdown(index=False)
aiter.logger.info("rotate_fp4quant summary (markdown):\n%s", df_md)

# checkAllclose returns an error ratio and does not raise; CI judges this
# script by its exit code alone.
failed = pd.Series(False, index=df.index)
for col in ("err", "scale_err"):
    if col in df:
        failed |= df[col].fillna(0) >= ERR_RATIO
if "pad_err" in df:
    failed |= df["pad_err"].fillna(0) > 0
failures = df[failed].to_markdown(index=False)
assert not failed.any(), f"{int(failed.sum())} of {len(df)} cases failed:\n{failures}"
