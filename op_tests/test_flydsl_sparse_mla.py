# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sparse MLA on the fp8_ds_mla cache vs a float64 torch reference.

The call is the one DeepSeek-V3.2 / Kimi-K3 prefill makes to ``sparse_mla_fwd``:
bf16 q ``[T, H, 576]``, a ``[slots, 1, 656]`` uint8 fp8_ds_mla cache (512 native
e4m3 | 4 f32 per-128 pow2 scales | 64 bf16 rope), CSR top-k indices and a
preallocated ``out``. Torch is the reference only (not timed); Gluon's
``sparse_mla_fwd`` is the other candidate.

Shape mapping (Kimi-K3.1-Pro prefill): ``heads`` = local heads (12 at TP8),
``tokens`` = query rows of the chunk (16384 at TP8), ``topk`` = keys per row.

``case`` is the index stream as the call sites build it:
- fixed: ``topk`` entries per row, -1 past the valid count (DCP non-compact).
- ragged: min(pos + 1, topk) valid entries per row and no -1 (non-DCP).
- holes: fixed, plus rows with no valid entry, rows shorter than one tile and
  -1 inside the valid prefix.

``q_gain`` scales q: at 1 the softmax is near uniform, at 30 it is sharp, so a
missed rescale or a dropped Q residual shows in the output.

``test_sparse_mla_fp8ds_past_4gib`` reads rows below 2 GiB, between 2 and 4 GiB
and past 4 GiB of a 5 GiB pool, as the non-DCP call hands the kernel its whole
block-row space. ``check_q_out_past_4gib`` does the same for q and out, whose
tokens it spaces 96 MiB apart.

The other checks run the call forms the sweep does not: int64 indices, a
``[nb, 64, 656]`` paged pool, CUDA-graph replay after warmup and a first call
on a device other than the current one.
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.sparse_mla import (
    MIN_TOKENS,
    _get_launcher,
    flydsl_sparse_mla_fp8ds_fwd,
    flydsl_sparse_mla_fp8ds_min_tokens,
    flydsl_sparse_mla_fp8ds_supported,
    flydsl_sparse_mla_fp8ds_warmup,
)
from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950"]
KV_LORA_RANK = 512
ROPE_DIM = 64
# fp8_ds_mla record: 512 fp8 latent, 4 f32 per-128 scales, 64 bf16 rope.
RECORD_BYTES = KV_LORA_RANK + 4 * 4 + ROPE_DIM * 2
SCALE = (KV_LORA_RANK + ROPE_DIM) ** -0.5
# Query rows the reference handles at once: [rows, topk, 576] f64 keys.
REF_CHUNK = 64
POOL_BYTES = 5 * 2**30
# check_q_out_past_4gib: tokens 22..42 of 48 start between 2 and 4 GiB of
# the base, 43.. past 4 GiB.
FAR_TOKENS = 48
FAR_PITCH = 48 * 2**20  # bf16 elements


def make_cache(num_slots, gen):
    """[num_slots, 656] uint8 records in the arch's native e4m3, with pow2
    per-128 scales that differ per block, as the fp8_ds_mla writer stores them."""
    latent = (torch.randn(num_slots, KV_LORA_RANK, generator=gen) * 0.3).to(dtypes.fp8)
    scales = torch.exp2(torch.randint(-6, 1, (num_slots, 4), generator=gen).float())
    rope = (torch.randn(num_slots, ROPE_DIM, generator=gen) * 0.5).to(dtypes.bf16)
    return torch.cat(
        [latent.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)],
        dim=1,
    )


def make_indices(case, tokens, topk, num_slots, gen):
    """(indptr, indices, has_invalid) for one of the ``case`` index streams."""
    positions = torch.randint(0, 3 * topk, (tokens,), generator=gen)
    edges = torch.tensor([0, 1, topk - 1, topk])[:tokens]
    positions[: len(edges)] = edges
    lens = torch.clamp(positions + 1, max=topk)
    if case == "ragged":
        indptr = torch.zeros(tokens + 1, dtype=torch.int32)
        indptr[1:] = lens.cumsum(0)
        indices = torch.randint(
            0, num_slots, (int(indptr[-1]),), generator=gen, dtype=torch.int32
        )
        return indptr, indices, False
    if case == "holes":
        edges = torch.tensor([0, 1, 63, 64, 65, topk - 1, topk, 0])[:tokens]
        lens = torch.randint(0, topk + 1, (tokens,), generator=gen)
        lens[: len(edges)] = edges
    slots = torch.randint(
        0, num_slots, (tokens, topk), generator=gen, dtype=torch.int32
    )
    indices = torch.where(torch.arange(topk) < lens[:, None], slots, -1)
    if case == "holes":
        holes = torch.rand(tokens, topk, generator=gen) < 0.1
        holes[: len(edges)] = False
        indices[holes] = -1
    indptr = torch.arange(tokens + 1, dtype=torch.int32) * topk
    return indptr, indices.flatten(), True


def make_q(tokens, heads, q_gain, gen):
    q = torch.randn(tokens, heads, KV_LORA_RANK + ROPE_DIM, generator=gen)
    return (q * 0.5 * q_gain).to(dtypes.bf16)


def dequant(cache):
    """[N, 656] records -> f64 [N, 576] keys (scaled latent | rope)."""
    n = cache.shape[0]
    latent = cache[:, :KV_LORA_RANK].contiguous().view(dtypes.fp8).float()
    scales = cache[:, KV_LORA_RANK : KV_LORA_RANK + 16].contiguous().view(dtypes.fp32)
    rope = cache[:, KV_LORA_RANK + 16 :].contiguous().view(dtypes.bf16).float()
    latent = latent.view(n, 4, -1) * scales.view(n, 4, 1)
    return torch.cat([latent.view(n, KV_LORA_RANK), rope], dim=1).double()


def run_torch(q, cache, indptr, indices, scale):
    """f64 (out, natural-log lse) over each row's entries >= 0; a row with none
    gives out 0 and lse -inf."""
    kv = dequant(cache)
    tokens, heads, _ = q.shape
    out = torch.zeros(tokens, heads, KV_LORA_RANK, dtype=torch.float64)
    lse = torch.full((tokens, heads), float("-inf"), dtype=torch.float64)
    starts = indptr[:-1].long()
    lens = (indptr[1:] - indptr[:-1]).long()
    # One -1 past the end, for the positions past a row's length.
    padded = torch.cat([indices.long(), torch.full((1,), -1, dtype=torch.long)])
    for r0 in range(0, tokens, REF_CHUNK):
        r1 = min(r0 + REF_CHUNK, tokens)
        width = int(lens[r0:r1].max())
        if width == 0:
            continue
        pos = torch.arange(width)
        inside = pos < lens[r0:r1, None]
        slot = padded[torch.where(inside, starts[r0:r1, None] + pos, indices.numel())]
        k = kv[slot.clamp(min=0)]
        s = torch.einsum("chd,cwd->chw", q[r0:r1].double(), k) * scale
        s = s.masked_fill((slot < 0)[:, None, :], float("-inf"))
        row_lse = torch.logsumexp(s, dim=-1)
        p = torch.exp(s - row_lse[..., None]).nan_to_num(nan=0.0)
        out[r0:r1] = torch.einsum("chw,cwd->chd", p, k[..., :KV_LORA_RANK])
        lse[r0:r1] = row_lse
    return out, lse


def check_candidate(name, out, lse, ref_out, ref_lse, return_lse):
    """Assert one candidate's (out, lse) against the reference; returns the
    out mismatch fraction."""
    live = ref_lse[:, 0] > float("-inf")
    # Gluon gives NaN out for a row with no valid key (FlyDSL gives 0, -inf),
    # and is itself up to ~1.2e-3 off the f64 reference.
    rows = None if name == "flydsl" else live
    atol = 1e-3 if name == "flydsl" else 2e-3
    err = checkAllclose(
        ref_out.float(),
        out.float(),
        rtol=2e-2,
        atol=atol,
        mask=None if rows is None else rows[:, None, None],
        msg=f"{name}: out ",
    )
    assert err == 0, f"{name}: {err:.2%} of out outside rtol/atol"
    if live.any():
        # Element-wise at the output's scale misses a small gain error.
        delta = (out.double() - ref_out)[live].norm() / ref_out[live].norm()
        assert delta < 1e-2, f"{name}: relative error {delta:.2e}"
    if name == "flydsl":
        assert not out[~live].any(), "flydsl: a row with no valid key is not 0"
        assert (lse is not None) == return_lse
    if return_lse:
        lse_err = checkAllclose(
            ref_lse.float(),
            lse.float(),
            rtol=1e-4,
            atol=1e-3,
            mask=None if rows is None else rows[:, None],
            msg=f"{name}: lse ",
        )
        assert lse_err == 0, f"{name}: {lse_err:.2%} of lse outside rtol/atol"
    return err


def roofline(ret, name, us, heads, tokens, indices, return_lse):
    n_keys = int((indices >= 0).sum())
    # QK over 576 dims and PV over 512, per kept key and head.
    flops = 2 * heads * n_keys * (KV_LORA_RANK + ROPE_DIM + KV_LORA_RANK)
    nbytes = (
        tokens * heads * (KV_LORA_RANK + ROPE_DIM) * 2
        + tokens * heads * KV_LORA_RANK * 2
        + (tokens * heads * 4 if return_lse else 0)
        + n_keys * RECORD_BYTES
        + indices.numel() * 4
    )
    ret[f"{name} us"] = us
    ret[f"{name} TFLOPS"] = flops / us / 1e6
    ret[f"{name} TB/s"] = nbytes / us / 1e6


def candidates(q, kv, indptr, indices, has_invalid, return_lse):
    """The model's call on each kernel, each into its own NaN-filled out."""

    def call(fwd):
        out = torch.full(
            (q.shape[0], q.shape[1], KV_LORA_RANK), float("nan"), dtype=dtypes.bf16
        )
        return lambda: fwd(
            q,
            kv,
            indptr,
            indices,
            SCALE,
            has_invalid=has_invalid,
            out=out,
            return_lse=return_lse,
        )

    return {"flydsl": call(flydsl_sparse_mla_fp8ds_fwd), "gluon": call(sparse_mla_fwd)}


@benchmark()
def test_sparse_mla_fp8ds(heads, tokens, topk, case, return_lse, q_gain):
    gen = torch.Generator(device="cuda").manual_seed(heads * 1000 + tokens)
    num_slots = 3 * topk
    cache = make_cache(num_slots, gen)
    # One record per page, as the model hands the cache over.
    kv = cache.unsqueeze(1)
    indptr, indices, has_invalid = make_indices(case, tokens, topk, num_slots, gen)
    q = make_q(tokens, heads, q_gain, gen)
    assert flydsl_sparse_mla_fp8ds_supported(
        q, kv, indptr, indices, has_invalid=has_invalid, return_lse=return_lse
    )
    ref_out, ref_lse = run_torch(q, cache, indptr, indices, SCALE)

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates(q, kv, indptr, indices, has_invalid, return_lse).items():
        (out, lse), us = run_perftest(fn)
        ret[f"{name} err"] = check_candidate(
            name, out, lse, ref_out, ref_lse, return_lse
        )
        roofline(ret, name, us, heads, tokens, indices, return_lse)
    return ret


@benchmark()
def test_sparse_mla_fp8ds_past_4gib(heads, tokens, topk):
    gen = torch.Generator(device="cuda").manual_seed(3)
    num_slots = POOL_BYTES // RECORD_BYTES
    small = make_cache(3 * topk, gen)
    n = small.shape[0]
    # The rows that get read: below 2 GiB, between 2 and 4 GiB, past 4 GiB.
    lines = [0, 2**31 // RECORD_BYTES + 1, 2**32 // RECORD_BYTES + 1, num_slots]
    counts = [n // 3, n // 3, n - 2 * (n // 3)]
    slots = torch.cat(
        [
            lo + torch.randperm(hi - lo, generator=gen)[:c]
            for lo, hi, c in zip(lines[:-1], lines[1:], counts)
        ]
    )
    big = torch.empty(num_slots, RECORD_BYTES, dtype=torch.uint8)
    big[slots] = small
    indptr, local, has_invalid = make_indices("ragged", tokens, topk, n, gen)
    indices = slots[local.long()].to(torch.int32)
    offsets = indices.long() * RECORD_BYTES
    assert int(offsets.max()) >= 2**32
    assert bool(((offsets >= 2**31) & (offsets < 2**32)).any())
    q = make_q(tokens, heads, 1.0, gen)
    ref_out, ref_lse = run_torch(q, small, indptr, local, SCALE)
    # The same kernel over the compact cache with local ids does the same work
    # in the same order, so the big pool must give the same bits.
    out_small, lse_small = flydsl_sparse_mla_fp8ds_fwd(
        q,
        small.unsqueeze(1),
        indptr,
        local,
        SCALE,
        has_invalid=has_invalid,
        return_lse=True,
    )

    ret = {"gfx": get_gfx_runtime()}
    kv = big.unsqueeze(1)
    for name, fn in candidates(q, kv, indptr, indices, has_invalid, True).items():
        (out, lse), us = run_perftest(fn)
        if name == "flydsl":
            assert torch.equal(out, out_small) and torch.equal(lse, lse_small)
        ret[f"{name} err"] = check_candidate(name, out, lse, ref_out, ref_lse, True)
        roofline(ret, name, us, heads, tokens, indices, True)
    return ret


def check_supported_gate():
    """Calls outside the kernel's slice are declined, not run."""
    gen = torch.Generator(device="cuda").manual_seed(1)
    kv = make_cache(64, gen).unsqueeze(1)
    indptr, indices, _ = make_indices("ragged", 4, 64, 64, gen)
    q = make_q(4, 16, 1.0, gen)
    call = {"q": q, "kv_buffer": kv, "kv_indptr": indptr, "kv_indices": indices}
    assert flydsl_sparse_mla_fp8ds_supported(**call)
    padded_pitch = torch.zeros(4, 16, RECORD_BYTES + 16, dtype=torch.uint8)
    q1 = make_q(1, 16, 1.0, gen)
    declined = {
        "q token stride of 2^31": {
            "q": q1.as_strided(q1.shape, (2**31, q1.stride(1), 1)),
            "kv_indptr": indptr[:2],
        },
        "17 heads": {"q": make_q(4, 17, 1.0, gen)},
        "fp32 q": {"q": q.float()},
        "attention sink": {"attn_sink": torch.zeros(16)},
        "kv_scale": {"kv_scale": torch.ones(1)},
        "q_scale": {"q_scale": torch.ones(1)},
        "fp8 dots": {"dot_precision": "fp8"},
        "split-K": {"kv_splits": 2},
        "rope-free geometry": {"qk_rope_head_dim": 0},
        "padded page pitch": {"kv_buffer": padded_pitch[..., :RECORD_BYTES]},
        "584 B records": {"kv_buffer": torch.zeros(64, 1, 584, dtype=torch.uint8)},
        "indices on the host": {"kv_indices": indices.cpu()},
        "out narrower than 512": {"out": torch.empty(4, 16, 256, dtype=dtypes.bf16)},
    }
    for what, override in declined.items():
        assert not flydsl_sparse_mla_fp8ds_supported(**(call | override)), what
    aiter.logger.info("sparse_mla_fp8ds: %d unsupported calls declined", len(declined))


def check_min_tokens():
    """MIN_TOKENS, keyed by CDNA generation as vLLM's loader reads it, holds
    the threshold flydsl_sparse_mla_fp8ds_min_tokens gives."""
    cdna = {"gfx942": 3, "gfx950": 4}[get_gfx_runtime()]
    assert MIN_TOKENS[cdna] == flydsl_sparse_mla_fp8ds_min_tokens() > 0


def check_input_forms(topk=2048):
    """int64 indices and a [nb, 64, 656] paged pool give the bits of the
    int32 call on one record per page."""
    gen = torch.Generator(device="cuda").manual_seed(5)
    heads, tokens, block = 12, 300, 64
    num_slots = block * -(-3 * topk // block)
    cache = make_cache(num_slots, gen)
    indptr, indices, has_invalid = make_indices("holes", tokens, topk, num_slots, gen)
    q = make_q(tokens, heads, 30.0, gen)

    def run(kv, iptr, idx):
        assert flydsl_sparse_mla_fp8ds_supported(q, kv, iptr, idx)
        return flydsl_sparse_mla_fp8ds_fwd(
            q, kv, iptr, idx, SCALE, has_invalid=has_invalid, return_lse=True
        )

    out, lse = run(cache.unsqueeze(1), indptr, indices)
    ref_out, ref_lse = run_torch(q, cache, indptr, indices, SCALE)
    check_candidate("flydsl", out, lse, ref_out, ref_lse, True)
    forms = {
        "int64 indices": (cache.unsqueeze(1), indptr.long(), indices.long()),
        f"a [nb, {block}, 656] pool": (
            cache.view(-1, block, RECORD_BYTES),
            indptr,
            indices,
        ),
    }
    for what, args in forms.items():
        o, lse_o = run(*args)
        assert torch.equal(o, out) and torch.equal(lse_o, lse), what
    aiter.logger.info("sparse_mla_fp8ds: %s give the same bits", " and ".join(forms))


def check_graph_replay(topk=2048):
    """After warmup, capturing the call compiles nothing, and each replay
    follows the indices copied into the captured buffer."""
    gen = torch.Generator(device="cuda").manual_seed(6)
    # 6 heads: not in the default sweep, so the warmup is what compiles it.
    heads, tokens = 6, 200
    num_slots = 3 * topk
    kv = make_cache(num_slots, gen).unsqueeze(1)
    q = make_q(tokens, heads, 1.0, gen)
    # "fixed" streams share indptr, so only the indices change between replays.
    streams = [make_indices("fixed", tokens, topk, num_slots, gen) for _ in range(3)]
    indptr, indices, _ = streams[0]
    out = torch.empty(tokens, heads, KV_LORA_RANK, dtype=dtypes.bf16)
    call = {"has_invalid": True, "return_lse": True}

    flydsl_sparse_mla_fp8ds_warmup(
        heads=(heads,), has_invalid=(True,), return_lse=(True,)
    )
    compiled = _get_launcher.cache_info().misses
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert flydsl_sparse_mla_fp8ds_supported(
            q, kv, indptr, indices, out=out, **call
        )
        _, lse = flydsl_sparse_mla_fp8ds_fwd(
            q, kv, indptr, indices, SCALE, out=out, **call
        )
    assert _get_launcher.cache_info().misses == compiled, "compiled under capture"
    for _, new, _ in streams[1:]:
        indices.copy_(new)
        out.fill_(float("nan"))
        graph.replay()
        ref_out, ref_lse = flydsl_sparse_mla_fp8ds_fwd(
            q, kv, indptr, new, SCALE, **call
        )
        assert torch.equal(out, ref_out) and torch.equal(lse, ref_lse)
    aiter.logger.info(
        "sparse_mla_fp8ds: %d graph replays match eager calls", len(streams) - 1
    )


def check_other_device(topk=2048):
    """A first call (the warmup) on a device other than the current one
    compiles and runs there, and leaves the current device as it was."""
    if torch.cuda.device_count() < 2:
        aiter.logger.warning("sparse_mla_fp8ds other device: needs 2 GPUs; skipping")
        return
    current = torch.cuda.current_device()
    other = torch.device("cuda", (current + 1) % torch.cuda.device_count())
    gen = torch.Generator(device="cuda").manual_seed(7)
    heads, tokens = 16, 32
    num_slots = 3 * topk
    kv = make_cache(num_slots, gen).unsqueeze(1)
    indptr, indices, has_invalid = make_indices("fixed", tokens, topk, num_slots, gen)
    q = make_q(tokens, heads, 1.0, gen)
    args = (q, kv, indptr, indices)

    flydsl_sparse_mla_fp8ds_warmup(
        other, heads=(heads,), has_invalid=(has_invalid,), return_lse=(True,)
    )
    out_o, lse_o = flydsl_sparse_mla_fp8ds_fwd(
        *(a.to(other) for a in args), SCALE, has_invalid=has_invalid, return_lse=True
    )
    assert torch.cuda.current_device() == current
    out, lse = flydsl_sparse_mla_fp8ds_fwd(
        *args, SCALE, has_invalid=has_invalid, return_lse=True
    )
    assert torch.equal(out_o.to(out.device), out)
    assert torch.equal(lse_o.to(lse.device), lse)
    aiter.logger.info(
        "sparse_mla_fp8ds: a first call on %s matches cuda:%d", other, current
    )


def check_q_out_past_4gib(topk):
    """q and out with tokens FAR_PITCH apart, the last ones past 4 GiB of
    their base, give the bits of compact copies."""
    gen = torch.Generator(device="cuda").manual_seed(8)
    heads = 16
    num_slots = 3 * topk
    kv = make_cache(num_slots, gen).unsqueeze(1)
    indptr, indices, has_invalid = make_indices(
        "holes", FAR_TOKENS, topk, num_slots, gen
    )
    q = make_q(FAR_TOKENS, heads, 1.0, gen)
    out, lse = flydsl_sparse_mla_fp8ds_fwd(
        q, kv, indptr, indices, SCALE, has_invalid=has_invalid, return_lse=True
    )

    span = FAR_TOKENS * FAR_PITCH
    q_far = torch.zeros(span, dtype=dtypes.bf16).as_strided(
        q.shape, (FAR_PITCH, q.stride(1), 1)
    )
    q_far.copy_(q)
    out_far = torch.full((span,), float("nan"), dtype=dtypes.bf16).as_strided(
        out.shape, (FAR_PITCH, out.stride(1), 1)
    )
    assert flydsl_sparse_mla_fp8ds_supported(q_far, kv, indptr, indices, out=out_far)
    _, lse_far = flydsl_sparse_mla_fp8ds_fwd(
        q_far,
        kv,
        indptr,
        indices,
        SCALE,
        has_invalid=has_invalid,
        out=out_far,
        return_lse=True,
    )
    assert torch.equal(out_far, out) and torch.equal(lse_far, lse)
    aiter.logger.info("sparse_mla_fp8ds: q and out past 4 GiB give the same bits")


def has_free_memory(what, nbytes):
    """Whether the device has nbytes free plus 1 GiB of headroom; warns if not."""
    free, _ = torch.cuda.mem_get_info()
    if free >= nbytes + 2**30:
        return True
    aiter.logger.warning(
        "sparse_mla_fp8ds %s: needs %.1f GiB free, %.1f free; skipping",
        what,
        (nbytes + 2**30) / 2**30,
        free / 2**30,
    )
    return False


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl sparse_mla_fp8ds unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(12, 300), (16, 37), (8, 160), (1, 70), (4, 1), (12, 16384)],
        help="(heads, tokens) pairs; 12,16384 is the Kimi-K3.1-Pro TP8 chunk.\n"
        "    e.g.: -s 12,16384 16,37",
    )
    parser.add_argument(
        "-k",
        "--topk",
        type=int,
        nargs="*",
        default=[2048],
        help="Keys per row.\n    e.g.: -k 2048",
    )
    parser.add_argument(
        "-c",
        "--case",
        type=str,
        nargs="*",
        default=["fixed", "ragged", "holes"],
        choices=["fixed", "ragged", "holes"],
        help="Index stream (see the module docstring).\n    e.g.: -c holes",
    )
    parser.add_argument(
        "--return-lse",
        type=dtypes.str2bool,
        nargs="*",
        default=[False, True],
        help="Also return the LSE.\n    e.g.: --return-lse 1",
    )
    parser.add_argument(
        "--q-gain",
        type=float,
        nargs="*",
        default=[1.0, 30.0],
        help="q scale: 1 gives a near-uniform softmax, 30 a sharp one.\n"
        "    e.g.: --q-gain 30",
    )
    args = parser.parse_args()

    check_supported_gate()
    check_min_tokens()
    check_input_forms()
    check_graph_replay()
    check_other_device()

    df = [
        test_sparse_mla_fp8ds(heads, tokens, topk, case, return_lse, q_gain)
        for (heads, tokens), topk, case, return_lse, q_gain in itertools.product(
            args.shape, args.topk, args.case, args.return_lse, args.q_gain
        )
    ]
    aiter.logger.info(
        "sparse_mla_fp8ds summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )

    if has_free_memory("past 4 GiB", POOL_BYTES):
        df = [test_sparse_mla_fp8ds_past_4gib(16, 64, topk) for topk in args.topk]
        aiter.logger.info(
            "sparse_mla_fp8ds past 4 GiB summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
    # q and out: FAR_TOKENS * FAR_PITCH bf16 each.
    if has_free_memory("q and out past 4 GiB", 4 * FAR_TOKENS * FAR_PITCH):
        for topk in args.topk:
            check_q_out_past_4gib(topk)


if __name__ == "__main__":
    main()
