# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1 (CSA2) compressor boundary + ring update, FlyDSL on gfx1250.

Checks ``flydsl_compress_attn_v41`` / ``flydsl_update_compressor_states_v41``
against a PyTorch reference of ATOM's Triton ``fused_compress_attn`` /
``update_compressor_states`` (``atom/model_ops/v4_kernels``) at the shapes
V4.1's ``compress_batch`` drives on a DEP4 rank: ratio 2 (layers 2/8/14, fp32
``wkv_gate`` halves [T, 1024]) and ratio 1 (layer 20, bf16 values [T, 512]
that are their own gate), head_dim 512, RoPE 64, a 7-slot ring.

decode T = 1 .. 512: T requests of one token each, plans sentinel-padded to a
CUDAGraph capacity, the ring update in the same launch. prefill T = 2048 ..
16384: four requests (two mid-group prefixes), the ring update its own launch
over the write buffer's capacity.

With ``--atom PATH`` (an ATOM checkout) the Triton kernels are also checked and
timed side by side.
"""

import argparse
import sys

import pandas as pd
import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.compress_attn_v41 import (
    compress_attn_v41_supported,
    flydsl_compress_attn_v41,
    flydsl_update_compressor_states_v41,
)
from aiter.test_common import run_perftest

D, RD, RING, EPS = 512, 64, 7, 1e-6
DECODE_T = (1, 8, 64, 512)
PREFILL_T = (2048, 8192, 16384)
WRITE_CAPACITY = 3072  # V4.1's write-plan buffer at max_bs 512, 5 draft tokens
MAX_POS = 1 << 16

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_gfx_runtime() not in ("gfx1250", "gfx1250-strict"),
    reason="gfx1250 only",
)


def _plans(extend, context, ratio, decode):
    """``make_compress_plans`` for one ratio, no overlap, no draft tokens."""
    rows, write = [], []
    ragged = 0
    for b, (n, ctx) in enumerate(zip(extend, context)):
        start = ctx - n
        for j in range(n):
            pos = start + j
            row = [ragged + j, b, pos, max(ratio - 1 - j, 0)]
            if (pos + 1) % ratio == 0:
                rows.append(row)
            if pos >= ctx - ratio:
                write.append(row[:3] + [0])
        ragged += n
    if decode:  # CUDAGraph slices: bs * ceil(1 / ratio), bs * min(1, ratio)
        ccap, wcap = len(extend), len(extend)
    else:
        ccap, wcap = len(rows), WRITE_CAPACITY
    pad = lambda r, cap: r + [[-1, -1, -1, -1]] * (cap - len(r))
    return (
        torch.tensor(pad(rows, ccap), dtype=torch.int32, device="cuda").view(-1, 4),
        torch.tensor(pad(write, wcap), dtype=torch.int32, device="cuda").view(-1, 4),
    )


def make_inputs(T, ratio, mode, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    if mode == "decode":
        bs = T
        extend = [1] * bs
        context = torch.randint(
            ratio * 3, 8192, (bs,), generator=g, device=dev
        ).tolist()
    else:
        bs = 4
        extend = [T // 4] * 4
        prefix = [0, 1001, 37, 4096]
        context = [p + n for p, n in zip(prefix, extend)]
    plan, write_plan = _plans(extend, context, ratio, mode == "decode")

    if ratio == 1:
        values = torch.randn(T, D, generator=g, device=dev).to(torch.bfloat16)
        scores = values
    else:
        wkv = torch.randn(T, 2 * D, generator=g, device=dev)
        values, scores = wkv.chunk(2, dim=-1)
    slots = bs + 5
    entry = 2 * RING * D + 96  # the ring fields sit in a wider per-request entry
    arena = torch.randn(slots, entry, generator=g, device=dev)
    kv_state = arena[:, : RING * D].view(slots, RING, D)
    score_state = arena[:, RING * D : 2 * RING * D].view(slots, RING, D)
    slot_map = torch.randperm(slots, generator=g, device=dev)[:bs].to(torch.int32)

    kpb = 64 // ratio
    max_blocks = (max(context) // ratio + kpb - 1) // kpb
    pages = bs * max_blocks + 3
    pool = torch.zeros(pages, kpb + 2, D, dtype=torch.bfloat16, device=dev)
    kv_cache = pool[:, :kpb]  # strided pages, as a pool view is
    block_tables = (
        torch.randperm(pages, generator=g, device=dev)[: bs * max_blocks]
        .view(bs, max_blocks)
        .to(torch.int32)
    )

    inv = 1.0 / (
        10000 ** (torch.arange(0, RD, 2, device=dev, dtype=torch.float32) / RD)
    )
    freqs = torch.outer(torch.arange(MAX_POS, device=dev, dtype=torch.float32), inv)
    return {
        "kv_in": values,
        "score_in": scores,
        "kv_state": kv_state,
        "score_state": score_state,
        "plan": plan,
        "write_plan": write_plan,
        "slots": slot_map,
        "ape": 0.1 * torch.randn(ratio, D, generator=g, device=dev),
        "rms_weight": (1 + 0.1 * torch.randn(D, generator=g, device=dev)).to(
            torch.bfloat16
        ),
        "cos": freqs.cos().to(torch.bfloat16).view(MAX_POS, 1, 1, RD // 2),
        "sin": freqs.sin().to(torch.bfloat16).view(MAX_POS, 1, 1, RD // 2),
        "kv_cache": kv_cache,
        "block_tables": block_tables,
        "ratio": ratio,
        "mode": mode,
        "ring_in_launch": mode == "decode",
    }


def clone_state(inp):
    """Fresh outputs: ring fields (in a copied arena), cache pages, latent."""
    out = dict(inp)
    for k in ("kv_state", "score_state"):
        base = inp[k]
        full = torch.empty_strided(
            base.shape, base.stride(), dtype=base.dtype, device=base.device
        )
        full.copy_(base)
        out[k] = full
    out["kv_cache"] = inp["kv_cache"].clone()
    out["latent"] = torch.zeros(
        inp["plan"].shape[0], D, dtype=torch.bfloat16, device="cuda"
    )
    return out


def reference(inp):
    """ATOM's Triton semantics in PyTorch, all plan rows at once."""
    ratio = inp["ratio"]
    plan = inp["plan"].long()
    live = plan[:, 2] >= 0
    rag, bat, pos, wl = plan[live].unbind(1)
    slot = inp["slots"].long()[bat]
    kv_in, sc_in = inp["kv_in"].float(), inp["score_in"].float()
    ape = inp["ape"]
    kvs, scs = [], []
    for k in range(ratio):
        s = pos - (ratio - 1 - k)
        row = (rag - (ratio - 1 - k)).clamp(min=0)
        from_state = (k < wl)[:, None]
        pad = (s < 0)[:, None]
        ring = s.clamp(min=0) % RING
        kv = torch.where(from_state, inp["kv_state"][slot, ring], kv_in[row])
        sc = torch.where(
            from_state, inp["score_state"][slot, ring], sc_in[row] + ape[k]
        )
        kvs.append(torch.where(pad, 0.0, kv))
        scs.append(torch.where(pad, float("-inf"), sc))
    w = torch.softmax(torch.stack(scs), dim=0)
    comp = (w * torch.stack(kvs)).sum(0)
    normed = comp * torch.rsqrt(comp.pow(2).mean(-1, keepdim=True) + EPS)
    normed = normed * inp["rms_weight"].float()
    latent = torch.zeros(plan.shape[0], D, dtype=torch.bfloat16, device="cuda")
    latent[live] = normed.to(torch.bfloat16)

    comp_pos = (pos // ratio) * ratio
    cos = inp["cos"].view(MAX_POS, -1)[comp_pos].float()
    sin = inp["sin"].view(MAX_POS, -1)[comp_pos].float()
    rot = normed.clone()
    ev, od = normed[:, D - RD :: 2], normed[:, D - RD + 1 :: 2]
    rot[:, D - RD :: 2] = ev * cos - od * sin
    rot[:, D - RD + 1 :: 2] = od * cos + ev * sin
    cache = inp["kv_cache"].clone()
    ci = pos // ratio
    kpb = cache.shape[1]
    phys = inp["block_tables"].long()[bat, ci // kpb]
    cache[phys, ci % kpb] = rot.to(torch.bfloat16)

    kv_state, score_state = inp["kv_state"].clone(), inp["score_state"].clone()
    wp = inp["write_plan"].long()
    wp = wp[wp[:, 2] >= 0]
    wslot = inp["slots"].long()[wp[:, 1]]
    dst = wp[:, 2] % RING
    kv_state[wslot, dst] = kv_in[wp[:, 0]]
    score_state[wslot, dst] = sc_in[wp[:, 0]] + ape[wp[:, 2] % ratio]
    return {
        "latent": latent,
        "kv_cache": cache,
        "kv_state": kv_state,
        "score_state": score_state,
    }


def run_flydsl(o):
    ring = o["ring_in_launch"]
    flydsl_compress_attn_v41(
        kv_in=o["kv_in"],
        score_in=o["score_in"],
        kv_state=o["kv_state"],
        score_state=o["score_state"],
        plan_gpu=o["plan"],
        state_slot_mapping=o["slots"],
        ape=o["ape"],
        rms_weight=o["rms_weight"],
        rms_eps=EPS,
        cos_cache=o["cos"],
        sin_cache=o["sin"],
        kv_cache=o["kv_cache"] if o.get("scatter", True) else None,
        block_tables=o["block_tables"] if o.get("scatter", True) else None,
        ratio=o["ratio"],
        head_dim=D,
        rope_head_dim=RD,
        latent_out=o["latent"] if o.get("echo", True) else None,
        write_plan=o["write_plan"] if ring else None,
        geometry=o.get("geometry"),
    )
    if not ring:
        flydsl_update_compressor_states_v41(
            o["kv_in"],
            o["score_in"],
            o["ape"],
            o["kv_state"],
            o["score_state"],
            write_plan=o["write_plan"],
            state_slot_mapping=o["slots"],
            ratio=o["ratio"],
            geometry=o.get("geometry"),
        )


_ATOM = {}


def run_triton(o):
    fca, ucs, plan_cls = _ATOM["fca"], _ATOM["ucs"], _ATOM["plan"]
    ring = o["ring_in_launch"]
    plan = plan_cls(
        compress_plan_gpu=o["plan"],
        write_plan_gpu=o["write_plan"],
        num_compress=int(o["plan"].shape[0]),
        num_write=int(o["write_plan"].shape[0]),
    )
    fca(
        kv_in=o["kv_in"],
        score_in=o["score_in"],
        kv_state=o["kv_state"],
        score_state=o["score_state"],
        plan=plan,
        state_slot_mapping=o["slots"],
        ape=o["ape"],
        rms_weight=o["rms_weight"],
        rms_eps=EPS,
        cos_cache=o["cos"],
        sin_cache=o["sin"],
        kv_cache=o["kv_cache"],
        block_tables=o["block_tables"],
        k_per_block=o["kv_cache"].shape[1],
        overlap=False,
        ratio=o["ratio"],
        head_dim=D,
        rope_head_dim=RD,
        quant_mode="none",
        latent_out=o["latent"],
        write_plan=o["write_plan"] if ring else None,
    )
    if not ring:
        ucs(
            o["kv_in"],
            o["score_in"],
            o["ape"],
            o["kv_state"],
            o["score_state"],
            write_plan=o["write_plan"],
            state_slot_mapping=o["slots"],
            ratio=o["ratio"],
            overlap=False,
        )


def check(out, ref, tag, outputs=("latent", "kv_cache")):
    errs = {}
    for k in outputs:
        a, b = out[k].float(), ref[k].float()
        diff = (a - b).abs()
        errs[k] = diff.max().item()
        # bf16 rounding of a value that differs in the last fp32 bits: one ulp
        bad = diff > 1e-2 + 1e-2 * b.abs()
        assert not bad.any(), f"{tag} {k}: {bad.sum().item()} mismatches, max {errs[k]}"
    for k in ("kv_state", "score_state"):
        diff = (out[k] - ref[k]).abs().max().item()
        errs[k] = diff
        assert diff == 0.0, f"{tag} {k}: max diff {diff}"
    return errs


def time_us(fns, inp, reps=3):
    """Each function's best of ``reps`` interleaved profiler runs (kernel time,
    rotating inputs): a process's first runs pay for fresh allocations."""
    o = clone_state(inp)
    best = [float("inf")] * len(fns)
    for _ in range(reps):
        for i, fn in enumerate(fns):
            best[i] = min(best[i], run_perftest(fn, o, num_iters=100, num_warmup=10)[1])
    return best


@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize(
    "T,mode", [(t, "decode") for t in DECODE_T] + [(t, "prefill") for t in PREFILL_T]
)
def test_compress_attn_v41(T, mode, ratio):
    inp = make_inputs(T, ratio, mode)
    ref = reference(inp)
    out = clone_state(inp)
    run_flydsl(out)
    torch.cuda.synchronize()
    check(out, ref, f"T={T} {mode} r{ratio}")


@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize("geometry", [(1, 1), (2, 2), (3, 4), (4, 1)])
def test_geometry(ratio, geometry):
    """Odd task counts: blocks mixing compress, ring and idle tasks."""
    inp = make_inputs(37, ratio, "decode", seed=1)
    ref = reference(inp)
    out = clone_state(inp)
    out["geometry"] = geometry
    run_flydsl(out)
    torch.cuda.synchronize()
    check(out, ref, f"geometry {geometry} r{ratio}")


@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize(
    "variant",
    ["no_scatter", "no_echo", "fp32_tables", "strided_tables", "fp32_r1_gate"],
)
def test_variants(ratio, variant):
    inp = make_inputs(
        64, ratio, "prefill" if variant == "no_echo" else "decode", seed=2
    )
    if variant == "fp32_tables":
        inp["rms_weight"] = inp["rms_weight"].float()
        inp["cos"], inp["sin"] = inp["cos"].float(), inp["sin"].float()
    if variant == "strided_tables":  # rows of a wider table
        for k in ("cos", "sin"):
            wide = torch.zeros(MAX_POS, RD, dtype=torch.bfloat16, device="cuda")
            wide[:, : RD // 2] = inp[k].view(MAX_POS, -1)
            inp[k] = wide[:, : RD // 2]
    if variant == "fp32_r1_gate":  # fp32 values with a gate of their own
        inp["kv_in"] = inp["kv_in"].float()
        inp["score_in"] = torch.randn_like(inp["kv_in"])
    ref = reference(inp)
    out = clone_state(inp)
    out["scatter"] = variant != "no_scatter"
    out["echo"] = variant != "no_echo"
    run_flydsl(out)
    torch.cuda.synchronize()
    outputs = {"no_scatter": ("latent",), "no_echo": ("kv_cache",)}.get(
        variant, ("latent", "kv_cache")
    )
    check(out, ref, variant, outputs)


@pytest.mark.parametrize("ratio", [2, 1])
def test_stale_sentinels(ratio):
    """Sentinel rows whose other fields are out of range write and read nothing."""
    inp = make_inputs(37, ratio, "decode", seed=3)
    for k in ("plan", "write_plan"):
        p = inp[k]
        dead = p[:, 2] < 0
        p[dead] = torch.tensor(
            [1 << 30, 1 << 30, -1, 5], dtype=torch.int32, device="cuda"
        )
    ref = reference(inp)
    for geometry in [(2, 4), (1, 4), (4, 2)]:
        out = clone_state(inp)
        out["geometry"] = geometry
        run_flydsl(out)
        torch.cuda.synchronize()
        check(out, ref, f"stale sentinels {geometry}")


def test_supported_builds():
    """Every configuration ``compress_attn_v41_supported`` accepts runs."""
    for head_dim, rd in [(128, 64), (256, 32), (384, 64), (512, 64)]:
        assert compress_attn_v41_supported(
            ratio=2, overlap=False, head_dim=head_dim, rope_head_dim=rd
        )
        T, bs = 16, 4
        kv = torch.randn(T, 2 * head_dim, device="cuda")
        state = torch.randn(bs, RING, head_dim, device="cuda")
        plan = torch.tensor(
            [[2 * i + 1, i, 101 + 2 * i, 1] for i in range(bs)],
            dtype=torch.int32,
            device="cuda",
        )
        cos = torch.randn(MAX_POS, rd // 2, device="cuda").to(torch.bfloat16)
        latent = torch.zeros(bs, head_dim, dtype=torch.bfloat16, device="cuda")
        flydsl_compress_attn_v41(
            kv_in=kv[:, :head_dim],
            score_in=kv[:, head_dim:],
            kv_state=state,
            score_state=state.clone(),
            plan_gpu=plan,
            state_slot_mapping=torch.arange(bs, dtype=torch.int32, device="cuda"),
            ape=torch.zeros(2, head_dim, device="cuda"),
            rms_weight=torch.ones(head_dim, device="cuda"),
            rms_eps=EPS,
            cos_cache=cos,
            sin_cache=cos,
            kv_cache=None,
            block_tables=None,
            ratio=2,
            head_dim=head_dim,
            rope_head_dim=rd,
            latent_out=latent,
        )
        torch.cuda.synchronize()
        assert latent.float().abs().sum() > 0


def test_wrapper_errors():
    inp = make_inputs(8, 2, "decode")
    o = clone_state(inp)
    o["block_tables"] = None  # a cache without its tables
    with pytest.raises(ValueError):
        flydsl_compress_attn_v41(
            kv_in=o["kv_in"],
            score_in=o["score_in"],
            kv_state=o["kv_state"],
            score_state=o["score_state"],
            plan_gpu=o["plan"],
            state_slot_mapping=o["slots"],
            ape=o["ape"],
            rms_weight=o["rms_weight"],
            rms_eps=EPS,
            cos_cache=o["cos"],
            sin_cache=o["sin"],
            kv_cache=o["kv_cache"],
            block_tables=None,
            ratio=2,
            head_dim=D,
            rope_head_dim=RD,
        )
    # no row in this forward: nothing to do, no launch
    flydsl_update_compressor_states_v41(
        o["kv_in"][:0],
        o["score_in"][:0],
        o["ape"],
        o["kv_state"],
        o["score_state"],
        write_plan=o["write_plan"],
        state_slot_mapping=o["slots"],
        ratio=2,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--atom",
        default=None,
        help="ATOM checkout: also check / time its Triton kernels",
    )
    ap.add_argument("-r", "--ratio", type=int, nargs="*", default=[2, 1])
    ap.add_argument("-t", "--tokens", type=int, nargs="*", default=None)
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    if args.atom:
        sys.path.insert(0, args.atom)
        from atom.model_ops.v4_kernels.compress_plan import CompressPlan
        from atom.model_ops.v4_kernels.fused_compress import fused_compress_attn
        from atom.model_ops.v4_kernels.state_writes import update_compressor_states

        _ATOM.update(
            fca=fused_compress_attn, ucs=update_compressor_states, plan=CompressPlan
        )

    cases = [(t, "decode") for t in DECODE_T] + [(t, "prefill") for t in PREFILL_T]
    if args.tokens:
        cases = [c for c in cases if c[0] in args.tokens]
    if (
        not args.no_perf
    ):  # the first profiled runs of a process pay for fresh allocations
        inp = make_inputs(64, 2, "decode")
        time_us([run_flydsl] + ([run_triton] if _ATOM else []), inp, reps=1)
    rows = []
    for ratio in args.ratio:
        for T, mode in cases:
            inp = make_inputs(T, ratio, mode)
            ref = reference(inp)
            out = clone_state(inp)
            run_flydsl(out)
            torch.cuda.synchronize()
            errs = check(out, ref, f"T={T} {mode} r{ratio}")
            row = {
                "ratio": ratio,
                "mode": mode,
                "T": T,
                "rows": int((inp["plan"][:, 2] >= 0).sum()),
            }
            row.update({f"err_{k}": v for k, v in errs.items()})
            if _ATOM:
                tri = clone_state(inp)
                run_triton(tri)
                torch.cuda.synchronize()
                terr = check(tri, ref, f"triton T={T} {mode} r{ratio}")
                row["fd_vs_tr_cache"] = (
                    (out["kv_cache"].float() - tri["kv_cache"].float())
                    .abs()
                    .max()
                    .item()
                )
                row["tr_err_cache"] = terr["kv_cache"]
            if not args.no_perf:
                if _ATOM:
                    row["triton_us"], row["flydsl_us"] = time_us(
                        [run_triton, run_flydsl], inp
                    )
                    row["speedup"] = row["triton_us"] / row["flydsl_us"]
                else:
                    (row["flydsl_us"],) = time_us([run_flydsl], inp)
            rows.append(row)
            print(row, flush=True)
    df = pd.DataFrame(rows)
    print(df.to_markdown(index=False, floatfmt=".4g"))


if __name__ == "__main__":
    main()
