# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
r"""DeepSeek-V4.1-Flash MegaMoEV2 checks on gfx950: the DSpark draft MoE's BF16 return, and the per-bucket
small-input knob tables.

--check draft: the DSpark draft MoE (128 routed experts, topk 3, the shared expert computed apart) returns BF16
rows on every route, as the default MoE backend's MoRI combine does. On 8 ranks (16 experts a rank) it has the
small-input route (every rank sends BF16 GEMM2 rows) and the staged route above it; on 4 or 2 ranks the staged
route only. Checked: the instance's configs (staged p2p_quant "none", no aligned-pair Stage2, small-input
bf16_rows_always), the small-input route against the staged route (--staged-rtol) and the fp32 reference, on
uniform and skewed routes whose hot rank would pick FP8 rows by the rows it receives, staged calls against the
reference, and an instance built with the FP8 return (stage2_p2p_quant="fp8_blockwise_1x32"), which must be more
than --staged-rtol away (the check tells the two returns apart).

--check tables: the EP8 / EP4 V4.1-Flash small-input runtimes with their per-bucket knob tables
(mega_moe_config._V41_FLASH_EP8_SMALL_KNOBS / _V41_FLASH_EP4_SMALL_KNOBS) and again with the configs the layout
selects without them: every case (uniform, hot-expert and Zipf routes at each table bucket) must repeat its
output bit for bit.

    torchrun --nproc-per-node 8 test_mega_moe_v41.py --check draft
    torchrun --nproc-per-node 4 test_mega_moe_v41.py --check draft
    torchrun --nproc-per-node 8 test_mega_moe_v41.py --check tables
    torchrun --nproc-per-node 4 test_mega_moe_v41.py --check tables
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from test_mega_moe_v2 import (
    _all_ranks,
    _barrier,
    _cleanup,
    _make_inputs,
    _moe_reference,
    _quantize_weights,
    _rel_l2,
    _routed,
    _setup_dist,
    _staged_forward,
)

from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.kernels.mega_moe import (
    MegaMoEV2,
    mega_moe_config,
)
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
    ROUTE_SMALL_M,
)

DRAFT = {
    "model_dim": 5120,
    "inter_dim": 2304,
    "experts": 128,
    "topk": 3,
    "swiglu_limit": 10.0,
}
TARGET = dict(DRAFT, experts=384, topk=6)
_TABLES = ("_V41_FLASH_EP8_SMALL_KNOBS", "_V41_FLASH_EP4_SMALL_KNOBS")


class _Check:
    def __init__(self, rank):
        self.rank = rank
        self.failures = []

    def report(self, tag, ok, text):
        if self.rank == 0:
            print(f"[{tag}] {text} {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            self.failures.append(f"{tag} {text}")


def _instance(net, rank, world, device, seed, mtpr, **kwargs):
    pack = _quantize_weights(
        net["model_dim"], net["inter_dim"], net["experts"] // world, rank, seed, device
    )
    moe = MegaMoEV2(
        rank=rank,
        world_size=world,
        quant="a8w4",
        w1=pack[0],
        w1_scale=pack[1],
        w2=pack[2],
        w2_scale=pack[3],
        max_tok_per_rank=mtpr,
        routed=True,
        **kwargs,
        **net,
    )
    return moe, pack


def _inputs(n, net, rank, seed, device, zipf=0.0):
    return _make_inputs(
        n,
        net["model_dim"],
        net["experts"],
        net["topk"],
        rank,
        seed,
        device,
        force_fanout_boundary=False,
        inject_invalid_route=False,
        force_padding_boundary=False,
        zipf=zipf,
    )


def _hot(x, w, ids, n, share, topk):
    """The first ``n`` rows with ``share`` of every 5 routed to experts [0, topk) (rank 0's)."""
    xi, wi, ii = x[:n].clone(), w[:n].clone(), ids[:n].clone()
    hot = torch.arange(topk, dtype=ii.dtype, device=ii.device)
    ii[(torch.arange(n, device=ii.device) % 5) < share] = hot
    return xi, wi, ii


def _run_draft(args, rank, world, device):
    chk = _Check(rank)
    net = DRAFT
    # The small-input capacities production builds (MegaMoEV2's default: 256, 512 and, on 8 ranks, 1024).
    moe, pack = _instance(net, rank, world, device, args.seed, args.mtpr)
    ref_w = pack[4:]
    layout = (moe.world_size, moe.epr, moe.model_dim, moe.inter_dim)
    fused = layout in mega_moe_config.SMALL_M_ONLY_LAYOUTS
    # The largest small-input runtime the production default builds at this capacity (1024 on EP8 from
    # --mtpr 1024): fails when the constructor stops building the layout's default capacities.
    want_small = max(
        mega_moe_config.small_m_mtprs_for(
            moe.mtpr,
            mega_moe_config.default_small_m_mtprs(*layout),
            max_mtpr=mega_moe_config.small_m_max_mtpr(*layout),
        )
    )
    staged_quant = {e.config.p2p_quant for e in moe._bundle_plan.entries}
    aligned = any(e.config.stage2.aligned_pair for e in moe._bundle_plan.entries)
    small_rows = {
        c.fused_stage1.bf16_rows_always
        for runtime in moe._small_m_runtimes
        for c in runtime._configs.values()
    }
    ok = (
        layout in mega_moe_config.BF16_RETURN_LAYOUTS
        and staged_quant == {"none"}
        and not aligned
        and moe._large_m is None
        and (
            small_rows == {True} and moe.small_m_mtpr == want_small
            if fused
            else (small_rows == set() and moe.small_m_mtpr == 0)
        )
    )
    chk.report(
        "BF16RET",
        ok,
        f"layout={layout} mtpr={moe.mtpr} staged_p2p_quant={sorted(staged_quant)} aligned_pair={aligned} "
        f"small_m_mtpr={moe.small_m_mtpr} (want {want_small if fused else 0}) small_m_bf16_rows_always={sorted(small_rows)} "
        f"large_m={moe._large_m is not None}",
    )
    fp8, _ = _instance(
        net,
        rank,
        world,
        device,
        args.seed,
        args.mtpr,
        small_m_mtprs=(256, 512),
        stage2_p2p_quant="fp8_blockwise_1x32",
    )
    top = max(moe.small_m_mtpr, 512)
    x, w, ids = _inputs(top, net, rank, args.seed, device)
    cases = []
    if fused:
        rows = (1, 10, 36, 64, 120, 256, 448, 512, 513, 520, 576, 640, 768, 1000)
        for n in rows + (1024,):
            if n <= moe.small_m_mtpr:
                cases.append((f"uniform{n}", *(t[:n] for t in (x, w, ids)), n))
        for name, n, share in (
            ("hot60", 128, 3),
            ("one_rank", 64, 5),
            ("hot60", 448, 3),
            ("hot100", 512, 5),
            ("hot60", 640, 3),
            ("hot100", 1024, 5),
            ("one_rank", 768, 5),
        ):
            if n <= moe.small_m_mtpr:
                cases.append((name, *_hot(x, w, ids, n, share, moe.topk), n))
        # Uneven ranks above 512 rows: the EP-wide max_tokens picks the 1024-token runtime on every rank.
        if moe.small_m_mtpr >= 1024:
            tpr = [1024, 520, 3, 700, 513, 1, 900, 640][:world]
            n = tpr[rank]
            cases.append((f"uneven{tpr}", *(t[:n] for t in (x, w, ids)), max(tpr)))
        for name, xi, wi, ii, n in cases:
            out = _routed(moe, xi, wi, ii, n, ROUTE_SMALL_M).clone()
            _barrier()
            staged = _staged_forward(moe, xi, wi, ii).clone()
            _barrier()
            ref = _moe_reference(moe, xi, wi, ii, ref_w)
            rel_staged, rel_ref = _rel_l2(out, staged), _rel_l2(out, ref)
            ok = (
                rel_staged < args.staged_rtol
                and rel_ref < args.rtol
                and _all_ranks(torch.isfinite(out).all(), device)
            )
            chk.report(
                "BF16RET",
                ok,
                f"small_m {name} tpr={n} relL2_vs_staged={rel_staged:.6f} relL2_vs_ref={rel_ref:.6f}",
            )
    gen = torch.Generator(device=device).manual_seed(args.seed + 101 + rank)
    for n in (1, 10, 64, 256, 640, 2048, 4096):
        if n > moe.mtpr:
            continue
        xm = torch.randn(
            (n, net["model_dim"]), dtype=torch.bfloat16, device=device, generator=gen
        )
        wm = torch.rand(
            (n, moe.topk), dtype=torch.float32, device=device, generator=gen
        )
        wm = (wm / wm.sum(dim=1, keepdim=True)).contiguous()
        scores = torch.rand((n, net["experts"]), device=device, generator=gen)
        im = scores.argsort(dim=1)[:, : moe.topk].to(ids.dtype).contiguous()
        out = _staged_forward(moe, xm, wm, im).clone()
        _barrier()
        out_fp8 = _staged_forward(fp8, xm, wm, im).clone()
        _barrier()
        ref = _moe_reference(moe, xm, wm, im, ref_w)
        rel_ref, rel_fp8 = _rel_l2(out, ref), _rel_l2(out, out_fp8)
        ok = (
            rel_ref < args.rtol
            and rel_fp8 > args.staged_rtol
            and _all_ranks(torch.isfinite(out).all(), device)
        )
        chk.report(
            "BF16RET",
            ok,
            f"staged tpr={n} relL2_vs_ref={rel_ref:.6f} relL2_vs_fp8_return={rel_fp8:.6f} "
            f"fp8_return_relL2_vs_ref={_rel_l2(out_fp8, ref):.6f}",
        )
    del fp8
    _barrier()
    return chk


def _run_tables(args, rank, world, device):
    chk = _Check(rank)
    net = TARGET
    moe, _pack = _instance(
        net, rank, world, device, args.seed, args.mtpr, small_m_mtprs=(256, 512)
    )
    layout = (moe.world_size, moe.epr, moe.model_dim, moe.inter_dim)
    table = {
        mega_moe_config.V41_FLASH_EP8_LAYOUT: mega_moe_config._V41_FLASH_EP8_SMALL_KNOBS,
        mega_moe_config.V41_FLASH_EP4_LAYOUT: mega_moe_config._V41_FLASH_EP4_SMALL_KNOBS,
    }.get(layout)
    if table is None:
        raise ValueError(
            f"--check tables needs the EP8 or EP4 V4.1-Flash layout, got {layout}"
        )
    x, w, ids = _inputs(512, net, rank, args.seed, device)
    cases = []
    for bucket in sorted(table):
        for n in sorted({max(1, bucket * 3 // 4), bucket}):
            if n > 512:
                continue
            cases.append((f"uniform{n}", *(t[:n] for t in (x, w, ids)), n))
            cases.append((f"hot{n}", *_hot(x, w, ids, n, 3, moe.topk), n))
            cases.append(
                (f"zipf{n}", *_inputs(n, net, rank, args.seed + n, device, zipf=1.2), n)
            )

    def run_all():
        outs = []
        for _, xi, wi, ii, n in cases:
            outs.append(_routed(moe, xi, wi, ii, n, ROUTE_SMALL_M).clone())
            _barrier()
        return outs

    tuned_cfgs = [dict(runtime._configs) for runtime in moe._small_m_runtimes]
    tuned = run_all()
    saved = {name: getattr(mega_moe_config, name) for name in _TABLES}
    for name in _TABLES:
        setattr(mega_moe_config, name, {})
    mega_moe_config._fused_config.cache_clear()
    try:
        for runtime in moe._small_m_runtimes:
            runtime._configs = {
                bucket: mega_moe_config.select_fused_config(
                    bucket,
                    runtime.mtpr,
                    world_size=runtime.world_size,
                    experts_per_rank=runtime.epr,
                    model_dim=runtime.model_dim,
                    inter_dim=runtime.inter_dim,
                )
                for bucket in runtime._configs
            }
        changed = sum(
            runtime._configs[b] != cfgs[b]
            for runtime, cfgs in zip(moe._small_m_runtimes, tuned_cfgs)
            for b in cfgs
        )
        untuned = run_all()
    finally:
        for name, value in saved.items():
            setattr(mega_moe_config, name, value)
        mega_moe_config._fused_config.cache_clear()
        for runtime, cfgs in zip(moe._small_m_runtimes, tuned_cfgs):
            runtime._configs = cfgs
    chk.report(
        "TABLE",
        changed > 0,
        f"layout={layout} buckets={sorted(table)} configs_changed={changed}",
    )
    for (name, *_rest, n), a, b in zip(cases, tuned, untuned):
        diff = int((a != b).any(dim=-1).sum().item())
        total = torch.tensor(diff, device=device)
        torch.distributed.all_reduce(total)
        chk.report(
            "TABLE",
            int(total.item()) == 0,
            f"{name} tpr={n} rows_differing={int(total.item())}",
        )
    return chk


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", choices=("draft", "tables"), required=True)
    parser.add_argument(
        "--mtpr",
        type=int,
        help="instance capacity; default 16384 (draft: the draft instance's) or 8192 (tables)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--rtol", type=float, default=0.08, help="relL2 gate against the fp32 reference"
    )
    parser.add_argument(
        "--staged-rtol",
        type=float,
        default=0.005,
        help="relL2 gate of the small-input route against the staged route (both BF16 returns); an FP8 "
        "return is about 0.027 away",
    )
    args = parser.parse_args()
    if args.mtpr is None:
        args.mtpr = 16384 if args.check == "draft" else 8192
    if get_gfx() != "gfx950":
        print(f"[SKIP] needs gfx950, got {get_gfx()}")
        return
    rank, world, device = _setup_dist()
    try:
        chk = (_run_draft if args.check == "draft" else _run_tables)(
            args, rank, world, device
        )
        _barrier()
        if chk.failures:
            raise AssertionError("FAILED: " + "; ".join(chk.failures))
        if rank == 0:
            print("[RESULT] ALL PASS", flush=True)
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
