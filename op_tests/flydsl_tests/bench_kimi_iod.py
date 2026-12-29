# SPDX-License-Identifier: MIT
"""MI355X Kimi K3.1 A8W4: stage bandwidth and paired HIP graphs.

python op_tests/flydsl_tests/bench_kimi_iod.py
python op_tests/flydsl_tests/bench_kimi_iod.py --bw --inter 3072 --tokens 128
python op_tests/flydsl_tests/bench_kimi_iod.py --fused --inter 3072 --tokens 32 64 128
torchrun --standalone --nproc-per-node=8 op_tests/flydsl_tests/bench_kimi_iod.py --fused --inter 384 --tokens 64 128 1024

No arguments: --bw, one TP8 shard (384, no padding), 128 tokens, hot.
Requires rocprofv3 and counter access. Reports median TCC-to-DRAM request
TB/s for each isolated GEMM, not effective throughput of a full MoE layer.
Use --min-tbps 7 with --bw to require BOTH IOD medians to meet a threshold.
Native --fused defaults to runtime XCC, K4_N2 W13 with placed scale,
and placed W2 (K4_N2 on EP8, native V2 on TP8). Use --w1-only for the
old W1-only control. Explicit layout experiments retain their own flags.

--fused includes local sort, quantization, both projections and route weighting.
Eight ranks use the same top-k and activations, unique weights and disjoint
expert masks (EP) or intermediate shards (TP), followed by a sum all-reduce.
The timing excludes preparation, top-k selection and the rest of the model.

For native W13, use --fused --shared-storage --hot-cold --place-scale
with --inter 3072 or --inter 384 --dual. Add --vs-native to measure the
increment over the previous IOD layout (same W2), or --aa to compare
plain vs plain. Use --k8 --vs-native --reference-panel 4 for K8 vs K4;
add --place-scale --reference-scale to keep scale placement on for both.
Use --k4-n2 for wave-local W13; add --down-k4-n2 only for EP8 --dual.
--dual --g2-ref plain holds W13 fixed and measures the incremental W2
effect. --g2-ref iod compares to basic V2 placement at the same W2 address.
"""

import argparse
import json
from dataclasses import replace
import os
from pathlib import Path
from statistics import median
import sys
import time

if __name__ == "__main__" and int(os.getenv("WORLD_SIZE", "1")) == 1:
    if len(sys.argv) == 1 or "--bw" in sys.argv:
        from bench_kimi_iod_bw import profile

        profile()
        sys.exit(0)

os.environ.setdefault("AITER_FLYDSL_IOD_PLACE", "1")
os.environ.setdefault("AITER_FLYDSL_AOT_CACHE", "0")
os.environ.setdefault("AITER_FLYDSL_AOT_WARM_UP_SHAPES", "0")
os.environ.setdefault(
    "AITER_CONFIG_FMOE",
    str(
        Path(__file__).resolve().parents[2]
        / "aiter/configs/model_configs/kimik3_a8w4_tuned_fmoe.csv"
    ),
)

import torch
import torch.distributed as dist
from aiter import dtypes
from aiter.fused_moe import moe_sorting
from aiter.moev2.segments.mxmoe import _mxfp4_a4w4_stage1_fw
from aiter.ops.flydsl import moe_iod
from aiter.ops.flydsl.kernels.mxmoe_dispatcher import mxfp4_moe_gemm2
from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1, flydsl_moe_stage2
from aiter.ops.quant import mxfp4_moe_sort_fwd, per_1x32_f8_scale_f8_quant


def compare(functions, iters, rounds, reference=None, *, cache=None, prepare=None):
    graphs = []
    outputs = []
    copies = 1 if cache else 4
    eviction = (
        torch.zeros(512 << 20, dtype=torch.uint8, device="cuda")
        if cache == "cold"
        else None
    )
    for index, fn in enumerate(functions):
        if prepare is not None:
            prepare(index)
        for _ in range(4):
            fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(copies):
                output = fn()
        outputs.append(output)
        graphs.append(g)
    samples = [[] for _ in graphs]
    fence = torch.zeros(1, device="cuda") if dist.is_initialized() else None
    if dist.is_initialized():
        dist.barrier()
    events = []
    for r in range(rounds + 2):
        order = list(range(len(graphs)))
        if r % 2:
            order.reverse()
        for i in order:
            g = graphs[i]
            if prepare is not None:
                prepare(i)
            if eviction is not None:
                eviction.sum(dtype=torch.int32)
                # Don't charge the slowest rank's cache flush to its peers'
                # timed MoE all-reduce. Only the fence scalar becomes hot.
                if fence is not None:
                    dist.all_reduce(fence)
            else:
                g.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(1 if cache else iters):
                g.replay()
            end.record()
            if r >= 2:
                events.append((i, start, end))
    if prepare is not None:
        prepare(1)
    torch.cuda.synchronize()
    for i, start, end in events:
        samples[i].append(start.elapsed_time(end) * 1000 / (1 if cache else 4 * iters))
    replay_error = 0.0
    if reference is not None:
        for output in outputs:
            err = (output.float() - reference).norm() / reference.norm()
            assert err < 0.02, err
            replay_error = max(replay_error, err.item())
    if dist.is_initialized():
        times = torch.tensor(samples, device="cuda")
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        samples = times.tolist()
    ref = samples[0]
    if cache:
        return dict(cache=cache, us=samples, replay_error=replay_error)
    return [
        (
            round(median(s), 2),
            round(100 * median(1 - b / a for a, b in zip(ref, s)), 2),
            sum(b < a for a, b in zip(ref, s)),
        )
        for s in samples
    ]


def main(args):
    rank = dist.get_rank() if dist.is_initialized() else 0
    torch.manual_seed(args.seed + rank)
    h, top = 3584, 16
    k = args.inter
    ep = k == 3072
    e = 112 if ep else 896
    bm, bn = args.bm, args.bn
    pad = 128 if k == 512 else 0
    dev = "cuda"

    def weights(rows, cols):
        # Every nibble is a valid E2M1 number. Sample directly in shuffled
        # order so no temporary full-size dequantized weight is needed.
        w = torch.randint(256, (e, rows, cols // 2), dtype=torch.uint8, device=dev)
        scale = torch.randint(
            120, 123, (e * rows, (cols + 255) // 256 * 8), dtype=torch.uint8, device=dev
        )
        return w.view(dtypes.fp4x2), scale

    w1, s1 = weights(2 * k, h)
    w2, s2 = weights(h, k)
    w1.is_shuffled = w2.is_shuffled = True
    w1.gate_up_interleave = True
    if pad:
        w1.view(torch.uint8)[:, 2 * (k - pad) :].zero_()
        w2.view(torch.uint8).view(e, h // 16, k // 128, 1024)[:, :, -1].zero_()

    candidate_s1 = s1.clone() if args.place_scale else s1
    candidate_s2 = s2.clone() if args.down_scale else s2

    def place(w, stage, *, native=False, dst=None):
        t = time.time()
        raw = w.clone() if dst is None else dst
        panel = stage == 1 and not native
        for attempt in range(3):
            p = moe_iod.pack_moe_weight_(
                raw,
                stage=stage,
                tile_n=256 if args.dual and stage == 2 else bn,
                panel_k=(
                    None
                    if args.auto_layout
                    else (
                        (args.reference_panel if native else args.panel_k)
                        if stage == 1
                        else (0 if native else args.down_panel)
                    )
                ),
                scale=(
                    (
                        candidate_s1
                        if (args.reference_scale if native else args.place_scale)
                        else None
                    )
                    if stage == 1
                    else (candidate_s2 if args.down_scale and not native else None)
                ),
                m_strip=args.m_strip if panel else 0,
            )
            if isinstance(p, moe_iod.PlacedMoEWeight):
                break
            print(
                "inconclusive probe",
                rank,
                stage,
                attempt,
                raw.data_ptr() % 16384,
                flush=True,
            )
        if not isinstance(p, moe_iod.PlacedMoEWeight):
            raise RuntimeError(f"stage {stage} placement declined")
        if args.profile_stages and p.rotation != moe_iod.RUNTIME_XCC:
            raise RuntimeError("bandwidth preset requires runtime XCC")
        print(
            "placed",
            stage,
            "panel",
            p.panel_k,
            "rotation",
            p.rotation,
            "seconds",
            round(time.time() - t, 3),
            flush=True,
        )
        return p

    if args.vs_native:
        native1 = place(w1, 1, native=True)
        saved = native1.weight.view(torch.uint8).clone()
        native1.weight.view(torch.uint8).copy_(w1.view(torch.uint8))
        if args.reference_scale:
            saved_s1 = candidate_s1.clone()
            candidate_s1.copy_(s1)
        p1 = place(w1, 1, dst=native1.weight)
        if args.reference_scale and not torch.equal(saved_s1, candidate_s1):
            raise RuntimeError("scale placement changed between paired layouts")
        if p1.rotation != native1.rotation:
            raise RuntimeError("queue rotation changed between paired layouts")
    else:
        p1 = place(w1, 1)
    if args.g2_ref == "iod":
        native2 = place(w2, 2, native=True)
        saved2 = native2.weight.view(torch.uint8).clone()
        native2.weight.view(torch.uint8).copy_(w2.view(torch.uint8))
        p2 = place(w2, 2, dst=native2.weight)
        if native2.rotation != p2.rotation:
            raise RuntimeError("W2 queue rotation changed between paired layouts")
    else:
        p2 = place(w2, 2) if args.legacy or args.dual else w2
    if args.aa:
        # Retain the exact allocation sequence (including probe scratch).
        # Restore plain weights outside capture, then dispatch stock twice.
        p1.weight.view(torch.uint8).copy_(w1.view(torch.uint8))
        if args.place_scale:
            candidate_s1.copy_(s1)
        p1 = p1.weight
        p1.is_shuffled = p1.gate_up_interleave = True
        if args.dual:
            p2.weight.view(torch.uint8).copy_(w2.view(torch.uint8))
            p2 = p2.weight
            p2.is_shuffled = True
    for m in args.tokens:
        torch.manual_seed(args.seed + m)
        x = torch.randn((m, h), dtype=torch.bfloat16, device=dev) / 4
        probs, ids = torch.randn((m, 896), device=dev).topk(top)
        mask = (torch.arange(896, device=dev) // e == rank).int() if ep else None
        ids, probs = ids.int(), probs.softmax(-1)
        if args.fused:

            def fused(weight, down, scale=s1, down_scale=s2, *, reduction=False):
                out = moe_iod.fused_moe_iod(
                    x,
                    weight,
                    down,
                    probs,
                    ids,
                    w1_scale=scale,
                    w2_scale=down_scale,
                    expert_mask=mask,
                    intermediate_pad=pad,
                    reduction=reduction,
                )
                if dist.is_initialized():
                    dist.all_reduce(out)
                return out

            ref, got = (
                fused(w1, w2).float(),
                fused(p1, p2, candidate_s1, candidate_s2).float(),
            )
            rel = (got - ref).norm() / ref.norm()
            if not rank:
                print("fused check", k, m, rel.item(), flush=True)
            assert ref.isfinite().all() and ref.norm() > 0 and rel < 0.02, rel
            functions = [
                lambda: fused(w1, w2),
                lambda: fused(p1, p2, candidate_s1, candidate_s2),
            ]
            if args.profile_stages:
                from bench_kimi_iod_bw import measure

                plain = fused(w1, w2, reduction=True)
                placed = fused(p1, p2, candidate_s1, candidate_s2, reduction=True)
                if not torch.equal(plain.view(torch.int16), placed.view(torch.int16)):
                    raise RuntimeError("ordered reduction differs from baseline")
                for layout, fn in zip(("stock", "iod"), functions):
                    measure(fn, layout, m, args.rounds)
                continue
            prepare = None
            if args.shared_storage:
                # Alternate two layouts on the SAME device pointer. Backups
                # are benchmark-only. Both copies happen before warmup/flush.
                moves = []

                def share(plain, candidate):
                    buf = getattr(candidate, "weight", candidate)
                    moves.append(
                        (
                            buf.view(torch.uint8),
                            (plain.view(torch.uint8), buf.view(torch.uint8).clone()),
                        )
                    )
                    view = buf.view_as(plain)
                    view.is_shuffled = True
                    return view

                if args.g2_ref:
                    plain1 = p1
                    if args.g2_ref == "iod":
                        share(saved2, p2)
                        plain2 = native2
                    else:
                        plain2 = share(w2, p2)
                elif args.vs_native:
                    share(saved, p1)
                    plain1, plain2 = native1, p2
                else:
                    plain1 = share(w1, p1)
                    plain1.gate_up_interleave = True
                    plain2 = share(w2, p2) if args.dual else w2
                if args.place_scale and not args.reference_scale and not args.g2_ref:
                    share(s1, candidate_s1)
                if args.down_scale:
                    share(s2, candidate_s2)
                functions[0] = lambda: fused(plain1, plain2, candidate_s1, candidate_s2)

                def prepare(index):
                    for buf, layouts in moves:
                        buf.copy_(layouts[index])

            if args.hot_cold:
                for cache in ("hot", "cold"):
                    result = compare(
                        functions,
                        args.iters,
                        args.rounds,
                        ref,
                        cache=cache,
                        prepare=prepare,
                    )
                    if not rank:
                        result.update(
                            seed=args.seed,
                            inter=k,
                            tokens=m,
                            eager_error=rel.item(),
                            panel_k=args.panel_k,
                            reference_panel=args.reference_panel,
                            reference_scale=args.reference_scale,
                            scale=args.place_scale,
                            strip=args.m_strip,
                            vs_native=args.vs_native,
                            g2_ref=args.g2_ref,
                            down_panel=args.down_panel,
                            down_scale=args.down_scale,
                            aa=args.aa,
                        )
                        print(
                            "IOD_RESULT " + json.dumps(result, separators=(",", ":")),
                            flush=True,
                        )
                continue
            result = compare(functions, args.iters, args.rounds, ref)
            if not rank:
                print("us,saved%,wins", k, m, "fused", result, flush=True)
            continue
        tids, sw, ex, valid, _ = moe_sorting(
            ids, probs, 896, h, torch.bfloat16, bm, expert_mask=mask
        )
        a, sx = per_1x32_f8_scale_f8_quant(
            x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
        sa = mxfp4_moe_sort_fwd(
            sx, sorted_ids=tids, num_valid_ids=valid, token_num=m, cols=h
        )
        mind = tids & 0xFFFFFF
        common = dict(
            sorted_token_ids=tids,
            sorted_expert_ids=ex,
            num_valid_ids=valid,
            topk=top,
            tile_m=bm,
            tile_n=bn,
            a_dtype="fp8",
            b_dtype="fp4",
        )

        def first(weight):
            if args.mx:
                return _mxfp4_a4w4_stage1_fw(
                    x if bm == 16 else a,
                    weight,
                    w2,
                    tids,
                    ex,
                    valid,
                    None,
                    top,
                    a1_scale=sa,
                    w1_scale=s1,
                    interleave=True,
                    m_indices=mind,
                    situ_beta=4.0,
                    situ_linear_beta=25.0,
                    kernelName1=args.mx,
                )
            return flydsl_moe_stage1(
                a,
                weight,
                **common,
                tile_k=256,
                act="situv2",
                situ_beta=4.0,
                situ_linear_beta=25.0,
                w1_scale=s1,
                a1_scale=sa,
                gate_mode="interleave",
                use_async_copy=True,
                b_nt=args.nt,
                waves_per_eu=args.waves,
                out_dtype="fp8",
                v2_output_layout=not args.legacy,
                inter_dim_pad=pad if args.legacy else 0,
            )

        def second(pair, weight):
            y, sy = pair
            if args.legacy:
                return flydsl_moe_stage2(
                    y,
                    weight,
                    **common,
                    tile_k=args.bk,
                    w2_scale=s2,
                    a2_scale=sy,
                    sorted_weights=sw,
                    inter_dim_pad=pad,
                )
            out = torch.zeros((m, h), dtype=torch.bfloat16, device=dev)
            mxfp4_moe_gemm2(
                inter_sorted_quant=y.view(torch.uint8),
                inter_sorted_shuffled_scale=sy.view(torch.uint8),
                w2_u8=weight.view(torch.uint8),
                w2_scale_u8=s2,
                sorted_expert_ids=ex,
                cumsum_tensor=valid,
                sorted_token_ids=tids,
                sorted_weights=sw,
                out=out,
                M_logical=m,
                max_sorted=y.shape[0],
                NE=e,
                D_HIDDEN=h,
                D_INTER=k,
                topk=top,
                BM=bm,
                BN=args.bn2,
                BK=args.bk,
                use_nt=True,
                a_dtype="fp8",
                SBM=bm,
                is_ep=ep,
            )
            return out

        y0, y1 = first(w1), first(p1)
        rows = int(valid[0])
        slots = tids[:rows]
        idx = ((slots & 0xFFFFFF) < m).nonzero().flatten()
        if args.legacy:
            idx = (slots[idx] & 0xFFFFFF) * top + (slots[idx] >> 24)
        z0, z1 = [y[0].view(torch.uint8).view(-1, k)[idx, : k - pad] for y in (y0, y1)]
        assert torch.equal(z0, z1), (z0 != z1).float().mean()
        ref, got = second(y0, w2).float(), second(y1, p2).float()
        rel = (got - ref).norm() / ref.norm()
        assert ref.isfinite().all() and ref.norm() > 0 and rel < 0.02, rel
        print("check", k, m, "routes", len(idx), "rel", rel.item(), flush=True)
        if args.sweep:
            for r in range(8):
                rotated = replace(p1, rotation=r)
                print(
                    "sweep",
                    k,
                    m,
                    r,
                    compare(
                        [lambda: first(w1), lambda: first(rotated)],
                        args.iters,
                        args.rounds,
                    ),
                    flush=True,
                )
            continue
        for op, fns in [
            ("w1", [lambda: first(w1), lambda: first(p1)]),
            (
                "w2",
                [lambda: second(y0, w2), lambda: second(y0, p2)] if args.legacy else [],
            ),
            ("both", [lambda: second(first(w1), w2), lambda: second(first(p1), p2)]),
        ]:
            if fns:
                print(
                    "us,saved%,wins",
                    k,
                    m,
                    op,
                    compare(fns, args.iters, args.rounds),
                    flush=True,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inter", type=int, choices=(3072, 384, 512), default=384)
    ap.add_argument("--profile-stages", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--w1-only", action="store_true")
    ap.add_argument("--tokens", nargs="+", type=int, default=[32, 64, 128])
    ap.add_argument("--bm", type=int, default=32)
    ap.add_argument("--bn", type=int, default=128)
    ap.add_argument("--bn2", type=int, default=128)
    ap.add_argument("--bk", type=int, default=128)
    ap.add_argument("--waves", type=int, default=3)
    ap.add_argument("--nt", type=int, default=2)
    ap.add_argument("--seed", type=int, default=73)
    ap.add_argument("--rounds", type=int, default=11)
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--mx")
    ap.add_argument("--fused", action="store_true")
    panels = ap.add_mutually_exclusive_group()
    panels.add_argument(
        "--k4", dest="panel_k", action="store_const", const=4, default=0
    )
    panels.add_argument("--k8", dest="panel_k", action="store_const", const=8)
    panels.add_argument(
        "--k4-n2", dest="panel_k", action="store_const", const=moe_iod.K4_N2
    )
    ap.add_argument("--reference-panel", type=int, choices=(0, 4, 8), default=0)
    ap.add_argument("--reference-scale", action="store_true")
    ap.add_argument("--place-scale", action="store_true")
    ap.add_argument("--m-strip", type=int, default=0, choices=(0, 1, 2, 4, 8))
    ap.add_argument(
        "--vs-native",
        action="store_true",
        help="compare directly to the original IOD layout",
    )
    ap.add_argument(
        "--shared-storage",
        action="store_true",
        help="replay plain and IOD on the same weight pointers",
    )
    ap.add_argument(
        "--aa",
        action="store_true",
        help="plain vs plain with identical allocation order",
    )
    ap.add_argument(
        "--hot-cold",
        action="store_true",
        help="one replay per sample; flush 512 MiB before cold samples",
    )
    ap.add_argument(
        "--dual", action="store_true", help="place native EP8/TP8 V2 W2 as well as W1"
    )
    ap.add_argument("--g2-ref", choices=("plain", "iod"))
    down_panels = ap.add_mutually_exclusive_group()
    down_panels.add_argument("--down-panel", type=int, choices=(0, 4, 8), default=0)
    down_panels.add_argument(
        "--down-k4-n2", dest="down_panel", action="store_const", const=moe_iod.K4_N2
    )
    ap.add_argument("--down-scale", action="store_true")
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="repeat with new weights and routing per seed",
    )
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    if len(sys.argv) == 1:
        # torchrun: the single-device profiler is not a distributed benchmark.
        args.fused, args.tokens = True, [128]
    if args.w1_only and (args.dual or not args.fused):
        ap.error("--w1-only requires --fused without --dual")
    args.auto_layout = (
        args.fused
        and args.inter in (3072, 384)
        and args.bn == 128
        and not any(
            (
                args.legacy,
                args.w1_only,
                args.panel_k,
                args.place_scale,
                args.down_panel,
                args.down_scale,
                args.vs_native,
                args.aa,
                args.g2_ref,
                args.m_strip,
            )
        )
    )
    if args.auto_layout:
        args.dual = args.place_scale = True
        args.panel_k = moe_iod.K4_N2
        args.down_panel = moe_iod.K4_N2 if args.inter == 3072 else 0
    if args.profile_stages and (
        not args.auto_layout or int(os.getenv("WORLD_SIZE", "1")) != 1
    ):
        ap.error("stage profiling requires the single-device native preset")
    if (args.reference_panel or args.reference_scale) and not args.vs_native:
        ap.error("reference options require --vs-native")
    if args.reference_scale and not args.place_scale:
        ap.error("--reference-scale requires --place-scale")
    if (args.panel_k or args.place_scale or args.m_strip or args.vs_native) and (
        (not args.shared_storage and not args.auto_layout)
        or (args.aa and args.vs_native)
        or args.inter == 512
        or args.bn != 128
        or args.legacy
    ):
        ap.error(
            "use native BN128 --shared-storage without --legacy; --aa and --vs-native are exclusive"
        )
    if args.shared_storage and not (args.hot_cold and args.fused):
        ap.error("--shared-storage requires --hot-cold and --fused")
    if args.dual and (not args.fused or args.inter == 512 or args.legacy):
        ap.error("--dual requires native --fused without --legacy")
    if (
        not args.auto_layout
        and (args.g2_ref or args.down_panel or args.down_scale)
        and (not args.dual or not args.shared_storage or args.aa or args.vs_native)
    ):
        ap.error(
            "GEMM2 experiments require --dual --shared-storage without --aa/--vs-native"
        )
    if args.down_panel and args.inter != 3072:
        ap.error("W2 K4/K8 panels require EP8")
    if args.hot_cold and not args.fused:
        ap.error("--hot-cold requires --fused")
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        if not args.fused or args.legacy or int(os.environ["WORLD_SIZE"]) != 8:
            ap.error("distributed benchmark requires --fused and 8 local ranks")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(
            "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
        )
        dist.barrier()
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            for seed in args.seeds or [args.seed]:
                args.seed = seed
                main(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
