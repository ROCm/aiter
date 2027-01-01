"""Isolated TP4 W13/W2 benchmark. Uses synthetic tensors, never a model or server."""

import argparse, os, statistics, subprocess
from pathlib import Path
import torch
from research.compiler.scan_isa import inspect
from aiter.ops.triton._gluon_kernels.gfx1250.moe.a4w4_prefill import (
    kernels,
    kernels_v2,
    variant_model,
)
from routes import routes, banks_needed


def gate(fn):
    # Check the *actual* binary including any specializations in the installed runtime
    # before it is allowed to run. warmup compiles but never dispatches.
    run, seen = fn.run, set()

    def checked(*args, **kwargs):
        binary = run(*args, **dict(kwargs, warmup=True))
        if binary.hash not in seen:
            p = Path("isa/runtime") / (binary.hash + ".hsaco")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(binary.asm["hsaco"])
            dis = subprocess.check_output(
                ["/opt/rocm/llvm/bin/llvm-objdump", "-d", "--mcpu=gfx1250", p],
                text=True,
            )
            p.with_suffix(".s").write_text(dis)
            notes = subprocess.check_output(
                ["/opt/rocm/llvm/bin/llvm-readelf", "-n", p], text=True
            )
            import re

            data = inspect(dis)
            print("ELF", fn.__name__, binary.hash[:10], data)
            assert data["wmma"] and data["tdm"]
            assert not any(
                data[k] for k in ("scratch", "missing_nop", "unknown", "hazards")
            )
            assert "HW_REG_WAVE_SCHED_MODE" not in dis
            for name in [
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            ]:
                assert int(re.search(r"\." + name + r":\s*(\d+)", notes)[1]) == 0
            seen.add(binary.hash)
        return run(*args, **kwargs)

    fn.run = checked


def random_u8(*dims, scale=False):
    return torch.randint(
        *((118, 123) if scale else (0, 256)), dims, dtype=torch.uint8, device="cuda"
    )


def weights():
    return variant_model.weight_views(
        [
            random_u8(896, 1536, 1792),
            random_u8(896, 3584, 384),
            random_u8(896, 48, 3584, scale=True),
            random_u8(896, 112, 768, scale=True),
        ]
    )


def exact(a, b):
    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise ValueError(
            f"Bit mismatch {a.shape} bytes={(a.view(torch.uint8)!=b.view(torch.uint8)).sum().item()}"
        )


def capture(f):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        outputs = f()
    g.replay()
    return g, outputs


def compare_times(gs, banks, reps):
    for _ in range(3):
        for graph in gs:
            graph.replay()
    ordered = []
    for i in range(2 * reps):
        pair = []
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            a.record()
            gs[j].replay()
            b.record()
            pair.append((j, a, b))
        ordered.append(sorted(pair))
    torch.cuda.synchronize()
    runs = [[a.elapsed_time(b) * 1000 / banks for _, a, b in pair] for pair in ordered]
    return tuple(
        statistics.median(r[j] for r in runs[order::2])
        for order in [0, 1]
        for j in [0, 1]
    )


def test(m, kind, ws, repeats, stress):
    route, active, blocks = routes(m, kind)
    if len(ws) < banks_needed(active):
        raise ValueError(f"cold weight sweep needs {banks_needed(active)} banks")
    inputs = random_u8(m, 1792), random_u8(m, 112, scale=True)
    choices = [(0, ""), (4 if 4 < m <= 16 else 5, ".cs" if m <= 160 else "")]
    if args.iod:
        choices[0] = choices[1]
        if args.small_stage:
            choices[1] = (0, choices[1][1])

    def w13(i, w):
        if i and args.iod:
            w = packed[id(w)]
        tile, cache = choices[i]
        return variant_model.w13(
            inputs,
            w,
            route,
            mode=5,
            tile_mode=tile,
            xcd_swizzle=8,
            w_cache=cache,
            iod=i * args.iod,
            protected_decode=True,
        )

    def w2(i, w, pair):
        if i and args.iod:
            w = packed[id(w)]
        return kernels_v2.launch_w2_v2(
            *pair,
            w["w2"],
            w["w2_scale"],
            route,
            block_n=128,
            block_k=256,
            num_buffers=2,
            n_iters=1,
            x_resident=False,
            num_warps=2,
            xcd_swizzle=8,
            use_decode=True,
            do_reduce=False,
            w_cache=choices[i][1],
            iod=i * args.iod,
        )

    # W2 gets identical input bytes in both timing arms. Retain all graph outputs.
    pair = w13(0, ws[0])
    ref = w2(0, ws[0], pair)
    alt = w13(1, ws[0])
    for a, b in zip(pair, alt):
        exact(a, b)
    exact(ref, w2(1, ws[0], alt))
    assert torch.isfinite(ref).all() and ref.count_nonzero() > 0
    print("BITS", m, kind, "active", active, "blocks", blocks, "roles", choices)
    for name, run, weight in [
        ("w13", lambda i, w: w13(i, w), 1536 * 3584),
        ("w2", lambda i, w: (w2(i, w, pair),), 3584 * 768),
    ]:
        gs, out = zip(*(capture(lambda: [run(i, w) for w in ws]) for i in range(2)))
        for a, b in zip(*out):
            for x, y in zip(a, b):
                exact(x, y)
        times = compare_times(gs, len(ws), repeats)
        # Calculated lower bound from unique packed weights + scales, useful FP4 ops and launch.
        roof = max(2, active * weight * 17 / 32 / 17e6, 2 * m * 16 * weight / 19.7e9)
        print(
            "TIME",
            name,
            m,
            kind,
            "banks",
            len(ws),
            "AB_BA_us",
            *[round(v, 3) for v in times],
            "roof_us",
            round(roof, 3),
            "candidate_pct",
            round(200 * roof / (times[1] + times[3]), 2),
        )
    if stress:
        fail = torch.zeros((), device="cuda", dtype=torch.bool)

        def check():
            a, b = w13(1, ws[0])
            y = w2(1, ws[0], (a, b))
            for v, gold in zip((a, b, y), (*pair, ref)):
                fail.logical_or_((v.view(torch.uint8) != gold.view(torch.uint8)).any())
                # Every byte must be written again on the next graph replay.
                v.view(torch.uint8).copy_(gold.view(torch.uint8).bitwise_not())
            return a, b, y

        check()
        g, held = capture(check)
        for _ in range(stress):
            g.replay()
        torch.cuda.synchronize()
        assert not fail.item()
        print("REPLAYS", m, kind, stress, "exact W13 packed, W13 scales, W2 BF16")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="12,96,192")
    ap.add_argument("--routes", default="skew")
    ap.add_argument("--banks", type=int, default=4)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--stress", type=int, default=0)
    ap.add_argument("--small-stage", action="store_true")
    ap.add_argument(
        "--iod",
        type=int,
        choices=[0, 1, 2, 3, 4],
        default=0,
        help="compare ordinary stages to 1=near or 2=far, 3/4=long runs near/far",
    )
    args = ap.parse_args()
    assert (
        torch.cuda.device_count() == 1
        and os.environ["TRITON_HIP_USE_EXPERT_SCHEDULING"] == "0"
    )
    print(torch.cuda.get_device_properties(0))
    assert 1 <= args.banks <= 32
    torch.manual_seed(4819)
    gate(kernels._moe_gemm_a4w4_decode)
    gate(kernels_v2._moe_gemm_a4w4_decode_v2)
    with torch.cuda.stream(torch.cuda.Stream()):
        ws = [weights() for _ in range(args.banks)]
        if args.iod:
            from place import place

            packed = {
                id(w): dict(
                    w,
                    w13=place(w["w13"], 256 if args.small_stage else 512),
                    w2=place(w["w2"], 256),
                )
                for w in ws
            }
            print("PLACEMENT", args.iod, "bank count", len(packed))
        for m in map(int, args.rows.split(",")):
            for kind in args.routes.split(","):
                test(m, kind, ws, args.reps, args.stress)
