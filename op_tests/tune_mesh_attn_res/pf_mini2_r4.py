"""Prefill mini-e2e, TP8, EAGER or CUDA graph (GRAPH=1; SGLang ROCm can capture prefill piecewise):
GEMM (M x 3584 @ 3584 x 7168) -> all-reduce + AttnRes read -> GEMM (7168 x 2048).
ARM = prod  : aiter HIP QuickReduce INT4 (stand-in for SGLang's QuickAllReduce INT4, same quickreduce source)
              + sglang attn_res_hip(addend = reduced)
      main  : aiter CustomAllreduce (exact; RCCL above its 64 MiB cap) + aiter attn_res_gate
      fused : MeshAttnResEpilogue: AttnRes in the epilogue of the FlyDSL INT4 mesh all-reduce (SILOTIGER-1278)
Error is against an exact (fp32 over ranks, bf16-rounded) sum and an fp64 read. MM from env.
"""

import os
import sys
from multiprocessing import Pool, set_start_method

import torch

TREE = os.environ["TREE"]
sys.path.insert(0, TREE)
sys.path.insert(0, "/home/mvedenev/sglang/python")
sys.path.insert(0, "/home/mvedenev/work_1278/mesh")
# Copy of ~/scratch/ar_sweep/mini_e2e_tp8/pf_mini2.py (SILOTIGER-1278 round 4): the same arms, the helpers still come
# from there, but attnres_mesh is this directory's (it takes epi_kw), and the fused arm reads EPI="k=v,..." (e.g.
# EPI=stash_rows=8) as MeshAttnResEpilogue knobs. EPI unset = the original fused arm.
_D = "/home/mvedenev/scratch/ar_sweep/mini_e2e_tp8"
_S = os.path.dirname(_D)
for _p in (_D, os.path.join(_S, "flydsl_ar"), os.path.join(_S, "flydsl_attnres")):
    sys.path.insert(0, _p)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EPI = {
    k: int(v)
    for k, v in (kv.split("=") for kv in os.environ.get("EPI", "").split(",") if kv)
}
GRID = int(os.environ.get("GRID", "0"))  # fused arm grid_cap pin (0 = facade default)
os.environ["AITER_TREE"] = TREE
WORLD = 8
H = 7168
NVB = int(os.environ.get("NVB", "8"))
NB = 9
SE = 1e-6
OE = 1e-6  # NVB env: bank rows read
KPREV, KNEXT = 3584, 2048
ARM = os.environ["ARM"]
M = int(os.environ["MM"])
WARM, ITERS, REPS = 5, 10, 25
GRAPH = os.environ.get("GRAPH", "0") == "1"
INNER = 5


def _ref(sum_f32, prefix_in, bank, cw, ow):
    prefix = (prefix_in.float() + sum_f32.bfloat16().float()).bfloat16()
    cand = torch.cat([bank[:, :NVB], prefix[:, None]], 1).double()
    score = (cand * cw.double()).sum(-1) / torch.sqrt((cand * cand).sum(-1) / H + SE)
    w = torch.softmax(score, -1)
    mix = (w[..., None] * cand).sum(1)
    return mix / torch.sqrt((mix * mix).sum(-1, keepdim=True) / H + OE) * ow.double()


def _worker(rank):
    import torch.distributed as dist

    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    dist.init_process_group(
        "gloo", init_method=os.environ["INIT_METHOD"], world_size=WORLD, rank=rank
    )
    group = dist.group.WORLD
    gen = torch.Generator(device="cpu").manual_seed(1234 + rank)

    def rnd(*s, sc=1.0):
        return (torch.randn(*s, generator=gen) * sc).to(dev)

    x1 = rnd(M, KPREV, sc=0.03).bfloat16()
    W1 = rnd(KPREV, H, sc=0.03).bfloat16()
    W2 = rnd(H, KNEXT, sc=0.03).bfloat16()
    prefix_in = rnd(M, H, sc=4.0).bfloat16()
    bank = rnd(M, NB, H, sc=4.0).bfloat16()
    bank8 = bank[:, :NVB].contiguous()
    gw = torch.Generator(device="cpu").manual_seed(7)
    cwf = (torch.randn(H, generator=gw) * 0.05).float().to(dev)
    owf = (1.0 + 0.1 * torch.randn(H, generator=gw)).float().to(dev)
    owb = owf.bfloat16()
    inp = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
    out = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
    pout = torch.empty_like(out)
    y = torch.empty(M, KNEXT, dtype=torch.bfloat16, device=dev)

    if ARM == "prod":
        os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = (
            "INT4"  # SGLang: ROCM_QUICK_REDUCE_QUANTIZATION=INT4
        )
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

        from aiter.dist.device_communicators.quick_all_reduce import QuickAllReduce

        qr = QuickAllReduce(group, dev)
        assert qr.should_quick_allreduce(inp), "QuickReduce declines this size"

        def op():
            ar = qr.quick_all_reduce(inp)
            attn_res_hip(
                prefix_in, bank, cwf, owb, out, NVB, SE, OE, addend=ar, prefix_out=pout
            )
            return out

    elif ARM == "exact":
        # EXACT fused AR + AttnRes (no quantization) tuned at TP4 on 2026-11-30 (RESULT_exact_tp4.md), run here at TP8.
        # EXACT="k=v,..." = the champion config; geometry keys nwg/nwaves/wpe/sched/data_mem, the rest are knobs.
        import math

        sys.path.insert(
            0,
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "..", "tune_exact_attn_res"
            ),
        )
        from fused_ar_attnres_flydsl import FusedARAttnRes

        cfg = {
            k: int(v)
            for k, v in (kv.split("=") for kv in os.environ["EXACT"].split(",") if kv)
        }
        geom = ("nwg", "nwaves", "wpe", "sched", "data_mem")
        knobs = {k: v for k, v in cfg.items() if k not in geom and v}
        need = math.ceil(math.ceil(cfg["nwg"] / 256) * cfg["nwaves"] / 4)
        wpe = max(cfg.get("wpe", 0), need)
        wpe = wpe if wpe > 1 else cfg.get("wpe", 0)
        dm = cfg.get("data_mem", 0)
        fx_ = FusedARAttnRes(
            group,
            dev,
            rank,
            M * H,
            world=WORLD,
            **(
                {"data_mem": {1: "uncached", 2: "coarse_in", 3: "coarse"}[dm]}
                if dm
                else {}
            ),
        )
        bankv = bank[:, :NVB]

        def op():
            fx_.fused(
                inp,
                prefix_in,
                bankv,
                cwf,
                owf,
                out,
                pout,
                cfg["nwg"],
                cfg["nwaves"],
                SE,
                OE,
                knobs,
                wpe,
                cfg.get("sched", 0),
                0,
            )
            return out

    elif ARM == "prodca":
        # what production really runs at the after-attention read for prefill M~4000 (profile pfprof_off_1128_1259):
        # aiter CustomAllreduce 2-stage (exact bf16, 57 MB < its 64 MB cap) + sglang attn_res_hip (_agg_kernel)
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        ca = CustomAllreduce(group, dev)
        CAPTURE_CTX = ca.capture
        use_ca = ca.should_custom_ar(
            inp
        )  # production falls back to RCCL above the 64 MB cap
        nccl = None if use_ca else dist.new_group(backend="nccl")

        def op():
            if use_ca:
                ar = ca.custom_all_reduce(inp)
            else:
                ar = inp.clone()
                dist.all_reduce(ar, group=nccl)
            attn_res_hip(
                prefix_in, bank, cwf, owb, out, NVB, SE, OE, addend=ar, prefix_out=pout
            )
            return out

    elif ARM == "main":
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
        from aiter.ops.triton.fusions.attn_res import attn_res_gate

        ca = CustomAllreduce(group, dev)
        CAPTURE_CTX = ca.capture
        nccl = dist.new_group(backend="nccl")
        use_ca = ca.should_custom_ar(inp)

        def op():
            if use_ca:
                ar = ca.custom_all_reduce(inp)
            else:
                ar = inp.clone()
                dist.all_reduce(ar, group=nccl)
            return attn_res_gate(
                prefix_in,
                bank8,
                cwf,
                SE,
                add_hidden=ar,
                output_rms_weight=owf,
                output_rms_eps=OE,
            )[0]

    elif ARM in ("champ_tp8", "fused2s", "flysep"):
        import flydsl.compiler as flyc

        from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg

        _cf = {}

        def run(key, factory, args):
            """compile once (flyc.compile launches it), then call the compiled function"""
            full = (*args, current_stream_arg(dev))
            if key not in _cf:
                _cf[key] = flyc.compile(factory(), *full)
            else:
                _cf[key](*full)

        if ARM == "champ_tp8":
            from ar_2stage_flydsl import FlyAR2Stage
            from champ_tp8 import attnres_fuse_tp8_launcher
            from sync_flydsl import build_sync

            fa = FlyAR2Stage(group, dev, rank, M * H)
            out2 = torch.empty(2, M, H, dtype=torch.bfloat16, device=dev)
            jf, cargs = attnres_fuse_tp8_launcher(
                fa.in_tab, prefix_in, bank, cwf, owf, NVB, out2, M
            )

            def op():
                fa.inbuf[: M * H].copy_(inp.view(-1))
                run("s0", lambda: build_sync(rank, 1000), (fa.flag_tab,))
                run("k", lambda: jf, cargs)
                run("s1", lambda: build_sync(rank, 1001), (fa.flag_tab,))
                return out2[0]

        elif ARM == "fused2s":
            from fused_ar_attnres_flydsl import FusedARAttnRes

            fz = FusedARAttnRes(group, dev, rank, M * H)
            NWG_F, NW_F = (
                (256, 2) if M <= 1024 else (128, 4)
            )  # best cells of the sparse sweep

            def op():
                fz.fused(
                    inp, prefix_in, bank8, cwf, owf, out, pout, NWG_F, NW_F, SE, OE
                )
                return out

        else:
            from ar_2stage_flydsl import FlyAR2Stage
            from attn_res_flydsl import build as ar_build

            fa = FlyAR2Stage(group, dev, rank, M * H)
            arout = torch.empty_like(inp)
            NP = 512 if M <= 1024 else M

            def op():
                fa.all_reduce(inp, arout, 80, 8)
                run(
                    "a",
                    lambda: ar_build(H, NVB, M, NP, 4, SE, OE),
                    (
                        prefix_in,
                        arout,
                        bank8,
                        cwf,
                        owf,
                        out,
                        pout,
                        bank8.stride(0),
                        bank8.stride(1),
                    ),
                )
                return out

    else:
        from attnres_mesh import FlyQuickAllReduceAttnRes

        fm = FlyQuickAllReduceAttnRes(
            group=group,
            device=dev,
            rank=rank,
            world_size=WORLD,
            algorithm="mesh",
            nvb=NVB,
            super_tile=1,
            reread=True,
            write_bank=False,
            out_norm=True,
            hiddens=(H,),
            min_bytes=0,
            **({"epi_kw": EPI} if EPI else {}),
            **({"grid_cap": GRID} if GRID else {}),
        )

        def op():
            fm.allreduce_attn_res(
                inp, prefix_in, bank, cwf, owb, OE, SE, out=out, prefix_out=pout
            )
            return out

    import contextlib

    ctx = locals().get("CAPTURE_CTX", contextlib.nullcontext)

    def fn():
        torch.matmul(x1, W1, out=inp)
        o = op()
        torch.matmul(o, W2, out=y)
        return o

    # accuracy vs the exact sum
    o = fn()
    torch.cuda.synchronize()
    s = inp.float().cpu()
    dist.all_reduce(s, op=dist.ReduceOp.SUM, group=group)
    err = (o.double() - _ref(s.to(dev), prefix_in, bank, cwf, owf)).abs().max().item()
    note = "" if ARM != "main" else (" [custom AR]" if use_ca else " [RCCL]")
    for _ in range(WARM):
        fn()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    if GRAPH:
        g = torch.cuda.CUDAGraph()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with ctx(), torch.cuda.graph(g, stream=st):
            for _ in range(INNER):
                fn()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        dist.barrier(group=group)
    S = []
    for _ in range(REPS):
        dist.barrier(group=group)
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        if GRAPH:
            g.replay()
        else:
            for _ in range(ITERS):
                fn()
        b.record()
        torch.cuda.synchronize()
        S.append(a.elapsed_time(b) / (INNER if GRAPH else ITERS) * 1000)
    S.sort()
    n = len(S)
    dist.barrier(group=group)
    return (
        (S[n // 2], (S[int(0.84 * n)] - S[int(0.16 * n)]) / 2, err, note)
        if rank == 0
        else None
    )


if __name__ == "__main__":
    set_start_method("spawn", force=True)
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    os.environ["INIT_METHOD"] = get_distributed_init_method(get_ip(), get_open_port())
    pool = Pool(processes=WORLD)
    res = [
        r.get() for r in [pool.apply_async(_worker, args=(i,)) for i in range(WORLD)]
    ]
    pool.close()
    pool.join()
    m, ci, err, note = next(r for r in res if r is not None)
    print(
        f"PF {'graph' if GRAPH else 'eager'} ARM={ARM} EPI={os.environ.get('EPI', '')} GRID={GRID or 'def'} M={M} {m:.1f}us +/-{ci:.1f} err={err:.4f}{note}",
        flush=True,
    )
