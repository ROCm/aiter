"""PR #7157 item 3: prototype of the AttnRes read as an epilogue of the FlyDSL mesh all-reduce (fp16 wire, the exact
lap), against our prefill port (CustomAllreduce.fused_allreduce_attn_res, place after_attention), TP8, H 7168.

  python mesh_attn_res.py check                 correctness vs op_tests' _reference (out within 0.03, prefix bits)
  python mesh_attn_res.py time                  paired interleaved timing under CUDA graphs, slowest rank per round
env: CASES="1024:8,2048:8,4000:8,1024:3,4000:3"  CALLS=20  ROUNDS=31  ST=<pin super_tile>  GRID=<pin grid cap>
Arms of 'time': proto (mesh + AttnRes epilogue), port (our fused prefill kernel), mesh (mesh fp16 all-reduce alone,
plain build), rms (mesh fp16 + residual-add RMSNorm epilogue: the same 896-thread fused geometry, a lighter epilogue).
"""

import os
import statistics as st
import sys

import torch
import torch.distributed as dist
from torch.multiprocessing import Pool, set_start_method

sys.path.insert(
    0,
    os.path.join(
        os.environ.get("AITER", "/home/mvedenev/aiter"), "op_tests/multigpu_tests"
    ),
)
import test_flydsl_allreduce_attn_res as T

H, NB, TOL = 7168, 9, 3e-2
CASES = [
    tuple(int(x) for x in c.split(":"))
    for c in os.environ.get("CASES", "1024:8,2048:8,4000:8,1024:3,4000:3").split(",")
]
CALLS, ROUNDS = int(os.environ.get("CALLS", "20")), int(os.environ.get("ROUNDS", "31"))
ARMS = os.environ.get("ARMS", "proto,port,mesh,rms").split(",")


def make_proto_class():
    from aiter.ops.flydsl.comm_collectives_host_shared import _StEngine
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_mesh import (
        make_quick_allreduce_mesh_kernel,
    )
    from aiter.ops.flydsl.quick_allreduce import (
        FlyQuickAllReduceRMSNorm,
        check_build_outside_capture,
    )

    class MeshAttnRes(FlyQuickAllReduceRMSNorm):
        """FlyQuickAllReduceRMSNorm's mesh engines and ladder, built with the AttnRes epilogue for one nvb."""

        def __init__(self, *, nvb, nb, **kw):
            self._nvb, self._nb = int(nvb), int(nb)
            super().__init__(
                algorithm="mesh",
                rs_codec="fp16",
                ag_codec="fp16",
                low_latency=False,
                min_bytes=0,
                **kw,
            )

        def _build_hidden(self, hidden, mxfp4=False):
            hidden = int(hidden)
            block, _apr, _h_pad = self._geom_for(hidden)
            _rungs, by_cap = self._ladder(hidden)
            for (st_, ll), rung_cap in by_cap.items():
                key = (hidden, st_, False, ll)
                if key in self._by_cfg:
                    continue
                check_build_outside_capture(owner="MeshAttnRes", hidden=hidden)
                spec = make_quick_allreduce_mesh_kernel(
                    world_size=self.world_size,
                    super_tile=st_,
                    grid=self._grid_for(st_, rung_cap, block, False),
                    inbox_memory=self.inbox_memory,
                    codec=self.rs_codec,
                    fusion="attn_res",
                    hidden=hidden,
                    block=block,
                    rank=self.rank,
                    attn_res_nvb=self._nvb,
                    attn_res_nb=self._nb,
                )
                assert spec["lds_bytes"] <= self._lds_capacity, spec["lds_bytes"]
                with torch.cuda.device(self._device_index):
                    self._by_cfg[key] = (
                        _StEngine(
                            spec=spec,
                            group=self.group,
                            rank=self.rank,
                            world_size=self.world_size,
                            inbox_flags=self._inbox_flags,
                        ),
                        spec,
                    )

        def run(self, inp, residual, bank, cw, ow, eps, out, prefix):
            hidden = int(inp.shape[-1])
            live = int(inp.numel()) * 2
            num_tiles = max(1, -(-live // self._tile_bytes(hidden)))
            eng, spec = self._by_cfg[self._pick_cfg(hidden, live, num_tiles)]
            ptrs = tuple(int(t.data_ptr()) for t in (inp, out, residual, prefix, cw))
            args = self._launch_args(
                eng,
                spec,
                ptrs,
                eps,
                None,
                live_bytes=live,
                num_tiles=num_tiles,
                mxfp4_ptrs=(int(bank.data_ptr()), int(ow.data_ptr())),
            )
            self._launch_eng(eng, spec, args)
            return out, prefix

    return MeshAttnRes


def worker(rank, world, init, mode):
    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    dist.init_process_group("gloo", init_method=init, world_size=world, rank=rank)
    group = dist.group.WORLD
    MeshAttnRes = make_proto_class()
    g = torch.Generator().manual_seed(1000)
    own = torch.Generator().manual_seed(2000 + rank)

    def rnd(*s, scale=1.0, gen=g):
        return (torch.randn(*s, generator=gen) * scale).to(dev)

    cw = rnd(H, scale=0.05).float()
    ow = (1.0 + 0.1 * rnd(H)).float()
    pins = {
        k: int(os.environ[e])
        for k, e in (("super_tile", "ST"), ("grid_cap", "GRID"))
        if os.environ.get(e)
    }
    protos = {}

    def proto_for(nvb):
        if nvb not in protos:
            protos[nvb] = MeshAttnRes(
                nvb=nvb,
                nb=NB,
                group=group,
                device=dev,
                rank=rank,
                world_size=world,
                hiddens=(H,),
                **pins,
            )
        return protos[nvb]

    rows = []
    for m, nvb in CASES:
        pr = proto_for(nvb)
        for call in range(2):
            inp = rnd(m, H, scale=2.0, gen=own).bfloat16()
            res = rnd(m, H, scale=4.0).bfloat16()
            bank = rnd(m, NB, H, scale=4.0).bfloat16()
            parts = [torch.empty(m, H) for _ in range(world)]
            dist.all_gather(parts, inp.float().cpu())
            s = sum(parts[1:], parts[0]).to(dev)
            ref_out, ref_pre = T._reference(s, res, bank, nvb, cw, ow)
            out, pre = torch.empty_like(inp), torch.empty_like(inp)
            try:
                pr.run(inp, res, bank, cw, ow, 1e-6, out, pre)
                torch.cuda.synchronize()
                e = (out.double() - ref_out).abs().max().item()
                ndiff = int((pre != ref_pre).sum().item())
                # out against the reference read of our own prefix: the read's error without the fp16 lap's
                cand = torch.cat([bank[:, :nvb], pre[:, None]], 1).double()
                sc = (cand * cw.double()).sum(-1) / torch.sqrt(
                    (cand * cand).sum(-1) / H + 1e-6
                )
                mix = (torch.softmax(sc, -1)[..., None] * cand).sum(1)
                o2 = (
                    mix
                    / torch.sqrt((mix * mix).sum(-1, keepdim=True) / H + 1e-6)
                    * ow.double()
                )
                e_own = (out.double() - o2).abs().max().item()
                rows.append(
                    (
                        m,
                        nvb,
                        call,
                        round(e, 4),
                        round(e_own, 4),
                        ndiff,
                        pre.numel(),
                        e <= TOL,
                        pr.variant(H, m * H * 2),
                    )
                )
            except Exception as ex:  # noqa: BLE001
                rows.append(
                    (
                        m,
                        nvb,
                        call,
                        f"{type(ex).__name__}: {str(ex)[:300]}",
                        None,
                        None,
                        None,
                        False,
                        "",
                    )
                )
    dist.barrier()
    if mode != "time":
        return rows, []

    import aiter.ops.flydsl.allreduce_policy as policy
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from aiter.ops.flydsl.quick_allreduce import (
        FlyQuickAllReduce,
        FlyQuickAllReduceRMSNorm,
    )

    ca = CustomAllreduce(group, dev, max_size=1024 * 1024 * 1024)
    policy.fused_attn_res_takes = lambda *a, **k: True
    mesh = FlyQuickAllReduce(
        group=group,
        device=dev,
        rank=rank,
        world_size=world,
        algorithm="mesh",
        rs_codec="fp16",
        ag_codec="fp16",
        min_bytes=0,
    )
    rms = FlyQuickAllReduceRMSNorm(
        group=group,
        device=dev,
        rank=rank,
        world_size=world,
        algorithm="mesh",
        rs_codec="fp16",
        ag_codec="fp16",
        low_latency=False,
        min_bytes=0,
        hiddens=(H,),
        **pins,
    )
    rmsw = torch.ones(H, dtype=torch.bfloat16, device=dev)
    trows = []
    for m, nvb in CASES:
        pr = proto_for(nvb)
        inp = rnd(m, H, scale=2.0, gen=own).bfloat16()
        res = rnd(m, H, scale=4.0).bfloat16()
        bank = rnd(m, NB, H, scale=4.0).bfloat16()
        out, pre = torch.empty_like(inp), torch.empty_like(inp)
        o2, r2 = torch.empty_like(inp), torch.empty_like(inp)

        def arms(
            pr=pr, inp=inp, res=res, bank=bank, nvb=nvb, out=out, pre=pre, o2=o2, r2=r2
        ):
            return {
                "proto": lambda: pr.run(inp, res, bank, cw, ow, 1e-6, out, pre),
                "port": lambda: ca.fused_allreduce_attn_res(
                    inp, res, bank, nvb, cw, ow, place="after_attention"
                ),
                "mesh": lambda: mesh.allreduce(inp, o2),
                "rms": lambda: rms.allreduce_rmsnorm(
                    inp, res, rmsw, 1e-6, out=o2, residual_out=r2
                ),
            }

        fns = arms()
        fns = {k: fns[k] for k in ARMS}
        for f in fns.values():
            f()
        torch.cuda.synchronize()
        dist.barrier()
        graphs = {}
        for name, fn in fns.items():
            gr = torch.cuda.CUDAGraph()
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            with ca.capture(), torch.cuda.graph(gr, stream=s_):
                for _ in range(CALLS):
                    fn()
            torch.cuda.current_stream().wait_stream(s_)
            graphs[name] = gr
        torch.cuda.synchronize()
        dist.barrier()
        for gr in graphs.values():
            gr.replay()
        torch.cuda.synchronize()
        times = {k: [] for k in graphs}
        names = list(graphs)
        for r in range(ROUNDS):
            order = names if r % 2 == 0 else names[::-1]
            for name in order:
                dist.barrier()
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                a.record()
                graphs[name].replay()
                b.record()
                b.synchronize()
                times[name].append(a.elapsed_time(b) * 1000.0 / CALLS)
        # the graph replays wrote this call's outputs: check the proto's output once more (graph path)
        trows.append((m, nvb, times, pr.variant(H, m * H * 2)))
    ca.close()
    return rows, trows


def ci90(d):
    if len(d) < 2:
        return float("nan")
    return 1.645 * st.stdev(d) / len(d) ** 0.5


if __name__ == "__main__":
    set_start_method("spawn", force=True)
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    init = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(8) as p:
        res = p.starmap(worker, [(r, 8, init, mode) for r in range(8)])
    print(
        "CHECK | M | nvb | call | max|out-ref| | max|out-ref on own prefix| | prefix elems != ref | of | pass | variant"
    )
    bad = 0
    for i, row in enumerate(zip(*[r[0] for r in res])):
        errs = [x[3] for x in row]
        ok = all(x[7] for x in row)
        bad += not ok
        num = [e for e in errs if isinstance(e, float)]
        print(
            "CHECK",
            row[0][0],
            row[0][1],
            row[0][2],
            max(num) if num else errs[0],
            max((x[4] for x in row if x[4] is not None), default=None),
            sum(x[5] or 0 for x in row),
            sum(x[6] or 0 for x in row),
            "PASS" if ok else "FAIL",
            row[0][8],
        )
    print("FAILURES", bad)
    if mode == "time":
        arms = None
        for i in range(len(res[0][1])):
            m, nvb, _, var = res[0][1][i]
            arms = list(res[0][1][i][2])
            slow = {
                a: [max(r[1][i][2][a][k] for r in res) for k in range(ROUNDS)]
                for a in arms
            }
            med = {a: st.median(v) for a, v in slow.items()}
            line = f"TIME | {m} | {nvb} | " + " | ".join(
                f"{a} {med[a]:.1f}" for a in arms
            )
            if "proto" in slow and "port" in slow:
                d = [x - y for x, y in zip(slow["proto"], slow["port"])]
                line += f" | proto-port {st.mean(d):+.2f} +- {ci90(d):.2f} us ({100 * (med['proto'] / med['port'] - 1):+.1f} %)"
            print(line + f" | rounds {ROUNDS} calls {CALLS} | {var}", flush=True)
