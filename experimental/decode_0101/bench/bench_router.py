"""Router + sort: today's grids, a second graph of them as noise arm, and the grids of untested/router-sort.patch (its router_cand
copy, not changed here). One GPU:
  python bench_router.py --rounds 1 --repeat 1
  python bench_router.py
  python bench_router.py --stress 10000 --rounds 0
The control is today's launch with (default) or without (--tags 0) tagged counts, at 257 to 768 rows with its zero fill.
The rank of a row inside a workgroup comes from an LDS atomic of several waves, so the order of the rows of an expert may change from
launch to launch, today too. ids, histogram, offsets and tile map must have equal bits, gather and gate are compared sorted by row.
--cpu-test runs the same flow with a torch router, no GPU."""
import argparse, functools, importlib.util, json, os, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2] / "work"; CAND = ROOT / "router_cand"
ROWS = [1, 2, 5, 6, 12, 16, 17, 24, 32, 33, 48, 64, 65, 96, 97, 128, 144, 192, 208, 209, 240, 256, 257, 288, 385, 512]
E, D, NK, GUARD = 896, 3584, 16, 256
p = argparse.ArgumentParser()
p.add_argument("--rows", nargs="+", type=int, default=ROWS); p.add_argument("--tags", type=int, default=1, choices=[0, 1])
p.add_argument("--rounds", type=int, default=7); p.add_argument("--repeat", type=int, default=12); p.add_argument("--stress", type=int, default=0)
p.add_argument("--seed", type=int, default=1310); p.add_argument("--cpu-test", action="store_true"); p.add_argument("--break-arm", default="", help="cpu-test: this arm breaks a tie the wrong way")
a = p.parse_args(); assert all(1 <= m <= 768 for m in a.rows)
sys.path[:0] = [str(HERE), str(ROOT / "research/compiler")]
if a.cpu_test: os.environ.update(ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
os.environ.update(FLYDSL_RUNTIME_ENABLE_CACHE="0", FLYDSL_GPU_ARCH="gfx1250", GPU_ARCHS="gfx1250", TRITON_HIP_USE_EXPERT_SCHEDULING="0")
import torch
DEV = "cpu" if a.cpu_test else "cuda"
BASE_GRIDS = ((40, 16, 8), (208, 16, 16)); CAND_GRIDS = ((16, 16, 1), (32, 8, 4), (64, 8, 8), (128, 8, 16), (256, 16, 16), (512, 32, 16))
pad = lambda v, q: -(-v // q) * q

def grid(arm, m):
    """(waves, workgroups, cluster, tags, persist) as in _route_grid and moe_a4w4_forward of the two sources."""
    if arm == "cand":
        for most, nw, wg in CAND_GRIDS:
            if m <= most: return nw, wg, 1, wg, True
    elif a.tags:
        for most, nw, wg in BASE_GRIDS:
            if m <= most: return nw, wg, wg, wg, True
    wg = 16 if m <= 128 else 256; nw = 8 if m <= 8 * wg else 16 if m <= 16 * wg else 32
    return nw, wg, 1 if arm == "cand" else 16, 0, arm == "cand" or m <= 256

def sizes(m):
    """Word offsets of the routing block, as _sizes() for the older expert GEMMs."""
    n = m * NK; bm = 16 if m <= 256 else 32; nt = n if n <= E else E - 1 - (E - n - 1) // bm
    sw = pad(E + 128 + 256 * 640, 64); ep = pad(E, 64); m0 = sw + ep + 64; no = pad(E + 1, 1024); p0 = m0 + 2 * no; ntp = pad(nt, 64); g0 = p0 + ntp + ep
    return dict(n=n, bm=bm, nt=nt, no=no, sw=sw, m0=m0, p0=p0, h0=p0 + ntp, g0=g0, size=g0 + 2 * n)

def inputs(m, banks, kind):
    """Logits and bias. ties: few distinct values, whole groups equal at the edge of the top 16. skew: the same experts for most rows."""
    r = torch.Generator(device=DEV).manual_seed(a.seed + m); s = (banks, m, E)
    if kind == "ties": lg = torch.randint(-3, 4, s, generator=r, device=DEV).float() * 0.5; return lg, torch.zeros(E, device=DEV)
    if kind == "equal": return torch.full(s, 0.25, device=DEV), torch.zeros(E, device=DEV)
    lg = torch.randn(s, generator=r, device=DEV)
    if kind == "skew": lg = (lg * 8).round() / 8; lg[..., 100:112] += 6.0; return lg.clamp(-8, 12), torch.zeros(E, device=DEV)
    return lg * 1.5, torch.randn(E, generator=r, device=DEV) * 0.05

class Arm:
    """One kernel with a routing block of its own, kept over all launches like the block of a stream."""
    def __init__(self, arm, ctx): self.arm, self.ctx, self.blocks = arm, ctx, {}
    def block(self, m):
        if "b" not in self.blocks: self.blocks["b"] = torch.zeros(max(sizes(q)["size"] for q in (256, 512, 768)) + 4096, dtype=torch.int32, device=DEV)
        return self.blocks["b"]
    def launch(self, m, lg, bias, x, o):
        z = sizes(m); b = self.block(m); g = grid("cand" if self.arm == "cand" else "control", m)
        if not g[4]: b[:z["size"]].zero_()
        self.ctx(self.arm, g, m, z, b, lg, bias, x, o)

class Kernels:
    def __init__(self, stream):
        import gate, flydsl.compiler as flyc, flydsl.expr as fx
        self.gate, self.flyc, self.fx, self.stream = gate, flyc, fx, fx.Stream(stream.cuda_stream); self.err = torch.zeros(1, dtype=torch.int32, device=DEV)
        src = {"control": ROOT / "aiter_src/aiter/ops/flydsl/kernels/moe_a4w4_router_gfx1250.py", "cand": CAND / "moe_a4w4_router_gfx1250.py"}
        self.mod = {k: gate.load("aiter.ops.flydsl.kernels._route_" + k, f) for k, f in src.items()}
    @functools.cache
    def build(self, arm, nw, cs, tags, persist, tree):
        fun = self.mod[arm].build(nw, cs=cs, jobs=False, decode_tree=tree, persist=persist, tags=tags); q = self.flyc.from_c_void_p(self.fx.Uint8, 0)
        cf, _, bad = self.gate.fly(fun, [q] * 14 + [96, 16, E * 4, D * 2, 4, 1200, q], f"route_{arm}_nw{nw}_cs{cs}_tags{tags}_p{int(persist)}_tree{int(tree)}", HERE / "work/runtime", matrix=False)
        assert not bad, bad; return cf
    def __call__(self, arm, g, m, z, b, lg, bias, x, o):
        nw, wg, cs, tags, persist = g; at = lambda i: b.data_ptr() + 4 * i
        ptr = [lg.data_ptr(), x.data_ptr(), bias.data_ptr(), at(0), *(o[k].data_ptr() for k in ("hq", "hs", "ids")), at(z["h0"]), at(z["m0"]), at(z["m0"] + z["no"]), at(z["p0"]), at(z["g0"]), at(z["g0"] + z["n"]), o["gate"].data_ptr()]
        ptr = [self.flyc.from_c_void_p(self.fx.Uint8, q) for q in ptr]
        self.build("cand" if arm == "cand" else "control", nw, cs, tags, persist, m <= 256)(*ptr, m, wg, lg.stride(0) * 4, x.stride(0) * 2, z["bm"].bit_length() - 1, z["nt"], self.flyc.from_c_void_p(self.fx.Uint8, self.err.data_ptr()), self.stream)
    def errors(self): return int(self.err.item())

class Fake:
    """Torch router with the rank inside a group of rows in random order, like the kernel."""
    def __init__(self, stream): pass
    def errors(self): return 0
    def __call__(self, arm, g, m, z, b, lg, bias, x, o):
        n = z["n"]; s = torch.sigmoid(lg) + bias; v, i = torch.sort(s, dim=-1, descending=True, stable=True); i, v = i[:, :NK], v[:, :NK]
        if arm == a.break_arm: i, v = (q.clone() for q in torch.sort(s.flip(-1), dim=-1, descending=True, stable=True)[::-1]); i = E - 1 - i[:, :NK]; v = v[:, :NK]
        o["ids"].copy_(i.short()); v = v / v.sum(-1, keepdim=True); o["hq"].copy_(x.view(torch.uint8)[:, ::4]); o["hs"].fill_(3)
        e = i.reshape(-1); hist = torch.bincount(e, minlength=E); off = torch.cat([hist.new_zeros(1), hist.cumsum(0)]); tl = (hist + z["bm"] - 1) // z["bm"]; ot = torch.cat([tl.new_zeros(1), tl.cumsum(0)])
        key = e * 4096 * 1024 + (torch.arange(n) // NK // g[0]) * 4096 + torch.randint(0, 4096, (n,)); order = torch.sort(key)[1]
        b[z["g0"] : z["g0"] + n] = order.int(); pos = torch.empty(n, dtype=torch.int32); pos[order] = torch.arange(n, dtype=torch.int32); b[z["g0"] + n : z["g0"] + 2 * n] = pos
        o["gate"].copy_(v.reshape(-1)[order]); b[z["h0"] : z["h0"] + E] = hist.int(); b[z["m0"] : z["m0"] + E + 1] = off.int(); b[z["m0"] + z["no"] : z["m0"] + z["no"] + E + 1] = ot.int()
        pm = torch.full((z["nt"],), -1, dtype=torch.int32); ex = torch.repeat_interleave(torch.arange(E), tl); pm[: len(ex)] = ((torch.arange(len(ex)) - ot[ex]) << 16 | ex).int(); b[z["p0"] : z["p0"] + z["nt"]] = pm

class Graph:
    def __init__(self, f, stream):
        if a.cpu_test: self.replay = f; return
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream): f()
        self.g = g; self.replay = g.replay
def timed(f):
    if a.cpu_test: f(); return 1.0
    b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); b.record(); f(); e.record(); e.synchronize(); return b.elapsed_time(e) * 1000

def canon(z, b, o):
    """What must be equal: a dict of tensors. Works inside a graph (fixed shapes)."""
    n = z["n"]; gather = b[z["g0"] : z["g0"] + n].long(); scat = b[z["g0"] + n : z["g0"] + 2 * n].long(); ids = o["ids"].reshape(-1).long()
    safe = gather.clamp(0, n - 1); ex = ids[safe].clamp(0, E - 1); off = b[z["m0"] : z["m0"] + E + 1].long(); here = torch.arange(n, device=DEV)
    fine = (gather == safe) & (scat[safe] == here) & (off[ex] <= here) & (here < off[ex + 1])  # a permutation, and every row inside its expert
    return dict(ids=o["ids"].clone(), hist=b[z["h0"] : z["h0"] + E].clone(), offs=b[z["m0"] : z["m0"] + E + 1].clone(), offs_pad=b[z["m0"] + z["no"] : z["m0"] + z["no"] + E + 1].clone(),
                pid_map=b[z["p0"] : z["p0"] + z["nt"]].clone(), sorted_ok=fine.clone(), gate=o["gate"].view(torch.int32)[scat.clamp(0, n - 1)].clone(), hq=o["hq"].clone(), hs=o["hs"].clone())

def main():
    if a.cpu_test: stream = None; kern = Fake(None)
    else:
        sys.argv = sys.argv[:1]; import bench_up; bench_up.protect(); pr = torch.cuda.get_device_properties(0); assert pr.gcnArchName.split(":")[0] == "gfx1250" and pr.multi_processor_count == 256
        stream = torch.cuda.Stream(); torch.cuda.set_stream(stream); kern = Kernels(stream)
    arms = {n: Arm(n, kern) for n in ("control", "noise", "cand")}; banks = 8
    with torch.inference_mode():
        for m in a.rows:
            z = sizes(m); n = z["n"]; raw = {}; o = {}
            for k, shape, t in (("ids", (m, NK), torch.int16), ("gate", (n,), torch.float32), ("hq", (m, D // 2), torch.uint8), ("hs", (m, D // 32), torch.uint8)):
                size = torch.empty(0, dtype=t).element_size(); cnt = pad(torch.Size(shape).numel() * size, 256) ; raw[k] = torch.full((cnt + 2 * GUARD,), 0xA5, dtype=torch.uint8, device=DEV)
                o[k] = raw[k][GUARD : GUARD + torch.Size(shape).numel() * size].view(t).view(shape)
            x = torch.empty((banks, m, D), dtype=torch.bfloat16, device=DEV).normal_()
            def whole(arm, lg, bias, j): arms[arm].launch(m, lg[j], bias, x[j], o)
            def guards():
                for k, v in raw.items():
                    e = GUARD + o[k].numel() * o[k].element_size()
                    if not ((v[:GUARD] == 0xA5).all() and (v[e:] == 0xA5).all()): return False
                return True
            for kind in ("random", "ties", "equal", "skew"):
                lg, bias = inputs(m, banks, kind); ref = {}
                for arm in arms:
                    for j in range(banks):
                        for mode in ("eager", "graph"):
                            for v in o.values(): v.view(torch.uint8).fill_(0x5A)
                            f = lambda: whole(arm, lg, bias, j)
                            if mode == "eager": f()
                            elif j < 2: Graph(f, stream).replay()
                            else: continue
                            got = canon(z, arms[arm].block(m), o); where = f"{arm} {mode} {kind} at {m} rows, bank {j}"
                            assert got["sorted_ok"].all().item(), where + ": gather, scatter and offsets do not fit"
                            assert guards(), where + ": wrote outside"; assert not kern.errors(), where + ": watchdog"
                            if arm == "control" and mode == "eager":
                                ref[j] = got; h = torch.bincount(got["ids"].reshape(-1).long(), minlength=E); assert torch.equal(h.int(), got["hist"]), where
                                if kind != "random":  # no bias: the order of the logits decides, the lower id wins a tie
                                    want = torch.sort(torch.sort(lg[j], dim=-1, descending=True, stable=True)[1][:, :NK], dim=-1)[0]; assert torch.equal(torch.sort(got["ids"].long(), -1)[0], want), where + ": ids are not the top 16"
                            for k in got: assert torch.equal(got[k], ref[j][k]), f"{where}: {k} differs in {(got[k] != ref[j][k]).sum().item()} values"
            print("EXACT", m, {k: grid("cand" if k == "cand" else "control", m) for k in arms}, "ids, histogram, offsets, tile map, gates, quantized rows; guards unchanged", flush=True)
            lg, bias = inputs(m, banks, "random")
            if a.stress:
                lt, bt = inputs(m, 1, "ties"); sticky = torch.zeros((), dtype=torch.bool, device=DEV); arms["cand"].launch(m, lt[0], bt, x[0], o); want = canon(z, arms["cand"].block(m), o)
                def step():
                    for v in o.values(): v.view(torch.uint8).fill_(0x5A)
                    arms["cand"].launch(m, lt[0], bt, x[0], o); got = canon(z, arms["cand"].block(m), o)
                    for k in got: sticky.logical_or_((got[k] != want[k]).any())
                g = Graph(step, stream); sticky.zero_()
                for _ in range(a.stress): g.replay()
                assert not sticky.item() and not kern.errors() and guards(), f"stress {m}"; print("STRESS", m, a.stress, "every replay exact", flush=True)
            if not a.rounds: continue
            graphs = {k: Graph(lambda k=k: [whole(k, lg, bias, j) for j in range(banks)], stream) for k in arms}; values = {k: [] for k in arms}; names = list(arms)
            for k in names: graphs[k].replay()
            for _ in range(a.rounds):
                for order in (names, names[::-1]):
                    for k in order: values[k].append(timed(lambda: [graphs[k].replay() for _ in range(a.repeat)]) / (a.repeat * banks))
            assert not kern.errors() and guards()
            orders = {k: [round(statistics.median(v[t::2]), 3) for t in range(2)] for k, v in values.items()}
            print("MEASURED", json.dumps(dict(rows=m, us={k: round(sum(v) / 2, 3) for k, v in orders.items()}, orders=orders, roof_us=2.0)), flush=True)
    print("DONE", flush=True)
if __name__ == "__main__": main()
