"""Latent up GEMM: today's kernel (protected), a second graph of it as noise arm, and the candidates. One GPU:
  python bench_up.py --rounds 1 --repeat 1
  python bench_up.py --rows 1 2 5 6 12 16 17 24 32
  python bench_up.py --stress 10000 --rounds 0
--cpu-test runs the same flow with torch in place of the kernels, no GPU."""
import argparse, fcntl, functools, json, math, os, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2] / "work"
ROWS = [1, 2, 5, 6, 12, 16, 17, 24, 32, 33, 48, 64, 65, 96, 97, 128, 144, 192, 208, 209, 240, 256, 257, 288, 385, 512]
N, K, LDY, GUARD, POISON = 1792, 3584, 7168, 512, 0x7FC1
p = argparse.ArgumentParser()
p.add_argument("--rows", nargs="+", type=int, default=ROWS)
p.add_argument("--arms", nargs="+", default=["same", "same2"], choices=["same", "same2", "other"])
p.add_argument("--rounds", type=int, default=7); p.add_argument("--repeat", type=int, default=12)
p.add_argument("--stress", type=int, default=0); p.add_argument("--seed", type=int, default=1310)
p.add_argument("--between", action="store_true", help="another kernel with 13 KB of code before every launch, as in a layer: cold code")
p.add_argument("--cpu-test", action="store_true"); p.add_argument("--break-arm", default="", help="cpu-test: this arm writes one wrong value")
a = p.parse_args()
assert all(1 <= m <= 512 for m in a.rows) and a.rounds >= 0 and a.repeat > 0 and a.stress >= 0
sys.path[:0] = [str(HERE), str(ROOT / "research/compiler")]
if a.cpu_test: os.environ.update(ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
else: os.environ["TRITON_CACHE_DIR"] = str(HERE / "work/triton_bench")  # only protected kernels
os.environ.update(TRITON_HIP_USE_EXPERT_SCHEDULING="0", FLYDSL_RUNTIME_ENABLE_CACHE="0", FLYDSL_GPU_ARCH="gfx1250", GPU_ARCHS="gfx1250")
import torch
DEV = "cpu" if a.cpu_test else "cuda"

def protect():
    gpu = os.environ.get("ROCR_VISIBLE_DEVICES", "")
    assert gpu in ("0", "1", "2", "3") and os.environ.get("HIP_VISIBLE_DEVICES") == "0"
    assert not any((ROOT / q).exists() for q in ("HALT", "../HALT", f"locks/hold{gpu}"))
    with (ROOT / f"locks/gpu{gpu}").open() as fd:
        try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return
        raise RuntimeError("GPU lock required")

class Kernels:
    """spec -> launch(x, w, y pointer tensors of one bank). Every binary passes the gate before its first launch."""
    def __init__(self, stream):
        import protect as post, gate, arms_up, gluon_up; post.install()
        import flydsl.compiler as flyc, flydsl.expr as fx
        self.gate, self.arms, self.flyc, self.fx, self.stream = gate, arms_up, flyc, fx, fx.Stream(stream.cuda_stream)
        self.op, installed = gluon_up.control(False); self.op.USE_LRU_CACHE = False; self.seen = set()
        for fn in installed._KERNEL_MAP.values(): self.checked(fn)
    def checked(self, fn):
        run = fn.run
        def f(*b, **k):
            bin_ = run(*b, **dict(k, warmup=True))
            if bin_.hash not in self.seen:
                _, bad = self.gate.check_elf(bin_.asm["hsaco"], "gluon_" + bin_.hash[:12], HERE / "work/runtime"); assert not bad, bad
                self.seen.add(bin_.hash)
            return run(*b, **k)
        fn.run = f
    @functools.cache
    def fly(self, spec): return self.arms.compiled(spec, HERE / "work/runtime")
    def get(self, spec, m):
        if spec[0] == "gluon":
            return lambda x, w, y: self.op._gemm_a16w16_native(x, w, None, torch.bfloat16, y, None, None, False, "bandwidth_bound", None, False, True)
        cf, groups = self.fly(spec); extra = () if groups is None else (groups(m),)
        def launch(x, w, y):
            ptr = [t.data_ptr() for t in (x, w, y)]; assert not any(q % 16 for q in ptr)
            cf(*(self.flyc.from_c_void_p(self.fx.BFloat16, q) for q in ptr), m, *extra, self.stream)
        return launch

class Fake:
    """The flow without a GPU."""
    def __init__(self, stream): import types; self.arms = types.SimpleNamespace(arms=self.specs)
    def specs(self, m, extra=True):
        t = json.loads((HERE / "up_table.json").read_text()); out = {"control": ("torch", "control")}
        for n in t:
            if m <= t[n][-1][0] and next(r[1] for r in t[n] if m <= r[0]) is not None: out[n] = ("torch", n)
        return out
    def get(self, spec, m):
        def launch(x, w, y):
            y.copy_((x.float() @ w.float().T + y.float()).bfloat16())
            if spec[1] == a.break_arm: y.view(torch.int16)[-1, -1] ^= 1
        return launch
class FakeGraph:
    def __init__(self, f): self.replay = f

def graph(f, stream):
    """The launches of f as a graph."""
    if a.cpu_test: return FakeGraph(f)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream): f()
    return g

def timed(f):
    if a.cpu_test: f(); return 1.0
    b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); b.record(); f(); e.record(); e.synchronize(); return b.elapsed_time(e) * 1000

def main():
    if a.cpu_test: stream, ctx = None, torch.inference_mode(); kern = Fake(None); slots = 3
    else:
        protect(); assert torch.cuda.device_count() == 1; pr = torch.cuda.get_device_properties(0)
        assert pr.gcnArchName.split(":")[0] == "gfx1250" and pr.multi_processor_count == 256
        stream = torch.cuda.Stream(); torch.cuda.set_stream(stream); ctx = torch.inference_mode(); kern = Kernels(stream)
        slots = 1 + math.ceil((512 << 20) / (N * K * 2)); assert (slots - 1) * N * K * 2 >= 512 << 20
    with ctx:
        torch.manual_seed(a.seed); w = torch.empty((slots, N, K), dtype=torch.bfloat16, device=DEV).normal_(std=0.012); sep = None
        if a.between and not a.cpu_test:
            other = kern.get(("ring", 64, 64, 4, 4), 1); ox = torch.zeros((1, K), dtype=torch.bfloat16, device=DEV); oy = torch.zeros((1, LDY), dtype=torch.bfloat16, device=DEV)
            sep = lambda: other(ox, w[0], oy[:, :N])
        for m in a.rows:
            specs = kern.arms.arms(m); names = ["control", "noise"] + [n for n in a.arms if n in specs]; specs["noise"] = specs["control"]
            x = torch.empty((slots, m, K), dtype=torch.bfloat16, device=DEV).normal_()
            buf = torch.full((slots, m * LDY + 2 * GUARD), POISON, dtype=torch.int16, device=DEV); full = buf[:, GUARD:-GUARD].view(slots, m, LDY)
            full.view(torch.bfloat16).normal_()
            # banks go through the four column shards. Bank 0 and 1: old Y = minus the product, so the rounding of every sum shows
            out = [full[j, :, j % 4 * N : j % 4 * N + N].view(torch.bfloat16) for j in range(slots)]
            for j in range(2): out[j].copy_(-(x[j].double() @ w[j].double().T).bfloat16())
            init = buf.clone(); launch = {n: kern.get(specs[n], m) for n in names}
            def run(n):
                for j in range(slots):
                    if sep: sep()
                    launch[n](x[j], w[j], out[j])
            def fresh(f): buf.copy_(init); f(); return buf
            ref = fresh(lambda: run("control")).clone(); own = torch.zeros_like(full, dtype=torch.bool)
            for j in range(slots): own[j, :, j % 4 * N : j % 4 * N + N] = True
            keep = torch.ones_like(buf, dtype=torch.bool); keep[:, GUARD:-GUARD] = ~own.view(slots, -1)
            assert torch.equal(ref[keep], init[keep]), f"control wrote outside its columns at {m} rows"
            assert all(torch.isfinite(o).all().item() for o in out)
            def error(n):
                worst = 0.0
                for j in range(min(slots, 4)):
                    t = x[j].double() @ w[j].double().T + init[j, GUARD:-GUARD].view(m, LDY)[:, j % 4 * N : j % 4 * N + N].view(torch.bfloat16).double()
                    worst = max(worst, ((out[j].double() - t).norm() / (x[j].double() @ w[j].double().T).norm()).item())
                return worst
            base = error("control"); assert base < 0.01, f"control error {base}"
            refs = {n: ref for n in names}
            def same(n, want, what):
                if torch.equal(buf, want): return
                bad = (buf != want).nonzero(); outside = (buf[keep] != want[keep]).sum().item()
                raise AssertionError(f"{n} {what} at {m} rows: {len(bad)} values differ, {outside} outside its columns, first {bad[0].tolist()}, error {error(n):.3e} control {base:.3e}")
            graphs = {}
            for n in names:
                fresh(lambda: run(n))
                if n == "other":  # other order of the sums: its own reference, error against FP64
                    assert torch.equal(buf[keep], init[keep]); e = error(n); d = (buf != ref).sum().item(); assert e < base * 1.02 + 1e-7, (n, m, e, base)
                    print("OTHER", m, f"values that differ from today {d}, error {e:.4e} control {base:.4e}", flush=True); refs[n] = buf.clone()
                same(n, refs[n], "eager"); graphs[n] = graph(lambda n=n: run(n), stream); fresh(graphs[n].replay); same(n, refs[n], "graph")
            print("BITWISE", m, {n: specs[n] for n in names}, slots, "banks, guards and neighbour columns unchanged", flush=True)
            if a.stress:
                for n in names[2:]:
                    sticky = torch.zeros((), dtype=torch.bool, device=DEV)
                    def step(n=n): buf[0].copy_(init[0]); launch[n](x[0], w[0], out[0]); sticky.logical_or_((buf[0] != refs[n][0]).any())
                    buf.copy_(init); g = graph(step, stream); sticky.zero_()
                    for _ in range(a.stress): g.replay()
                    assert not sticky.item(), f"stress {n} {m}"
                    print("STRESS", m, n, a.stress, "every replay exact", flush=True)
            if not a.rounds: continue
            gap = graph(lambda: [sep() for _ in range(slots)], stream) if sep else None
            # after `repeat` replays Y holds repeat products: every arm must get the same bits again
            many = {}
            for n in names: many[n] = fresh(lambda: [graphs[n].replay() for _ in range(a.repeat)]).clone() if n in ("control", "other") else many["control"]
            values = {n: [] for n in names}; gaps = []
            for _ in range(a.rounds):
                for order in (names, names[::-1]):
                    for n in order:
                        buf.copy_(init); values[n].append(timed(lambda: [graphs[n].replay() for _ in range(a.repeat)]) / (a.repeat * slots)); same(n, many[n], "timing")
                    if gap: gaps.append(timed(lambda: [gap.replay() for _ in range(a.repeat)]) / (a.repeat * slots))
            roof = max(2.0, (2 * (N * K + m * K) + 4 * m * N) / 17e6, 2 * m * N * K / 3506e6)
            orders = {n: [round(statistics.median(v[t::2]), 3) for t in range(2)] for n, v in values.items()}; us = {n: round(sum(v) / 2, 3) for n, v in orders.items()}
            print("MEASURED", json.dumps(dict(rows=m, us=us, orders=orders, roof_us=round(roof, 3), between_us=round(statistics.median(gaps), 3) if gaps else 0, arms={n: list(map(str, specs[n])) for n in names})), flush=True)
    print("DONE", flush=True)
if __name__ == "__main__": main()
