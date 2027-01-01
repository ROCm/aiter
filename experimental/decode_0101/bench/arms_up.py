"""The arms of the latent up GEMM at every M: builders of the audited launchers. N = 1792, K = 3584, BF16 residual, row pitch 7168."""
import json
import gate
import flydsl.compiler as flyc, flydsl.expr as fx
N, K, LDY = 1792, 3584, 7168
TABLE = json.loads((gate.HERE / "up_table.json").read_text())
PKG = "aiter.ops.flydsl.kernels."
def module(name):
    if name not in module.seen:
        path = gate.HERE / ("new/aiter/ops/flydsl/kernels/gemm_a16w16_sliced_gfx1250.py" if name == "sliced" else f"new/ctl/{name}.py")
        module.seen[name] = gate.load(PKG + "_up_" + name, path)
    return module.seen[name]
module.seen = {}
def today(m):
    """Kernel of today: ("direct", rows, cols, share), ("gluon", M of the entry) or ("ring", tile)."""
    if m <= 8: return ("direct", 8, 8, 4)
    if m <= 128: return ("gluon", next(e for e in (16, 32, 64, 128) if m <= e))
    if m <= 512: return ("ring", 64, 32 if m <= 256 else 64, 4, 4)
def pick(table, m): return next(tuple(r[1:]) for r in TABLE[table] if m <= r[0])
def top(table, m): return next(r[0] for r in TABLE[table] if m <= r[0])
def launcher(spec, most=None):
    """(launcher, workgroups(m)) of a FlyDSL arm."""
    kind, *a = spec
    if kind == "direct":
        mod = module("direct_control"); p = mod.DirectPlan(N, K, a[0], a[1], 2, True, LDY, a[2])
        return mod.build_gemm_tdm_direct_gfx1250(N, K, a[0], a[1], False, True, LDY, a[2]), None
    if kind in ("ring", "group"):
        mod = module("ring_control" if kind == "ring" else "ring_group")
        opts = () if kind == "ring" else ("grouped_lds", "single")
        return mod.build_gemm_tdm_ring_gfx1250(N, K, *a, False, True, LDY, opts), lambda m: mod.ring_workgroups(m, N, *a)
    mod = module("sliced"); p = mod.SlicedPlan(N, K, *a, 2, True, LDY)
    return mod.build_gemm_tdm_sliced_gfx1250(N, K, *a, False, True, LDY), p.workgroups
def compiled(spec, out=gate.HERE / "isa"):
    """The launcher, built without a launch and checked. Raises if the gate fails."""
    fun, groups = launcher(spec)
    p0 = flyc.from_c_void_p(fx.BFloat16, 0)
    args = [p0] * 3 + [1] + ([] if groups is None else [groups(1)])
    cf, r, bad = gate.fly(fun, args, "up_" + "_".join(map(str, spec)), out)
    if bad: raise RuntimeError((spec, bad))
    return cf, groups
def arms(m, extra=True):
    """name -> spec. same: bits of today. other: another order of the sums."""
    out = {"control": today(m)}
    for name in TABLE:
        if name.startswith("other") and not extra: continue
        if m <= TABLE[name][-1][0]:
            spec = pick(name, m)
            if spec[0] is None: continue
            out[name] = ("group", *spec[:4]) if len(spec) == 4 else ("sliced", *spec)
    return out
