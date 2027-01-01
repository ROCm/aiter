"""What gemm_a16w16_ really launches for the latent up call (N=1792, K=3584, residual, row pitch 7168) at every M. CPU only."""
import itertools, json, torch
import aiter.ops.triton.gemm.basic.gemm_a16w16 as op
from aiter.ops.triton.utils._triton import arch_info
arch_info._CACHED_ARCH = "gfx1250"
op._is_gluon_available = lambda: True
op.get_arch = lambda: "gfx1250"
import aiter.ops.flydsl.gemm_a16w16_tdm as tdm
import aiter.jit.utils.chip_info as chip
chip.get_gfx_runtime = lambda: "gfx1250"
from types import SimpleNamespace
torch.cuda.get_device_properties = lambda d=None: SimpleNamespace(multi_processor_count=256, gcnArchName="gfx1250")
from aiter.ops.flydsl.kernels import gemm_a16w16_tdm_gfx1250 as ring, gemm_a16w16_direct_gfx1250 as direct
op.USE_LRU_CACHE = False
N, K, LDY = 1792, 3584, 7168
seen = {}
def row(x, w, y, dtype, r, add_residual=False):
    plan = [v for v in r if not isinstance(v, str)]; o = tuple(v for v in r if isinstance(v, str)); m = x.shape[0]
    if o == ("direct",):
        p = direct.DirectPlan(N, K, plan[0], plan[1], 2, add_residual, LDY, plan[2]); got = ("FlyDSL direct", plan[0], plan[1], f"1x{plan[2]}", p.workgroups, "4 waves, a quarter of K each")
    else:
        t = tuple(plan); opts = tdm._ring_options(o, m, N, t, "residual", False)
        assert tdm._has_ring_plan(N, K, *t, 2, True, LDY, opts=opts)
        got = ("FlyDSL ring", t[0], t[1], f"{t[2]}x{t[3]}", ring.ring_workgroups(m, N, *t), "in order, " + str(opts))
    seen["v"] = got; return y
tdm.gemm_a16w16_tdm_row = row
class Kern:
    def __init__(s, n): s.n = n
    def __getitem__(s, g):
        def f(*a, **k):
            cta = k["num_ctas"]
            seen["v"] = ("Gluon " + s.n, k["BLOCK_M"], k["BLOCK_N"], f"cluster of {cta}", g[0] * cta, f"BK {k['BLOCK_K']} waves {k['num_warps']} sliced {k.get('SLICED_K', 'always' if 'RED_SMEM' in k else 0)} buffers {k['NUM_BUFFERS']}", )
        return f
import aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 as gk
for k in list(gk._KERNEL_MAP): gk._KERNEL_MAP[k] = Kern(k)
big = torch.zeros(8192, LDY, dtype=torch.bfloat16); w = torch.zeros(N, K, dtype=torch.bfloat16)
rows = []
for m in [*range(1, 513), 576, 768, 1024, 2048, 4096, 8192]:
    x = torch.zeros(m, K, dtype=torch.bfloat16); y = big[:m, N:2 * N]
    seen.clear(); op._gemm_a16w16_native(x, w, None, torch.bfloat16, y, None, None, False, "bandwidth_bound", None, False, True)
    rows.append((m, seen["v"]))
for v, g in itertools.groupby(rows, key=lambda r: r[1]):
    g = [m for m, _ in g]; print(f"{g[0]}-{g[-1]}", *v, sep=" | ")
