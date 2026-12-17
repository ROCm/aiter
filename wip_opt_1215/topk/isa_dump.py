"""Dump AMDGCN ISA stats (VGPR/SGPR/spills/LDS) for Gluon prefill and decode top-k kernels."""
import os
import re
import sys
import torch

os.makedirs("/workspace/moe_work/opt_1215/topk/isa", exist_ok=True)
tag = sys.argv[1] if len(sys.argv) > 1 else "base"

p = torch.cuda.get_device_properties(0)
print(
    f"GPU: {p.name} | CUs: {p.multi_processor_count} | arch: {p.gcnArchName} | "
    f"LDS/blk: {p.shared_memory_per_block} | LDS/MP: {p.shared_memory_per_multiprocessor} | "
    f"regs/MP: {p.regs_per_multiprocessor}"
)

import aiter.ops.triton.topk_prefill as TP
import aiter.ops.triton.topk_decode as TD
from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_prefill import (
    _topk_prefill_kernel,
    _topk_classify_kernel,
)
from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_decode import (
    _topk_decode_filter,
    _topk_decode_select,
)


def inspect_compiled(name, comp):
    asm = comp.asm.get("amdgcn", "")
    path = f"/workspace/moe_work/opt_1215/topk/isa/{tag}_{name}.s"
    with open(path, "w") as f:
        f.write(asm)
    def get(pat):
        m = re.search(pat, asm)
        return m.group(1) if m else "?"
    vgpr = get(r"\.vgpr_count:\s+(\d+)")
    sgpr = get(r"\.sgpr_count:\s+(\d+)")
    vspill = get(r"\.vgpr_spill_count:\s+(\d+)")
    sspill = get(r"\.sgpr_spill_count:\s+(\d+)")
    lds = get(r"\.group_segment_fixed_size:\s+(\d+)")
    n_rl = len(re.findall(r"\bv_readlane_b32\b", asm))
    n_wl = len(re.findall(r"\bv_writelane_b32\b", asm))
    n_bar = len(re.findall(r"\bs_barrier_wait\b", asm))
    print(
        f"  [{tag}] {name:24s}: VGPR={vgpr:>3s} (spill={vspill}) "
        f"SGPR={sgpr:>3s} (spill={sspill:>2s}) LDS={lds:>6s}B "
        f"readlane={n_rl:>3d} writelane={n_wl:>3d} barriers={n_bar:>3d}"
    )


dev = "cuda"
# 1. Prefill main (rows=1024, width=93500)
lg = torch.randn((1024, 93504), device=dev)[:, :93500]
ks = torch.zeros(1024, dtype=torch.int32, device=dev)
ke = torch.full((1024,), 93500, dtype=torch.int32, device=dev)
out = torch.empty((1024, 2048), dtype=torch.int32, device=dev)
kw_pf = TP._prefill_kwargs(2048, 93500, True, False, False)
c_pf = _topk_prefill_kernel[(1024,)](lg, ks, ke, out, lg.stride(0), out.stride(0), **kw_pf)
torch.cuda.synchronize()
inspect_compiled("prefill_main", c_pf)

# 2. Prefill few_rows (DECODE config, rows=64, width=93500)
kw_pfd = TP._prefill_kwargs(2048, 93500, True, False, True)
c_pfd = _topk_prefill_kernel[(64,)](lg[:64], ks[:64], ke[:64], out[:64], lg.stride(0), out.stride(0), **kw_pfd)
torch.cuda.synchronize()
inspect_compiled("prefill_fewrows", c_pfd)

# 3. Prefill classify (rows=1024, width=4096)
lg_s = torch.randn((1024, 4096), device=dev)
ke_s = torch.full((1024,), 4096, dtype=torch.int32, device=dev)
kw_cl = TP._classify_kwargs(2048, 4096)
c_cl = _topk_classify_kernel[(1024,)](lg_s, ks, ke_s, out, lg_s.stride(0), out.stride(0), **kw_cl, ZERO_AGG=False)
torch.cuda.synchronize()
inspect_compiled("prefill_classify", c_cl)

# 4. Decode filter + select (rows=8, width=317440, values=None & values!=None)
lg_d = torch.randn((8, 317440), device=dev)
sl_d = torch.full((8,), 317440, dtype=torch.int32, device=dev)
out_d = torch.empty((8, 2048), dtype=torch.int32, device=dev)
val_d = torch.empty((8, 2048), dtype=torch.float32, device=dev)
TD.top_k_per_row_decode_gluon(lg_d, 1, sl_d, out_d, 2048, values=None)
TD.top_k_per_row_decode_gluon(lg_d, 1, sl_d, out_d, 2048, values=val_d)
torch.cuda.synchronize()

sc = TD._scratch[lg_d.device]
grid0 = min(TD.GMAX, max(1, TD.BLOCKS // 8), (317440 + TD.CHMIN - 1) // TD.CHMIN)
c_df = _topk_decode_filter[(grid0, 8)](
    lg_d, sl_d, sc[3], sc[0], sc[1], sc[2], lg_d.stride(0), 1, 317440,
    K=2048, CH=TD.CH, CAP=TD.CAP, CHMIN=TD.CHMIN, GMAX=TD.GMAX, NSL=TD.NSL, VEC=4, num_warps=TD.NUM_WARPS,
)
c_ds0 = _topk_decode_select[(8,)](
    lg_d, sl_d, out_d, out_d, sc[3], sc[0], sc[1], sc[2], lg_d.stride(0), out_d.stride(0), out_d.stride(0),
    1, 317440, grid0, K=2048, CAP=TD.CAP, CHMIN=TD.CHMIN, GMAX=TD.GMAX, NSL=TD.NSL, VEC=4, HAS_VALS=False, num_warps=TD.SEL_WARPS,
)
c_ds1 = _topk_decode_select[(8,)](
    lg_d, sl_d, out_d, val_d, sc[3], sc[0], sc[1], sc[2], lg_d.stride(0), out_d.stride(0), val_d.stride(0),
    1, 317440, grid0, K=2048, CAP=TD.CAP, CHMIN=TD.CHMIN, GMAX=TD.GMAX, NSL=TD.NSL, VEC=4, HAS_VALS=True, num_warps=TD.SEL_WARPS,
)
torch.cuda.synchronize()
inspect_compiled("decode_filter", c_df)
inspect_compiled("decode_select_noval", c_ds0)
inspect_compiled("decode_select_val", c_ds1)
