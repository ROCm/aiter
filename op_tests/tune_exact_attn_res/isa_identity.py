"""Knob-off ISA identity check (knob-search-tuning Phase 2 contract), compile only, one process per build.

  python isa_identity.py <src_dir> <out_dir> <world> <M> <nvb> <nwg> <nwaves> [k=v,...]

compiles fused_ar_attnres_flydsl.build from <src_dir> (FLYDSL_COMPILE_COMPILE_ONLY=1, no launch) with dummy
tensors and leaves the final ISA under <out_dir>. Run it once on the original copy (with WORLD patched to the TP
size when it is not 8) and once on this directory, then diff the ISA with the kernel symbol normalized
(isa_diff.sh).
"""

import os
import sys

src, out, world, M, nvb, nwg, nwaves = sys.argv[1:8]
kn = dict(
    kv.split("=")
    for kv in (sys.argv[8].split(",") if len(sys.argv) > 8 and sys.argv[8] else [])
)
os.environ["FLYDSL_COMPILE_COMPILE_ONLY"] = "1"
os.environ["FLYDSL_COMPILE_ONLY"] = "1"
os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = out
os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = os.path.join(out, "cache")
sys.path.insert(0, os.path.abspath(src))
import flydsl.compiler as flyc
import fused_ar_attnres_flydsl as F
import torch

from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg

world, M, nvb, nwg, nwaves = int(world), int(M), int(nvb), int(nwg), int(nwaves)
H = 7168
dev = torch.device("cuda:0")
tab = torch.zeros(world, dtype=torch.int64, device=dev)
pre = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
bank = torch.zeros(M, 9, H, dtype=torch.bfloat16, device=dev)[:, :nvb]
cw = torch.zeros(H, dtype=torch.float32, device=dev)
args = (
    tab,
    tab,
    tab,
    pre,
    bank,
    cw,
    cw,
    pre,
    pre,
    bank.stride(0),
    bank.stride(1),
    current_stream_arg(dev),
)
if (
    "x_ptr"
    in open(os.path.join(src, "fused_ar_attnres_flydsl.py")).read()  # noqa: SIM115
):
    args = args[:-1] + (pre, args[-1])
if "knobs" in F.build.__code__.co_varnames:
    fn = F.build(
        M,
        H,
        nvb,
        nwg,
        nwaves,
        0,
        1e-6,
        1e-6,
        world,
        {k: int(v) for k, v in kn.items()},
        0,
        0,
    )
else:
    assert not kn, "the original build has no knobs"
    fn = F.build(M, H, nvb, nwg, nwaves, 0, 1e-6, 1e-6)
flyc.compile(fn, *args)
print("compiled", src, out)
