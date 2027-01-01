"""situ_and_mul_gfx1250 (aiter.ops.flydsl) against torch.compile of the FP32 formula, every output bit (NaN as NaN), for the [gate | up] and
the [gate 16, up 16]-interleaved layouts, eagerly and in a CUDA graph replayed with new inputs; --exhaustive: all 2^32 (gate, up)
BF16 bit pairs; then the time of both per M (CUDA events, no profiler) in a markdown table.
"""

import argparse

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.situ_and_mul_gfx1250 import situ_and_mul_gfx1250
from aiter.test_common import run_perftest

D = 1536
M_LIST = (1, 7, 64, 256, 1024, 4096, 8192)


def situ_ref(x):
    d = x.shape[-1] // 2
    gate = x[..., :d].float()
    up = x[..., d:].float()
    gate = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
    up = 25.0 * torch.tanh(up / 25.0)
    return (gate * up).to(x.dtype)


ref_compiled = torch.compile(situ_ref)


def interleave(x):
    # [gate | up] -> [gate 16, up 16] blocks
    m = x.shape[0]
    return x.view(m, 2, -1, 16).transpose(1, 2).reshape(m, -1).contiguous()


def differing(a, b):
    # NaN outputs only need to be NaN: torch.compile's static and dynamic-shape kernels already differ in the NaN payload
    same = (a.view(torch.int16) == b.view(torch.int16)) | (a.isnan() & b.isnan())
    return int((~same).sum())


def check(M, dev, d=D):
    x = (torch.randn(M, 2 * d, device=dev) * 2.0).to(torch.bfloat16)
    ref = ref_compiled(x)
    ok = True
    for il in (False, True):
        out = situ_and_mul_gfx1250(interleave(x) if il else x, interleaved=il)
        torch.cuda.synchronize()
        n = differing(out, ref)
        print(
            f"M {M} d {d} interleaved={il}: {n} of {out.numel()} values differ",
            flush=True,
        )
        ok &= n == 0
    return ok


def check_graph(M, dev, replays=3):
    x = (torch.randn(M, 2 * D, device=dev) * 2.0).to(torch.bfloat16)
    out = torch.empty(M, D, dtype=torch.bfloat16, device=dev)
    situ_and_mul_gfx1250(x, out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        situ_and_mul_gfx1250(x, out)
    ok = True
    for i in range(replays):
        x.copy_((torch.randn(M, 2 * D, device=dev) * (1.0 + i)).to(torch.bfloat16))
        g.replay()
        n = differing(out, ref_compiled(x))
        print(f"M {M} graph replay {i}: {n} of {out.numel()} values differ", flush=True)
        ok &= n == 0
    del g
    return ok


def check_exhaustive(dev, rows=8192):
    # every (gate, up) pair once: pair k = (gate bits k >> 16, up bits k & 0xffff)
    per = rows * D
    idx = torch.arange(per, device=dev, dtype=torch.int64)
    x = torch.empty(rows, 2 * D, dtype=torch.bfloat16, device=dev)
    xi = x.view(torch.int16)
    bad = 0
    for c in range(-(-(1 << 32) // per)):
        k = (idx + c * per) & 0xFFFFFFFF
        xi[:, :D] = (k >> 16).view(rows, D).to(torch.int16)
        xi[:, D:] = (k & 0xFFFF).view(rows, D).to(torch.int16)
        ref = ref_compiled(x)
        bad += differing(situ_and_mul_gfx1250(x), ref)
        bad += differing(situ_and_mul_gfx1250(interleave(x), interleaved=True), ref)
    print(
        f"all 2^32 (gate, up) pairs, both layouts: {bad} differing values", flush=True
    )
    return bad == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", type=int, nargs="*", default=list(M_LIST))
    p.add_argument(
        "--exhaustive", action="store_true", help="all 2^32 (gate, up) pairs"
    )
    a = p.parse_args()
    if get_gfx_runtime() != "gfx1250":
        print("situ_and_mul_gfx1250 needs gfx1250: skipped")
        return
    dev = torch.device("cuda")
    ok = True
    for M in a.m:
        ok &= check(M, dev)
    ok &= check(64, dev, d=256)
    ok &= check_graph(1024, dev)
    if a.exhaustive:
        ok &= check_exhaustive(dev)
    rows = []
    for M in a.m:
        x = (torch.randn(M, 2 * D, device=dev) * 2.0).to(torch.bfloat16)
        _, t_ref = run_perftest(ref_compiled, x, use_cuda_event=True)
        _, t_fly = run_perftest(situ_and_mul_gfx1250, x, use_cuda_event=True)
        rows.append((M, t_ref, t_fly))
    print(
        "| M | torch.compile us | situ_and_mul_gfx1250 us |\n|---|---|---|", flush=True
    )
    for M, t_ref, t_fly in rows:
        print(f"| {M} | {t_ref:.2f} | {t_fly:.2f} |", flush=True)
    print("ALL OK" if ok else "FAILURES", flush=True)
    assert ok


if __name__ == "__main__":
    main()
