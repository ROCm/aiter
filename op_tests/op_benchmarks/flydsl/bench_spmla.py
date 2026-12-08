"""Benchmark: fp8 sparse-MLA prefill for Mistral-Large-4 TP4 (SILOTIGER-1907) on real server dumps.

Times every arm on the server's exact inputs (q_nope a head-major view, q_rope a separate buffer, raw fp8 576-byte KV
rows, a padded [T, 2048] slot table with -1 padding) and checks each arm against an fp32 reference.

The gated mode flushes L2 and MALL before every call (the default). --no-flush times back to back.

Arms (all on the same inputs and the same KV pool):
  triton              SGLang triton_sparse_mla_fwd exactly as dsa_backend.forward_extend calls it (the baseline)
  pr                  SGLang PR #55327's aiter_sparse_mla_prefill as is (index compaction + q join + AITER Gluon)
  aiter_kernel        AITER's gfx950 fp8 Gluon kernel only (compaction, joined q and out built outside the timing)
  aiter_kernel_lazy0  the same with LAZY_LOG2=0 (exact running max, P scaled by 448)
  triton_xcd          E2: Triton with rows permuted so XCD x runs a contiguous block of rows (kernel time only)
  aiter_kernel_xcd    E2: the same permutation for the AITER kernel
  flydsl              aiter.ops.flydsl.sparse_mla_fp8_mistral (the public wrapper), if importable
  NAME=PATH           any file defining sparse_mla_fp8_prefill_flydsl(q_nope, q_rope, kv, indices, sm_scale, out=None)

Run with the AITER checkout first on PYTHONPATH (the SGLang image puts its own AITER first):

  gpuq -n 1 python op_tests/op_benchmarks/flydsl/bench_spmla.py                        # 4 default dumps, flushed
  gpuq -n 1 python op_tests/op_benchmarks/flydsl/bench_spmla.py --all --ref-rows 0
  gpuq -n 1 python op_tests/op_benchmarks/flydsl/bench_spmla.py --rows 4096 --arms triton flydsl base=/x/base.py
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

DUMP_DIR = os.environ.get("SPMLA_DUMP_DIR", "/shareddata/mistral_dump/dumps/sparse_mla")
PR_MODULE = os.environ.get(
    "SPMLA_PR_MODULE", "/data/work/mistral/sparse_mla/aiter_sparse_mla_prefill_pr55327.py"
)
DEFAULT_DUMPS = [
    "rank0_layer01_call0.pt",  # first chunk of a request: -1 tail in the first 2047 rows
    "rank0_layer36_call2.pt",  # full 2048-key rows deep in the context
    "rank0_layer71_call3.pt",  # two-request batch, accuracy-sensitive layer
    "rank0_layer71_call12.pt",  # last chunk of a 60k prompt, the worst AITER error
]
BUILTIN = ["triton", "pr", "aiter_kernel", "aiter_kernel_lazy0", "triton_xcd", "aiter_kernel_xcd", "flydsl"]
DEFAULT_ARMS = ["triton", "pr", "aiter_kernel", "aiter_kernel_lazy0", "flydsl"]
D_V, D_ROPE = 512, 64
N_XCD = 8
# Section 0 gates of the plan (SILOTIGER-1907)
GATE_SUM, GATE_EACH = 1.40, 1.35
GATE_ERR, GATE_COS, GATE_GAIN = 1.05, 1e-4, 3e-3


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(f"spmla_arm_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- inputs
def load_case(path, rows, dev):
    d = torch.load(path, map_location="cpu", weights_only=False)
    q_nope, q_rope = d["q_nope"].to(dev), d["q_rope"].to(dev)  # .to() keeps the head-major strides
    assert q_nope.stride() == d["q_nope"].stride(), "q_nope layout changed on copy"
    kv_rows = d["kv_rows"].to(dev)
    # the original pool size, rows at their original slots: the same addresses as the server
    kv = torch.zeros(d["kv_pool_shape"][0], kv_rows.shape[-1], dtype=kv_rows.dtype, device=dev)
    kv[d["kv_unique_slots"].to(dev)] = kv_rows
    kv = kv.view(d["kv_pool_shape"])
    del kv_rows
    idx = d["indices_physical"].to(dev).to(torch.int32).contiguous()
    if rows:
        q_nope, q_rope, idx = q_nope[:rows], q_rope[:rows], idx[:rows].contiguous()
    meta = {k: d.get(k) for k in ("layer_id", "call", "sm_scale", "d_v", "max_topk_length",
                                  "extend_seq_lens", "extend_prefix_lens")}
    return q_nope, q_rope, kv, idx, meta


def xcd_perm(n, dev):
    """perm[p] = the row WG p runs, so WG p (on XCD p % 8) gets a contiguous row block per XCD."""
    per = -(-n // N_XCD)
    p = torch.arange(n, device=dev)
    perm = (p % N_XCD) * per + p // N_XCD
    # rows past n (when n % 8 != 0) fall back to the leftovers, in order
    bad = perm >= n
    if bad.any():
        used = torch.zeros(n, dtype=torch.bool, device=dev)
        used[perm[~bad]] = True
        perm[bad] = torch.nonzero(~used).flatten()
    return perm


def permute_rows(x, perm):
    """x[perm] on dim 0, keeping x's stride order (the head-major q_nope view stays head-major)."""
    order = sorted(range(x.dim()), key=lambda i: -x.stride(i))
    y = x.permute(*order).index_select(order.index(0), perm).contiguous()
    inv = [order.index(i) for i in range(x.dim())]
    return y.permute(*inv)


def pr_compact(indices, get_valid_kv_indices):
    rows, topk = indices.shape
    kv_indptr = torch.zeros(rows + 1, dtype=torch.int32, device=indices.device)
    torch.cumsum((indices != -1).sum(dim=1, dtype=torch.int32), dim=0, dtype=torch.int32, out=kv_indptr[1:])
    kv_indices = torch.empty(rows * topk, dtype=torch.int32, device=indices.device)
    get_valid_kv_indices(indices, kv_indptr, kv_indices, rows)
    return kv_indptr, kv_indices


class LazyOverride:
    """Launches AITER's _sparse_mla_fp8 Gluon kernel with LAZY_LOG2 replaced (in-process; AITER not edited)."""

    def __init__(self, kernel, lazy):
        self.kernel, self.lazy = kernel, lazy

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*a, **k):
            k["LAZY_LOG2"] = self.lazy
            return launch(*a, **k)
        return run


# ----------------------------------------------------------------------------- arms
def make_arms(names, files, q_nope, q_rope, kv, idx, meta):
    sm_scale, d_v, mtl = meta["sm_scale"], meta["d_v"], meta["max_topk_length"]
    dev = q_nope.device
    fns, post = {}, {}  # post[name]: maps the arm's output back to row order
    need_aiter = {"pr", "aiter_kernel", "aiter_kernel_lazy0", "aiter_kernel_xcd"} & set(names)
    if "triton" in names or "triton_xcd" in names or need_aiter:
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

        def triton_on(qn, qr, ix):
            return lambda: triton_sparse_mla_fwd(q_nope=qn, q_rope=qr, kv=kv, indices=ix.unsqueeze(1),
                                                 sm_scale=sm_scale, d_v=d_v, topk_length=None,
                                                 max_topk_length=mtl).squeeze(0)
        fns["triton"] = triton_on(q_nope, q_rope, idx)
    if "triton_xcd" in names or "aiter_kernel_xcd" in names:
        perm = xcd_perm(idx.shape[0], dev)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=dev)
        pq_n, pq_r, p_idx = permute_rows(q_nope, perm), permute_rows(q_rope, perm), idx[perm].contiguous()
        fns["triton_xcd"] = triton_on(pq_n, pq_r, p_idx)
        post["triton_xcd"] = post["aiter_kernel_xcd"] = lambda o: o[inv]
    if need_aiter:
        import aiter.ops.triton.attention.sparse_mla as asm
        from sglang.kernels.ops.attention.dsa.triton_kernel import get_valid_kv_indices

        unit = torch.ones(1, dtype=torch.float32, device=dev)
        kv2d = kv.reshape(-1, kv.shape[-1])

        def aiter_on(qn, qr, ix, lazy=None):
            indptr, kvi = pr_compact(ix, get_valid_kv_indices)
            qj = torch.cat([qn, qr], dim=-1).contiguous()
            out = torch.empty(qj.shape[0], qj.shape[1], D_V, dtype=torch.bfloat16, device=dev)

            def run():
                real = asm._sparse_mla_fp8
                if lazy is not None:
                    asm._sparse_mla_fp8 = LazyOverride(real, lazy)
                try:
                    asm.sparse_mla_fwd(qj, kv2d, indptr, kvi, sm_scale, kv_scale=unit, q_scale=None,
                                       kv_lora_rank=D_V, qk_rope_head_dim=D_ROPE, has_invalid=False,
                                       dot_precision="fp8", out=out)
                finally:
                    asm._sparse_mla_fp8 = real
                return out
            return run
        if "pr" in names:
            pr = _load_file("pr", PR_MODULE)
            fns["pr"] = lambda: pr.aiter_sparse_mla_prefill(q_nope, q_rope, kv, idx, sm_scale)
        if "aiter_kernel" in names:
            fns["aiter_kernel"] = aiter_on(q_nope, q_rope, idx)
        if "aiter_kernel_lazy0" in names:
            fns["aiter_kernel_lazy0"] = aiter_on(q_nope, q_rope, idx, lazy=0)
        if "aiter_kernel_xcd" in names:
            fns["aiter_kernel_xcd"] = aiter_on(pq_n, pq_r, p_idx)
    mods = dict(files)
    if "flydsl" in names:
        try:
            import aiter.ops.flydsl.sparse_mla_fp8_mistral as m
            mods["flydsl"] = m
        except ImportError as e:
            print(f"   flydsl arm skipped: {e}")
    for name, m in mods.items():
        if isinstance(m, str):
            m = _load_file(name, m)
        f = m.sparse_mla_fp8_prefill_flydsl
        # the server passes page_table_1 as [T, 1, topk]
        fns[name] = (lambda f: lambda: f(q_nope, q_rope, kv, idx.unsqueeze(1), sm_scale))(f)
    order = [n for n in names if n in fns] + [n for n in mods if n not in names]
    return {n: fns[n] for n in dict.fromkeys(order)}, post


# ----------------------------------------------------------------------------- checks
@torch.no_grad()
def reference(q_nope, q_rope, kv2d, idx, rows, sm_scale):
    """fp32 torch sparse MLA on the fp8 KV values."""
    outs = []
    for r in rows.tolist():
        sel = idx[r]
        sel = sel[sel >= 0].long()
        if sel.numel() == 0:
            outs.append(torch.zeros(q_nope.shape[1], D_V, device=q_nope.device))
            continue
        k = kv2d[sel].float()
        s = q_nope[r].float() @ k[:, :D_V].T + q_rope[r].float() @ k[:, D_V:].T
        outs.append(torch.softmax(s * sm_scale, dim=-1) @ k[:, :D_V])
    return torch.stack(outs)


def err_stats(out, ref):
    o, r = out.float().flatten(), ref.float().flatten()
    return {
        "rel_l2": ((o - r).norm() / r.norm().clamp_min(1e-30)).item(),
        "max_abs": (o - r).abs().max().item(),
        "cos": torch.nn.functional.cosine_similarity(o, r, dim=0).item(),
        "gain": (torch.dot(o, r) / torch.dot(r, r).clamp_min(1e-30)).item(),
    }


def acc_gate(s, t):
    """Section 0 accuracy gate of one arm's stats s against Triton's t on the same rows: rel L2 within 1.05x Triton's,
    cosine at most 1e-4 below, and gain <o,r>/<r,r> within 0.003 of Triton's gain. The gain bar is relative: on
    layer 1's flat rows fp8 attention shrinks the output by up to 0.6 %, Triton's included (all 16384 rows of the 39
    dumps: Triton's gain 0.9940-0.9997, three dumps outside 1 +/- 0.003)."""
    return (s["rel_l2"] <= GATE_ERR * t["rel_l2"] and s["cos"] >= t["cos"] - GATE_COS
            and abs(s["gain"] - t["gain"]) <= GATE_GAIN)


# ----------------------------------------------------------------------------- timing
def flush_caches(flush_buf, mode):
    """write: zero 512 MiB (leaves dirty lines draining); read: read 1 GiB, as attlas's ruler does."""
    if mode == "read":
        flush_buf.view(torch.int32).sum(dtype=torch.int64)
    else:
        flush_buf.zero_()


def run_timing(fns, iters, warmup, rounds, flush_buf, flush_mode="write"):
    for fn in fns.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    times = {n: [] for n in fns}
    for _ in range(rounds):
        for n, fn in fns.items():
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(iters)]
            for s, e in ev:
                if flush_buf is not None:
                    flush_caches(flush_buf, flush_mode)  # evicts L2 (4 MiB per XCD) and MALL (256 MiB)
                s.record()
                fn()
                e.record()
            torch.cuda.synchronize()
            times[n] += [s.elapsed_time(e) for s, e in ev]
    return {n: summarize(t) for n, t in times.items()}


def summarize(ts):
    ts = sorted(ts)
    return {"median_ms": ts[len(ts) // 2], "min_ms": ts[0],
            "p90_ms": ts[min(len(ts) - 1, math.ceil(0.9 * len(ts)) - 1)], "n": len(ts)}


def git_sha(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "?"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", nargs="+", help="dump files or globs (default: the 4 representative dumps)")
    ap.add_argument("--all", action="store_true", help=f"every dump in {DUMP_DIR}")
    ap.add_argument("--rows", type=int, default=0, help="use only the first N rows (a shorter chunk)")
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS,
                    help=f"built-in arms {BUILTIN} or NAME=PATH kernel files")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-flush", action="store_true", help="time back to back (not gated)")
    ap.add_argument("--flush-mode", choices=["write", "read"], default="write",
                    help="write: zero 512 MiB before each call; read: read 1 GiB before each call (attlas ruler)")
    ap.add_argument("--ref-rows", type=int, default=512, help="rows checked against fp32 (0 = skip)")
    ap.add_argument("--out", default=None, help="JSONL results (default: ./bench_spmla_<time>.jsonl)")
    a = ap.parse_args()

    if a.all:
        paths = sorted(glob.glob(f"{DUMP_DIR}/*.pt"))
    else:
        paths = []
        for p in a.dumps or DEFAULT_DUMPS:
            p = p if os.path.isabs(p) or os.path.exists(p) else f"{DUMP_DIR}/{p}"
            paths += sorted(glob.glob(p)) or [p]
    names, files = [], {}
    for x in a.arms:
        if "=" in x:
            n, p = x.split("=", 1)
            files[n] = os.path.abspath(p)
        else:
            assert x in BUILTIN, f"unknown arm {x}"
            names.append(x)
    names = list(dict.fromkeys(["triton"] + names))  # Triton is the baseline
    flush = not a.no_flush

    import aiter
    dev = torch.device("cuda")
    aiter_root = str(Path(aiter.__file__).resolve().parents[1])
    import flydsl
    env = {"gpu": torch.cuda.get_device_name(dev), "cus": torch.cuda.get_device_properties(dev).multi_processor_count,
           "torch": torch.__version__, "flydsl": flydsl.__version__,
           "aiter": f"{aiter_root} @ {git_sha(aiter_root)}", "host": os.uname().nodename,
           # which physical card: cards differ by a few percent, so compare only runs on the same one
           "card": f"{getattr(torch.cuda.get_device_properties(dev), 'pci_bus_id', '?')} "
                   f"uuid {str(getattr(torch.cuda.get_device_properties(dev), 'uuid', '?'))[:8]} "
                   f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES', '-')}"}
    print("\n".join(f"{k:>7}: {v}" for k, v in env.items()))
    print(f"   rows: {a.rows or 'all'}  iters x rounds: {a.iters} x {a.rounds}  "
          f"{f'L2+MALL flushed ({a.flush_mode}) before every call (gated)' if flush else 'back to back (not gated)'}\n")

    flush_buf = torch.empty((1 << 30) if a.flush_mode == "read" else (512 << 20), dtype=torch.uint8,
                            device=dev) if flush else None
    out_path = a.out or f"bench_spmla_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    summary = []
    with open(out_path, "w") as fout:
        fout.write(json.dumps({"env": env, "args": vars(a)}) + "\n")
        for path in paths:
            name = Path(path).stem
            q_nope, q_rope, kv, idx, meta = load_case(path, a.rows, dev)
            n, topk = idx.shape
            valid = (idx >= 0).sum(1).float()
            print(f"== {name}: rows={n} H={q_nope.shape[1]} topk={topk} prefix={meta['extend_prefix_lens']} "
                  f"extend={meta['extend_seq_lens']} -1 fraction {1 - valid.sum().item() / idx.numel():.2%}")
            fns, post = make_arms(names, files, q_nope, q_rope, kv, idx, meta)
            rec = {"dump": name, "rows": n, "valid_mean": valid.mean().item(), "meta": meta}
            outs = {}
            for k, f in fns.items():
                o = f()
                outs[k] = (post[k](o) if k in post else o).clone()
            torch.cuda.synchronize()
            if a.ref_rows:
                sel = torch.randperm(n, generator=torch.Generator().manual_seed(1))[: a.ref_rows].to(dev)
                ref = reference(q_nope, q_rope, kv.reshape(kv.shape[0], -1), idx, sel, meta["sm_scale"])
                rec["vs_ref"] = {k: err_stats(o[sel], ref) for k, o in outs.items()}
                t = rec["vs_ref"]["triton"]
                for k, s in rec["vs_ref"].items():
                    s["err_vs_triton"] = s["rel_l2"] / t["rel_l2"]
                    s["acc_gate"] = acc_gate(s, t) if k != "triton" else None
                    print(f"   {k:<20} relL2 {s['rel_l2']:.4e} ({s['err_vs_triton']:.3f}x triton) cos {s['cos']:.6f} "
                          f"gain {s['gain']:.4f} maxabs {s['max_abs']:.3f}"
                          + ("" if s["acc_gate"] is None else f"  acc {'PASS' if s['acc_gate'] else 'FAIL'}"))
            rec["vs_triton_all_rows"] = {k: err_stats(o, outs["triton"]) for k, o in outs.items() if k != "triton"}
            del outs
            t = run_timing(fns, a.iters, a.warmup, a.rounds, flush_buf, a.flush_mode)
            rec["timing"] = t
            base = t["triton"]["median_ms"]
            print(f"   {'arm':<20}{'median':>9}{'min':>9}{'p90':>9}  {'vs triton':>10}")
            for k, s in t.items():
                print(f"   {k:<20}{s['median_ms']:9.3f}{s['min_ms']:9.3f}{s['p90_ms']:9.3f}  "
                      f"{base / s['median_ms']:9.3f}x")
            print(flush=True)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            summary.append(rec)
            del fns, q_nope, q_rope, kv, idx
            torch.cuda.empty_cache()

    print(f"== summary ({'flushed, gated' if flush else 'back to back'}; median ms; speedup = triton / arm)")
    cols = list(summary[0]["timing"])
    w = {c: max(9, len(c) + 2) for c in cols}
    print(f"   {'dump':<24}" + "".join(f"{c:>{w[c]}}" for c in cols))
    for r in summary:
        print(f"   {r['dump']:<24}" + "".join(f"{r['timing'][c]['median_ms']:{w[c]}.3f}" for c in cols))
    tri = sum(r["timing"]["triton"]["median_ms"] for r in summary)
    for c in cols:
        tot = sum(r["timing"][c]["median_ms"] for r in summary)
        each = min(r["timing"]["triton"]["median_ms"] / r["timing"][c]["median_ms"] for r in summary)
        line = f"   total {c:<20} {tot:8.3f} ms"
        if c != "triton":
            line += f"  {tri / tot:.3f}x (worst dump {each:.3f}x)"
            if flush:
                line += f"  speed {'PASS' if tri / tot >= GATE_SUM and each >= GATE_EACH else 'FAIL'}"
            if a.ref_rows:
                ok = all(r["vs_ref"][c]["acc_gate"] for r in summary)
                line += f"  accuracy {'PASS' if ok else 'FAIL'}"
        print(line)
    print(f"\nresults: {out_path}")


if __name__ == "__main__":
    main()
