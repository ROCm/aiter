"""X-only single-device BF16 front probe. Kernel benchmarks use fresh audited ELF.

Run dry via ./cpu.sh python research/front/bench.py dry.
The GPU path needs the GPU lock.
"""
import argparse
import fcntl
import json
import os
# The parent profiler is already loaded into the interpreter. Its environment
# must not inject a second session into llvm-objdump and llvm-readelf.
if os.getenv("FRONT_PROFILED") in ("att", "dispatch"):
    os.environ.pop("LD_PRELOAD", None)
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

from check_front import CONFIG, PAGE, K_TILE, PANEL, pack_indices, panel_masks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = json.loads(CONFIG.read_text())["1536,896,3584,7168"]
K, GUARD, PASSES = 7168, 256, 7


def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def tile_for(m, n):
    check(1 <= m <= 512, "outside CPU-audited probe coverage")
    tm, tn, cm, cn = next(r[1:] for r in CFG if m <= r[0])
    groups = -(-n // (tn * cn)) * cm * cn
    check(tm * cm >= m and 0 < groups <= 256, "requires single round and one row of clusters")
    check(cm in (1, 2, 4) and cn in (1, 2, 4), "multicast size")
    check(tn in (64, 128) and n % 128 == 0, "unsupported panel")
    check(n * K * 2 <= 63 * PAGE and K // K_TILE <= 64, "phase mask overflow")
    return (tm, tn, cm, cn), groups


def vote_phases(samples, pages):
    """Use measured fast grains on each side to identify the home of grain 0."""
    ids = samples[:, -8:]
    check((np.sort(ids) == np.arange(8)).all(), "unexpected XCC IDs in page probe")
    ticks = samples[:, :-8].reshape(-1, 8, pages, 16)
    check((ticks > 0).all(), "missing latency samples")
    g = np.arange(16)
    parity = (g ^ (g >> 3)) & 1
    diff = np.median(ticks[..., parity == 1], 3) - np.median(ticks[..., parity == 0], 3)
    votes = (ids[:, :, None] >> 2) ^ (diff < 0)
    n = (diff != 0).sum((0, 1))
    ones = (votes * (diff != 0)).sum((0, 1))
    best = np.maximum(ones, n - ones) / (diff.shape[0] * diff.shape[1])
    return (ones * 2 > n).astype(np.int64), float(best.min()), float(best.mean())


def infer_rotation(ids, cs):
    check((ids >= 0).all() and (ids < 8).all(), "bad XCC ids")
    domains = (ids.reshape(-1, ids.shape[1] // cs, cs) >> 2)
    cq = np.arange(domains.shape[1])
    scores = [float((domains == (((cq + rot) & 7) >> 2)[None, :, None]).mean()) for rot in range(8)]
    return int(np.argmax(scores)), max(scores)


def encoded_words(n, mask):
    """Mirror the scalar shift/mask sequence of the FlyDSL placement."""
    pat = sum((((q >> 2) ^ (q >> 5)) & 1) << q for q in range(64))
    stages, width = K // K_TILE, n // PANEL
    full = (1 << 64) - 1
    for p in range(width):
        q = (p % (width // 2)) * stages
        sh = q & 63
        phase = mask >> (q >> 6)
        lo = (pat ^ (-(phase & 1))) & full
        hi = (pat ^ (-((phase >> 1) & 1))) & full
        word = (lo >> sh) | ((hi << (64 - sh)) & full if sh else 0)
        yield (word ^ (-int(p >= width // 2))) & ((1 << stages) - 1)


def pack(w_cpu, phases):
    n, k = w_cpu.shape
    check(k == K and w_cpu.dtype == torch.bfloat16 and w_cpu.is_contiguous(), "weight type")
    check(phases.shape == (-(-(2 * n * k) // PAGE),) and np.isin(phases, [0, 1]).all(), "phase shape")
    mask = sum(int(v) << i for i, v in enumerate(phases))
    dest = pack_indices(n, k, phases)
    check(panel_masks(dest) == list(encoded_words(n, mask)), "host/device address mismatch")
    raw = w_cpu.view(torch.int16).numpy()
    out = np.empty((dest.size, PANEL, K_TILE), dtype=np.int16)
    src = raw.reshape(n // PANEL, PANEL, k // K_TILE, K_TILE).swapaxes(1, 2)
    out[dest] = src
    check(np.array_equal(out[dest], src), "packing mismatch")
    return torch.from_numpy(out).view(torch.uint8).flatten(), mask


class Outputs:
    def __init__(self, slots, m, d, device):
        self.regions = []
        start = GUARD
        for width, size in ((d, 2), (896, 4), (3584, 2)):
            stop = start + m * width * size
            self.regions.append(slice(start, stop))
            start = stop + GUARD
        self.bytes = torch.full((slots, start), 0xA5, dtype=torch.uint8, device=device)

    def pointers(self, i):
        return [self.bytes[i, sl].data_ptr() for sl in self.regions]

    def poison(self):
        inverted = self.bytes.clone()
        for sl in self.regions:
            inverted[:, sl].bitwise_not_()
        return inverted

    def guards(self):
        for offset in (0, *(r.stop for r in self.regions)):
            part = self.bytes[:, offset : offset + GUARD]
            check(bool((part == 0xA5).all().item()), "out-of-bounds output store")


def dry(tp):
    rng = np.random.default_rng(1796)
    for tp in (tp,):
        d = 6144 // tp
        n = 2 * d + 4480
        pages = -(-n * K * 2 // PAGE)
        for m in range(1, 513):
            tile, groups = tile_for(m, n)
            cs = tile[2] * tile[3]
            phi = m % 8
            ids = (np.arange(groups) // cs + phi) % 8
            check(infer_rotation(ids[None], cs) == (phi, 1.0), "rotation")
        phases = rng.integers(0, 2, pages)
        ids = np.vstack([np.roll(np.arange(8), k) for k in range(6)])
        g = np.arange(16)
        home = phases[:, None] ^ ((g ^ (g >> 3)) & 1)
        ticks = np.where(home[None, None] == (ids[..., None, None] >> 2), 30, 42)
        samples = np.concatenate([ticks.reshape(6, -1), ids], axis=1)
        observed, low, avg = vote_phases(samples, pages)
        check(low == avg == 1.0 and np.array_equal(observed, phases), "page vote")
        w = torch.from_numpy(rng.integers(-32768, 32768, (n, K), dtype=np.int16)).view(torch.bfloat16)
        for ph in (phases, phases * 0, phases * 0 + 1):
            packed, mask = pack(w, ph)
            check(packed.numel() == n * K * 2, "short pack")
        out = Outputs(3, 137, d, "cpu")
        check(all(ptr % 16 == 0 for ptr in out.pointers(1)), "misaligned output")
        out.bytes.copy_(out.poison())
        out.guards()
        print("dry ok", tp, n, pages, "all M 1..512, byte pack, mask, votes, guards")


def gpu_guard():
    check(os.getenv("ROCR_VISIBLE_DEVICES") == "0" and os.getenv("HIP_VISIBLE_DEVICES") == "0", "GPU0 only")
    check(os.getenv("TRITON_HIP_USE_EXPERT_SCHEDULING") == "0", "unsafe compiler setting")
    check(not any((ROOT / f).exists() for f in ("HALT", "../HALT", "locks/hold0")), "held")
    with (ROOT / "locks/gpu0").open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("GPU lock required")
    check(torch.cuda.device_count() == 1, "single GPU required")
    props = torch.cuda.get_device_properties(0)
    check(props.gcnArchName.startswith("gfx1250") and props.multi_processor_count == 256, "wrong target")


def calibrate(probe, buf, stream):
    pages = buf.numel() // PAGE
    check(buf.data_ptr() % PAGE == 0 and buf.numel() == pages * PAGE, "probe extent")
    buf.fill_(17)
    # Flush dirty cache lines out of the probe allocation before timing reads.
    cold = torch.full((1 << 27,), 1, dtype=torch.int32, device="cuda")
    cold.sum(dtype=torch.int64).item()
    out = torch.full((PASSES, pages * 128 + 8), -1, dtype=torch.int32, device="cuda")
    for line in range(PASSES):
        probe(buf.data_ptr(), out[line].data_ptr(), pages, line, stream)
    phases, low, avg = vote_phases(out.cpu().numpy()[1:], pages)
    print("phase probe", pages, "pages", "min/mean agreement", low, avg)
    return phases, low >= 0.9


def clock_test(graph, repeat, slots):
    first, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(repeat):
        graph.replay()
    end.record()
    end.synchronize()
    return first.elapsed_time(end) * 1e3 / (repeat * slots)


def run(a):
    gpu_guard()
    import gate
    d = 6144 // a.tp
    n = 2 * d + 4480
    pages = -(-n * K * 2 // PAGE)
    check((a.slots - 1) * n * K * 2 >= 512 << 20, "not enough intervening cold bytes")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode():
        fx_stream = gate.fx.Stream(stream.cuda_stream)
        path = HERE / "runtime" / str(os.getpid())
        layouts = {m: tile_for(m, n) for m in a.rows}
        unique = sorted(set(t for t, _ in layouts.values()))
        variants = ("control", "single", "placed") if a.locality else ("control", "single")
        if a.clean:
            variants = ("control",)
        functions = {(tile, mode): gate.front(a.tp, tile, mode, path)
                     for tile in unique for mode in variants}
        if a.clean:
            import clean
            for name in a.clean:
                mod = clean.load_source(name)
                for tile in unique:
                    functions[tile, name] = clean.compile_one(mod, name, tile, out=path / "clean")
        if a.schedule:
            import schedule
            for name in a.schedule:
                mod = schedule.generate(name, write=False)
                for tile in unique:
                    functions[tile, name] = schedule.compile_one(mod, name, a.tp, tile, path)
        plain = torch.empty((a.slots, n, K), dtype=torch.bfloat16, device="cuda")
        if a.locality:
            probe = gate.calibration(path)
            maps = {cs: gate.cluster_map(cs, path) for cs in {t[2] * t[3] for t in unique}}
            backing = torch.empty((a.slots * pages + 1) * PAGE, dtype=torch.uint8, device="cuda")
            off = (-backing.data_ptr()) % PAGE
            aligned = backing.narrow(0, off, a.slots * pages * PAGE)
            phases, reliable = calibrate(probe, aligned, fx_stream)
            placed = aligned.view(a.slots, pages * PAGE)
            masks = []
        gen = torch.Generator(device="cpu").manual_seed(a.seed)
        for j in range(a.slots):
            w = (torch.randn((n, K), generator=gen) * 0.012).to(torch.bfloat16)
            plain[j].copy_(w)
            if a.locality:
                blob, mask = pack(w, phases[j * pages : (j + 1) * pages])
                placed[j, :blob.numel()].copy_(blob)
                masks.append(mask)
        print("synthetic BF16", "slots", a.slots, "intervening MiB", (a.slots-1)*n*K*2/(1<<20))

        def rotation(tile, groups):
            cs = tile[2] * tile[3]
            xcc = torch.full((PASSES, groups), -1, device="cuda", dtype=torch.int32)
            for row in xcc:
                maps[cs](row.data_ptr(), groups, fx_stream)
            return infer_rotation(xcc.cpu().numpy()[1:], cs)

        for m, (tile, groups) in layouts.items():
            arms = dict.fromkeys(("control", *a.clean) if a.clean else ("control", "single"), 0)
            arms.update({name: 0 for name in a.schedule})
            if a.locality:
                rot, confidence = rotation(tile, groups)
                print("cluster rotation", rot, "agreement", confidence)
                if reliable and confidence == 1.0:
                    arms.update(predicted_near=rot, predicted_far=rot ^ 4)
                else:
                    print("uncertain placement, rotations only")
                    arms.update(rotation_a=rot, rotation_b=rot ^ 4)
            x = torch.randn((a.slots, m, K), generator=gen).to(torch.bfloat16).to("cuda")
            out = {arm: Outputs(a.slots, m, d, "cuda") for arm in arms}

            def launch(arm):
                mode = arm if (tile, arm) in functions else "placed"
                for j in range(a.slots):
                    w = placed[j] if mode == "placed" else plain[j]
                    ptrs = [x[j].data_ptr(), w.data_ptr(), *out[arm].pointers(j)]
                    check(all(p % 16 == 0 for p in ptrs), "unaligned pointer")
                    args = [gate.flyc.from_c_void_p(t, p) for t, p in zip(gate.DTYPES, ptrs)]
                    if mode == "control" or mode in a.clean:
                        functions[tile, mode](*args, m, groups, fx_stream)
                    else:
                        mask = masks[j] if mode == "placed" else 0
                        functions[tile, mode](*args, m, groups, arms[arm], mask, fx_stream)

            print("START", m, tile, groups, list(arms), flush=True)
            graphs = {}
            for arm in arms:
                launch(arm)
                stream.synchronize()
                out[arm].guards()
                graphs[arm] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[arm], stream=stream):
                    launch(arm)
            ref = out["control"].bytes.clone()
            poison = out["control"].poison()
            for step in range(a.verify):
                for arm in arms:
                    out[arm].bytes.copy_(poison)
                    graphs[arm].replay()
                    if not torch.equal(out[arm].bytes, ref):
                        out[arm].guards()
                        wrong = (out[arm].bytes != ref).nonzero()[0].cpu().tolist()
                        raise RuntimeError(f"m={m} arm={arm} replay={step} byte mismatch {wrong}")
            print("BITS", m, "replays", a.verify, "per arm", "per slot", flush=True)
            for arm in arms:
                graphs[arm].replay()
            stream.synchronize()
            samples = {arm: [] for arm in arms}
            for _ in range(a.rounds):
                for order in (tuple(arms), tuple(reversed(arms))):
                    for arm in order:
                        samples[arm].append(clock_test(graphs[arm], a.repeat, a.slots))
                        check(torch.equal(out[arm].bytes, ref), "post-timing mismatch")
            for arm in arms:
                out[arm].guards()
            # Equal dispatch counts per timed window. Only graph boundary frequency changes.
            if a.replay_check:
                for arm in arms:
                    large = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(large, stream=stream):
                        for _ in range(8):
                            launch(arm)
                    out[arm].bytes.copy_(poison)
                    large.replay()
                    check(torch.equal(out[arm].bytes, ref), "large graph mismatch")
                    windows = [(graphs[arm], a.repeat, a.slots), (large, a.repeat // 8, 8 * a.slots)]
                    by_size = {size: [] for _, _, size in windows}
                    for _ in range(a.rounds):
                        for order in (windows, windows[::-1]):
                            for graph, repeat, size in order:
                                by_size[size].append(clock_test(graph, repeat, size))
                                check(torch.equal(out[arm].bytes, ref), "replay check mismatch")
                    print("REPLAY", json.dumps({"arm": arm, "rows": m, "tp": a.tp,
                        "dispatches": a.repeat * a.slots, "samples_us": by_size,
                        "median_us": {k: statistics.median(v) for k, v in by_size.items()}}), flush=True)
                    del windows, graph, order, large
            stable = None
            if a.locality:
                stable = rotation(tile, groups) == (rot, 1.0) and reliable and confidence == 1.0
            roof = max(2.0, (2*n*K + m*(2*K + 2*d + 4*896 + 2*3584)) / 17e6, 2*m*n*K / 3506e6)
            med = {k: round(statistics.median(v), 4) for k, v in samples.items()}
            report = {"rows": m, "tp": a.tp, "roof_us": round(roof, 4), "us": med,
                      "eff_pct": {k: round(100 * roof / v, 2) for k, v in med.items()},
                      "rotation_stable": stable, "samples": samples}
            print("RESULT", json.dumps(report), flush=True)
            del graphs, out, x, ref, poison


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("dry", "run"))
    p.add_argument("--tp", type=int, choices=(4, 8), default=4)
    p.add_argument("--rows", type=lambda x: [int(v) for v in x.split(",")], default=[96])
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--verify", type=int, default=2)
    p.add_argument("--repeat", type=int, default=30)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--clean", type=lambda s: s.split(","), default=[],
                   help="compare standalone TP4 patch modes group_only,grouped_lds")
    p.add_argument("--schedule", type=lambda s: s.split(","), default=[],
                   help="add one or more audited schedules, e.g. uniform,group,pair")
    p.add_argument("--locality", action="store_true")
    p.add_argument("--replay-check", action="store_true", help="compare graph lengths of 1 and 8 slot cycles")
    a = p.parse_args()
    check(2 <= a.verify and 1 <= a.rounds and 1 <= a.repeat and 2 <= a.slots <= 24, "invalid counts")
    check(set(a.clean) <= {"group_only", "grouped_lds"} and len(a.clean) == len(set(a.clean))
          and not (a.clean and (a.tp != 4 or a.schedule or a.locality)), "invalid patch mode")
    check(set(a.schedule) <= {"uniform", "group", "pair"} and len(a.schedule) == len(set(a.schedule)),
          "unknown or duplicate schedule")
    check(not a.replay_check or a.repeat % 8 == 0, "--replay-check requires --repeat divisible by 8")
    torch.set_num_threads(4)
    dry(a.tp) if a.mode == "dry" else run(a)
