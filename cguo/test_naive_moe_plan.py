"""Correctness of the naive MegaMoE dispatch plan (with its quant) and producer
(naive_moe_plan) on one GPU.

    HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_plan.py

Four plain buffers stand in for the four ranks' arenas (DSV4.1 Flash EP4 with
the shared expert fused: 97 experts per rank, top-7) and the four plans run at
once on four streams, each waiting for the others' counts (a missing one traps
after max_iters polls instead of hanging). Against a torch reference of the
layout in the module docstring, every rank's starts / psum, src_mask of its
GEMM1 tiles, and its pieces: the shared expert first, then (expert, receiver)
interleaved, each inside one tile, and together every live route exactly once,
at its rows. Every rank's x / x_scale must equal dynamic_per_group_scaled_quant's
bit for bit (some groups all zero, some tiny, some huge). Three calls with
different token counts (and some -1 ids) run back to back, so a count left in
hist by the call before (either parity) would show.

The producer (after the plan of each call, from the plan's x / x_scale) runs as
a kernel of its own here (send): four GEMM1s that wait for each other's rows do
not fit on one GPU at once. On every rank, each row a source sent to it must
hold the source token's fp4 / e8m0 row, and its row_map entry the route's comb
TDM row on the source and its weight; every piece's tile flag for its source
must hold the phase.
"""

import argparse
import functools
import os
import sys

# Four plans that wait for each other need four hardware queues: HIP's default
# four are shared round-robin with the default stream, and two plans in one
# queue run one after the other.
os.environ.setdefault("GPU_MAX_HW_QUEUES", "8")

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
import torch  # noqa: E402
from aiter import dtypes  # noqa: E402
from aiter.ops.flydsl.kernels.tensor_shim import (  # noqa: E402
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)
from aiter.ops.quant import dynamic_per_group_scaled_quant  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_moe_p2p import WAVE, arena_layout, comb_scatter, region  # noqa: E402
from naive_moe_plan import (  # noqa: E402
    hist_lanes,
    plan,
    plan_buffers,
    producer,
    producer_args,
)

HIDDEN, EPR, TOPK, WORLD = 5120, 97, 7, 4
EXPERTS = WORLD * EPR
MAX_ITERS = 1 << 22  # polls before a missing count traps
SEND_WAVES = 512  # send's workgroups, a producer wave each: about a piece each at tpr 256


@functools.cache
def build_send(prod, name):
    """GEMM1's producer (naive_moe_plan.Producer) alone: prod.blocks one-wave
    workgroups, each one worker with a run of LDS, as in GEMM1."""

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def kernel(
        phase: fx.Pointer,
        peers: fx.Pointer,
        x: fx.Pointer,
        x_scale: fx.Pointer,
        topk_weights: fx.Pointer,
        comb_row0: fx.Pointer,
        send_list: fx.Pointer,
        pieces: fx.Pointer,
        n_pieces: fx.Pointer,
        rank: fx.Int32,
    ):
        lds = fx.SharedAllocator(static=True).allocate(prod.wave_bytes)._ptr
        prod.fn(lds, fx.Int32(0), fx.Int32(fx.block_idx.x), phase, peers, x, x_scale, topk_weights,
                comb_row0, send_list, pieces, n_pieces, rank, workers=prod.blocks)  # fmt: skip

    @flyc.jit
    def launch(
        phase: fx.Pointer,
        peers: fx.Pointer,
        x: fx.Pointer,
        x_scale: fx.Pointer,
        topk_weights: fx.Pointer,
        comb_row0: fx.Pointer,
        send_list: fx.Pointer,
        pieces: fx.Pointer,
        n_pieces: fx.Pointer,
        rank: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            phase, peers, x, x_scale, topk_weights, comb_row0, send_list, pieces, n_pieces, rank,
        ).launch(grid=(prod.blocks, 1, 1), block=(WAVE, 1, 1), stream=stream)  # fmt: skip

    return launch


def send(peers, lay, phase, x, x_scale, topk_weights, out, cs, *, rank, max_tokens, tile_m):
    """Rank `rank`'s producer over its plan `out`, as a kernel of its own."""
    prod = producer(lay, cs, world=WORLD, max_tokens=max_tokens, hidden=HIDDEN, topk=TOPK,
                    experts_per_rank=EPR, tile_m=tile_m, blocks=SEND_WAVES)  # fmt: skip
    m_rows = dict(lay.regions)["row_map"] // 8
    name = f"test_naive_moe_send_t{max_tokens}_m{tile_m}_r{m_rows}"
    _run_compiled(
        build_send(prod, name), ptr_arg(phase),
        *producer_args(peers, phase, x, x_scale, topk_weights, out, cs, rank=rank),
        current_stream_arg(),
    )  # fmt: skip


def reference(ids, align):
    """counts [WORLD, EXPERTS], start / total [EXPERTS] of the layout."""
    counts = torch.zeros(WORLD, EXPERTS, dtype=torch.int64)
    for s, e in enumerate(ids):
        e = e.flatten().cpu().long()
        counts[s] = torch.bincount(e[e >= 0], minlength=EXPERTS)
    total = counts.sum(0)
    padded = (total + align - 1) // align * align
    start = torch.zeros(EXPERTS, dtype=torch.int64)
    for p in range(WORLD):
        seg = padded[p * EPR : (p + 1) * EPR]
        start[p * EPR : (p + 1) * EPR] = torch.cumsum(seg, 0) - seg
    return counts, start, total, padded


def piece_key(g, s):
    """The order rank s's pieces on global experts g come in (build_plan's): the
    last expert first, then (expert, receiver from s on)."""
    p, q = g // EPR, (g % EPR + 1) % EPR
    return q * WORLD + (p - s) % WORLD


def check(s, out, ids, counts, start, total, padded, tile_m, errors):
    e_flat = ids.flatten().cpu().long()
    before = counts[:s].sum(0)
    first = start + before
    mine = slice(s * EPR, (s + 1) * EPR)
    if not torch.equal(out.starts.cpu().long(), start[mine]):
        errors.append(f"rank {s}: starts")
    if not torch.equal(out.psum.cpu().long(), (start + total)[mine]):
        errors.append(f"rank {s}: psum")
    # src_mask of this rank's tiles (padding tiles: 0).
    mask = out.src_mask.cpu()
    for e in range(EPR):
        g = s * EPR + e
        for j in range(int(start[g]) // tile_m, int(start[g] + padded[g]) // tile_m):
            lo, want, row = j * tile_m, 0, int(start[g])
            for q in range(WORLD):
                c = int(counts[q, g])
                if c and row < lo + tile_m and row + c > lo:
                    want |= 1 << q
                row += c
            if int(mask[j]) != want:
                errors.append(f"rank {s}: src_mask[{j}] {int(mask[j]):#x}, want {want:#x}")
    # Pieces: in piece_key order, inside a tile, every live route once at its rows.
    n = int(out.n_pieces.item())
    pcs = out.pieces[:n].cpu().long()
    send = out.send_list.cpu().long()
    live = int((e_flat >= 0).sum())
    key = piece_key(pcs[:, 0], s)
    key = key * (1 << 32) + pcs[:, 1]  # an expert's pieces: by first row
    if n and not bool((key[1:] > key[:-1]).all()):
        errors.append(f"rank {s}: pieces out of order")
    dest = torch.full((e_flat.numel(),), -1, dtype=torch.int64)
    used = torch.zeros(live, dtype=torch.int64)
    for g, r0, rows, off in pcs.tolist():
        if rows <= 0 or r0 // tile_m != (r0 + rows - 1) // tile_m:
            errors.append(f"rank {s}: piece ({g}, {r0}, {rows}) crosses a tile")
            continue
        if off < 0 or off + rows > live:
            errors.append(f"rank {s}: piece ({g}, {r0}, {rows}) send_list[{off}:] past {live}")
            continue
        used[off : off + rows] += 1
        r = send[off : off + rows]
        if not bool((e_flat[r] == g).all()):
            errors.append(f"rank {s}: piece of expert {g} lists routes of others")
        dest[r] = torch.arange(r0, r0 + rows)
    if not bool((used == 1).all()):
        errors.append(f"rank {s}: send_list entries used {used.min()}..{used.max()} times")
    if not bool(((dest >= 0) == (e_flat >= 0)).all()):
        errors.append(f"rank {s}: {int(((dest >= 0) != (e_flat >= 0)).sum())} routes placed wrongly")
    for g in torch.unique(e_flat[e_flat >= 0]).tolist():
        rows = torch.sort(dest[e_flat == g]).values
        want = torch.arange(int(first[g]), int(first[g] + counts[s, g]))
        if not torch.equal(rows, want):
            errors.append(f"rank {s}: expert {g} rows {rows[:4].tolist()}.., want from {int(first[g])}")
            break
    return dest, pcs


def check_send(s, dest, pcs, ids, x, xs, w, arenas, lay, cs, m_rows, tile_m, phase, errors):
    """What rank s's send left in every rank's arena (dest: each route's row)."""
    e_flat = ids.flatten().cpu()
    routes = torch.nonzero(e_flat >= 0).flatten()
    x, xs, w = x.cpu(), xs.cpu(), w.flatten().cpu()
    for p in range(WORLD):
        r = routes[e_flat[routes] // EPR == p]
        rows, t = dest[r], r // TOPK
        a = region(arenas[p], lay, "a", torch.uint8, (m_rows, HIDDEN // 2)).cpu()
        a_s = region(arenas[p], lay, "a_scale", torch.uint8, (m_rows, HIDDEN // 32)).cpu()
        rm = region(arenas[p], lay, "row_map", torch.int32, (m_rows, 2)).cpu()
        flags = region(arenas[p], lay, "flags", torch.int64, (m_rows // tile_m, WORLD)).cpu()
        if not torch.equal(a[rows], x[t]):
            errors.append(f"send {s} -> {p}: a rows")
        if not torch.equal(a_s[rows], xs[t]):
            errors.append(f"send {s} -> {p}: a_scale rows")
        want = torch.stack([int(cs.row0[s]) + r.int() * cs.row_units, w[r].view(torch.int32)], 1)
        if not torch.equal(rm[rows], want):
            errors.append(f"send {s} -> {p}: row_map")
        tiles = pcs[pcs[:, 0] // EPR == p, 1] // tile_m
        if not bool((flags[tiles, s] == phase).all()):
            errors.append(f"send {s} -> {p}: flags {torch.unique(flags[tiles, s]).tolist()}, want {phase}")


def hidden_states(n, dev):
    """[n, HIDDEN] bf16 tokens, some 32-column groups all zero, tiny or huge."""
    h = torch.randn(n, HIDDEN // 32, 32, device=dev) * 4
    pick = torch.rand(n, HIDDEN // 32, 1, device=dev)
    h = torch.where(pick < 0.02, 0.0, h)
    h = torch.where((pick >= 0.02) & (pick < 0.04), h * 1e-30, h)
    h = torch.where((pick >= 0.04) & (pick < 0.06), h * 1e30, h)
    return h.reshape(n, HIDDEN).to(torch.bfloat16).contiguous()


def check_quant(s, h, x, xs, errors):
    """Rank s's plan quantized h [n, HIDDEN] into x / xs as the HIP quant does."""
    n = h.shape[0]
    want = torch.empty(n, HIDDEN // 2, dtype=torch.uint8, device=h.device)
    want_s = torch.empty(n, HIDDEN // 32, dtype=torch.uint8, device=h.device)
    dynamic_per_group_scaled_quant(want.view(dtypes.fp4x2), h, want_s.view(dtypes.fp8_e8m0), 32,
                                   shuffle_scale=False)  # fmt: skip
    if not torch.equal(xs[:n], want_s):
        errors.append(f"rank {s}: x_scale, {int((xs[:n] != want_s).sum())} bytes differ")
    if not torch.equal(x[:n], want):
        errors.append(f"rank {s}: x, {int((x[:n] != want).sum())} bytes differ")


def run_case(max_tokens, tile_m, align, live, seed, iters):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    m_rows = (WORLD * max_tokens * TOPK + EPR * align + align - 1) // align * align
    lay = arena_layout(world=WORLD, max_tokens=max_tokens, hidden=HIDDEN, topk=TOPK,
                       experts_per_rank=EPR, m_rows=m_rows, tile_m=tile_m)  # fmt: skip
    pitch = (lay.total_bytes + 4095) // 4096 * 4096  # a multiple of comb's TDM row
    pool = torch.zeros(WORLD * pitch, dtype=torch.uint8, device=dev)
    arenas = [pool[s * pitch :][: lay.total_bytes] for s in range(WORLD)]
    peers = torch.tensor([a.data_ptr() for a in arenas], dtype=torch.int64, device=dev)
    cs = comb_scatter(peers, lay, max_tokens=max_tokens, hidden=HIDDEN, topk=TOPK)
    phases = [torch.ones(1, dtype=torch.int64, device=dev) for _ in range(WORLD)]
    outs = [plan_buffers(world=WORLD, max_tokens=max_tokens, topk=TOPK, experts_per_rank=EPR,
                         tile_m=tile_m, m_rows=m_rows, device=dev) for _ in range(WORLD)]  # fmt: skip
    streams = [torch.cuda.Stream() for _ in range(WORLD)]
    kw = dict(max_tokens=max_tokens, experts_per_rank=EPR, align=align, tile_m=tile_m,
              max_iters=MAX_ITERS)
    xq = [(torch.empty(max_tokens, HIDDEN // 2, dtype=torch.uint8, device=dev),
           torch.empty(max_tokens, HIDDEN // 32, dtype=torch.uint8, device=dev))
          for _ in range(WORLD)]  # fmt: skip

    def launch(hs, ids):
        main = torch.cuda.current_stream()
        for s in range(WORLD):
            streams[s].wait_stream(main)
            with torch.cuda.stream(streams[s]):
                plan(peers, lay, phases[s], hs[s], *xq[s], ids[s], outs[s], rank=s, **kw)
        for s in range(WORLD):
            main.wait_stream(streams[s])

    errors = []
    for call, frac in enumerate((live, live / 2, live)):
        ids, hs = [], []
        for s in range(WORLD):
            n = max(1, min(max_tokens, int(max_tokens * frac) - s))  # ranks differ a little
            e = torch.rand(n, EXPERTS, device=dev).topk(TOPK, dim=-1).indices
            e[:, -1] = s * EPR + EPR - 1  # the token's own shared expert
            e[torch.rand(n, TOPK, device=dev) < 0.03] = -1  # dropped routes
            ids.append(e.to(torch.int32).contiguous())
            hs.append(hidden_states(n, dev))
        for o in outs:  # stale outputs must not pass
            for t in o:
                t.fill_(-7)
        for x, x_s in xq:
            x.fill_(0x77)
            x_s.fill_(0x77)
        launch(hs, ids)
        torch.cuda.synchronize()
        counts, start, total, padded = reference(ids, align)
        placed = []
        for s in range(WORLD):
            placed.append(check(s, outs[s], ids[s], counts, start, total, padded, tile_m, errors))
            check_quant(s, hs[s], *xq[s], errors)
        if errors:
            break
        xs = [(*xq[s], torch.rand(ids[s].shape, device=dev)) for s in range(WORLD)]
        main = torch.cuda.current_stream()
        for s in range(WORLD):
            streams[s].wait_stream(main)
            with torch.cuda.stream(streams[s]):
                send(peers, lay, phases[s], *xs[s], outs[s], cs, rank=s, max_tokens=max_tokens,
                     tile_m=tile_m)  # fmt: skip
        for s in range(WORLD):
            main.wait_stream(streams[s])
        torch.cuda.synchronize()
        for s in range(WORLD):
            check_send(s, *placed[s], ids[s], *xs[s], arenas, lay, cs, m_rows, tile_m, call + 2, errors)
            if int(phases[s].item()) != call + 2:
                errors.append(f"call {call}: rank {s}'s phase {int(phases[s].item())}, want {call + 2}")
            lanes = hist_lanes(WORLD, EPR)
            hist = region(arenas[s], lay, "hist", torch.int32, (2, WORLD, lanes))[(call + 1) % 2]
            if not bool(((hist >> 16) == call + 1).all()):
                errors.append(f"call {call}: rank {s}'s hist tags")
        if errors:
            break

    # Rough timing: per-stream events; the last rank to start waits least.
    us = None
    if not errors and iters:
        ev = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(WORLD)]
        best = [float("inf")] * WORLD
        for _ in range(iters):
            main = torch.cuda.current_stream()
            for s in range(WORLD):
                streams[s].wait_stream(main)
                with torch.cuda.stream(streams[s]):
                    ev[s][0].record()
                    plan(peers, lay, phases[s], hs[s], *xq[s], ids[s], outs[s], rank=s, **kw)
                    ev[s][1].record()
            for s in range(WORLD):
                main.wait_stream(streams[s])
            torch.cuda.synchronize()
            for s in range(WORLD):
                best[s] = min(best[s], ev[s][0].elapsed_time(ev[s][1]) * 1e3)
        us = min(best)
    return errors, us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    cases = [  # (max_tokens, GEMM1 tile_m, align, live fraction)
        (256, 32, 32, 1.0),  # tpr 256: GEMM1 32x256, GEMM2 32x512
        (256, 32, 64, 0.6),  # align past tile_m: padding tiles
        (64, 16, 16, 1.0),
        (1024, 64, 64, 0.8),
    ]
    failed = 0
    for i, (mt, tm, al, live) in enumerate(cases):
        errors, us = run_case(mt, tm, al, live, seed=i, iters=args.iters)
        tag = f"max_tokens={mt} tile_m={tm} align={al} live={live}"
        if errors:
            failed += 1
            print(f"FAIL {tag}")
            for e in errors[:10]:
                print("   ", e)
        else:
            print(f"PASS {tag}" + (f"  plan {us:.1f} us (best, last rank to start)" if us else ""))
    print(f"{len(cases) - failed}/{len(cases)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
