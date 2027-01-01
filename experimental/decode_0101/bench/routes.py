"""Expert routes for the A4W4 expert GEMM tests, 896 experts, 16 per row. TP4.

FITTED, NOT RECORDED. No real route was ever recorded on this machine. Two numbers, the
popularity spread of the experts in a layer (sg) and the extra spread of one request
(sr), are fitted to active-expert counts that were derived from rooflines. See fit.py.

    score(row r of request q, expert e) = sg*z[e] + sr*u[q,e] + Gumbel noise,  take the top 16

z and u are normal. This is sampling 16 different experts with log-normal weights.

Kinds
  X's own, same values and same use of the global random state:
               uniform hot random zipf skew
  fit          the realistic one
  fit-lo/-hi   the same for a layer with few / many active experts (spread guessed)
  high         fitted to the 419 / 649 reading of the same rooflines (upper case)
  hotfew       each row takes each of 8 hot experts with 75%, the rest as fit
  single       all rows pick the same 16: most rows per expert
Options after a colon: fit:r1 = one row per request, fit:r24, fit:s7 = other seed,
fit:r8:s3. The default is 6 rows per request and seed 0.

CPU only until to_device(). check() runs on the CPU before anything is uploaded.
"""
import math
import zlib

import torch

E, TOPK, MAX_M = 896, 16, 512
# (sg, sr), from fit.py
PARAMS = {"fit": (1.675, 0.45), "high": (0.2, 1.925)}
# sg and sr times this factor for a low / high layer, guessed from the 20% between median and p90
# of the measured expert GEMM times at 36 to 48 rows (day_1227/EXPERTS.md)
LAYER = {"-lo": 1.25, "": 1.0, "-hi": 0.8}  # about -19% and +19% active at 48 rows
X_KINDS = ("uniform", "hot", "random", "zipf", "skew")
KINDS = ("fit", "fit-lo", "fit-hi", "high", "hotfew", "single")


def parse(kind):
    name, *opts = kind.split(":")
    rows, seed = 6, 0
    for o in opts:
        if o[:1] == "r":
            rows = int(o[1:])
        elif o[:1] == "s":
            seed = int(o[1:])
        else:
            raise ValueError(kind)
    if rows < 1 or name not in KINDS + X_KINDS or (opts and name in X_KINDS):
        raise ValueError(kind)
    return name, rows, seed


def sample(m, sg, sr, rows, g):
    """[m,16] expert ids, ascending score order is not kept, every row has 16 different ids."""
    q = math.ceil(m / rows)
    z = torch.randn(E, generator=g)
    u = torch.randn(q, E, generator=g)
    noise = -torch.log(-torch.log(torch.rand(m, E, generator=g).clamp(1e-7, 1 - 1e-7)))
    req = torch.arange(m) // rows
    return (sg * z + sr * u[req] + noise).topk(TOPK).indices


def expert_ids(m, kind):
    """(ids [m,16] int64, generator for the gate values or None for the global one)."""
    name, rows, seed = parse(kind)
    if name == "uniform":
        return torch.arange(16 * m).view(m, 16) % E, None
    if name == "hot":
        return torch.cat((torch.arange(8).repeat(m, 1), 8 + torch.arange(m * 8).view(m, 8) % (E - 8)), 1), None
    if name == "random":
        return torch.rand(m, E).topk(16).indices, None
    if name == "zipf":
        w = 1 / torch.arange(1, E + 1).float().pow(0.9)
        return torch.multinomial(w.expand(m, E), 16, replacement=False), None
    if name == "skew":
        return (torch.rand(m, E) ** 2 / (1 + torch.arange(E) / float(E))).topk(16).indices, None
    # independent of the order of the tests and of the global random state
    g = torch.Generator().manual_seed(zlib.crc32(f"{name}|{rows}|{seed}|{m}".encode()))
    if name == "single":
        return torch.randperm(E, generator=g)[:TOPK].repeat(m, 1), g
    base = name.split("-")[0]
    if base in PARAMS:
        f = LAYER[name[len(base):]]
        sg, sr = PARAMS[base]
        return sample(m, sg * f, sr * f, rows, g), g
    # hotfew: 8 hot experts, each row takes each of them with probability 0.75
    sg, sr = PARAMS["fit"]
    hot = torch.randperm(E, generator=g)[:8]
    score = sg * torch.randn(E, generator=g) + sr * torch.randn(math.ceil(m / rows), E, generator=g)[torch.arange(m) // rows]
    score = score - torch.log(-torch.log(torch.rand(m, E, generator=g).clamp(1e-7, 1 - 1e-7)))
    take = torch.rand(m, 8, generator=g) < 0.75
    score[:, hot] = torch.where(take, 1e3, -1e3)
    return score.topk(TOPK).indices, g


def tables(ix, block_m=16, g=None):
    """All routing tables on the CPU, the layout of bench.py's routes()."""
    m = len(ix)
    hist = torch.bincount(ix.flatten(), minlength=E)
    raw = torch.nn.functional.pad(hist.cumsum(0), (1, 0))
    gathers = ix.flatten().argsort(stable=True)
    gate = torch.rand(m, 16, generator=g)
    gate = (gate / gate.sum(1, keepdim=True)).flatten()[gathers]
    return retile(dict(hist=hist.int(), raw=raw.int(), gate=gate, gather=gathers.int(),
                       scatter=gathers.argsort().int()), m, block_m)


def retile(t, m, block_m):
    """The same route cut into tiles of another height (the installed GEMMs use 32 above 256 rows)."""
    hist = t["hist"].long()
    blocks = (hist + block_m - 1) // block_m
    pad = torch.nn.functional.pad(blocks.cumsum(0), (1, 0))
    e = torch.arange(E).repeat_interleave(blocks)
    b = torch.arange(len(e)) - pad[:-1].repeat_interleave(blocks)
    pids = torch.full((m + E,), -1, dtype=torch.int32)
    pids[: len(e)] = (e + (b << 16)).int()
    return dict(t, pad=pad.int(), pids=pids)


def grid_rows(n, block_m):
    """RoutingData.n_blocks: tiles the launch grid has room for."""
    return n if n <= E else max(-(-(n - E + 1) // block_m), 0) + E - 1


def check(t, m, block_m=16):
    """Stop before the launch if any kernel of this test could leave a buffer. CPU only."""
    def need(ok, what):
        if not bool(ok):
            raise ValueError(f"bad route, m={m} block_m={block_m}: {what}")
    n = 16 * m
    hist, raw, pad, pids = (t[k].long() for k in ("hist", "raw", "pad", "pids"))
    ga, sc = t["gather"].long(), t["scatter"].long()
    need(1 <= m <= 768 and block_m in (16, 32), "size outside the decode GEMMs")
    need(all(t[k].dtype == torch.int32 for k in t if k != "gate") and t["gate"].dtype == torch.float32, "dtype")
    need(all(t[k].device.type == "cpu" for k in t), "check before the upload")
    need(len(hist) == E and len(raw) == len(pad) == E + 1 and len(ga) == len(sc) == len(t["gate"]) == n, "length")
    need((hist >= 0).all() and (hist <= m).all() and hist.sum() == n, "rows per expert")
    need(raw[0] == 0 and raw[-1] == n and (raw.diff() == hist).all(), "row prefix sum")
    need(pad[0] == 0 and (pad.diff() == (hist + block_m - 1) // block_m).all(), "tile prefix sum")
    need((ga.sort().values == torch.arange(n)).all(), "gather is not a permutation")
    need((sc[ga] == torch.arange(n)).all(), "scatter is not the inverse of gather")
    # every row goes to 16 different experts
    owner = torch.arange(E).repeat_interleave(hist)[sc].view(m, 16)
    need((owner.sort(1).values.diff(dim=1) > 0).all(), "an expert twice in a row")
    total = int(pad[-1])
    need(1 <= total <= grid_rows(n, block_m) <= len(pids), "tiles outside the launch grid or the tile list")
    live, rest = pids[:total], pids[total:]
    e, b = live & 0xFFFF, live >> 16
    need((rest == -1).all() and (live >= 0).all() and (e < E).all(), "tile list ids")
    need((b * block_m < hist[e]).all(), "tile begins behind the last row of its expert")
    need((live.sort().values.diff() > 0).all() if total > 1 else True, "tile twice")
    need((pad[e] + b == torch.arange(total)).all(), "tile order")
    need(torch.isfinite(t["gate"]).all() and (t["gate"] >= 0).all() and (t["gate"] <= 1).all(), "gate")
    return int(hist.count_nonzero()), total


def cpu_route(m, kind, block_m=16):
    ix, g = expert_ids(m, kind)
    t = tables(ix, block_m, g)
    active, tiles = check(t, m, block_m)
    return t, active, tiles


def to_device(t, m, block_m=16, device="cuda"):
    from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData
    up = {k: v.to(device) for k, v in t.items() if k not in ("gather", "scatter")}
    # one buffer, scatter behind gather, as the installed op has it: the 32-row GEMM only
    # takes its fast gather path when block_m entries behind the gather list are readable
    both = torch.cat((t["gather"], t["scatter"])).to(device)
    ed = ExptData(up["hist"], up["raw"], up["pad"], up["pids"])
    return RoutingData(block_m, up["gate"], ed.hist, E, 16, ed), both[:16 * m], both[16 * m:]


def routes(m, kind, block_m=16, device="cuda"):
    """Drop-in for routes() in bench.py: ((rd, gather, scatter), active experts, tiles)."""
    t, active, tiles = cpu_route(m, kind, block_m)
    return to_device(t, m, block_m, device), active, tiles


W13_BYTES, W2_BYTES = 1536 * 3584 * 17 // 32, 3584 * 768 * 17 // 32


def roof_us(m, active):
    """Calculated lower bounds (gate/up, down) in us at 17 TB/s and 19.7 PFLOP/s, 2 us launch.

    Memory counts every different byte once: weights and scales of the active experts, the
    inputs and the outputs (gate/up: 768 FP4 values with scales per row and expert, down:
    3584 BF16 values per row and expert).
    """
    n = 16 * m
    w13 = active * W13_BYTES + m * 3584 * 17 / 32 + n * 768 * 17 / 32
    w2 = active * W2_BYTES + n * 768 * 17 / 32 + n * 3584 * 2
    ops = lambda k: 2 * n * k / 19.7e9
    return max(2, w13 / 17e6, ops(1536 * 3584)), max(2, w2 / 17e6, ops(3584 * 768))


def banks_needed(active, cache=128 << 20, times=2):
    """Weight copies so that the other copies' weights are `times` the cache (down GEMM)."""
    return 1 + math.ceil(times * cache / (active * W2_BYTES))
