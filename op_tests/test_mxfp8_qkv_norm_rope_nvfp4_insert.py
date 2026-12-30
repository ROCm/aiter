# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 fused MiniMax-M3 decode QKV chain (mxfp8_qkv_norm_rope_nvfp4_insert).

Against the unfused chain the model runs: gemm_a8w8_blockscale(isBpreshuffled=True)
+ fused_qknorm_idxrqknorm (NVFP4 row-layout K/V and index rows), at a rank's head
shapes (q, kv, index-q heads): TP4 (16, 1, 1) and under the indexer CP (16, 1, 4),
TP2 (32, 2, 2) and TP1 / DP attention (64, 4, 4).
  * the fused kernel's pre-norm rows (qkv_out) are within the GEMM's tolerance of an
    fp64 reference and equal the tuned GEMM's bf16 rows but for rare one-ulp flips;
  * fused_qknorm_idxrqknorm on those rows reproduces every byte the fused kernel
    wrote: q, index-q, K/V payload + scales (every KV head), index payload + scales,
    and nothing else of the pools (pad slots -1 included);
  * a second launch without qkv_out writes the same bytes (deterministic).
A head shape without table rows runs the TP4 rows' configs (their legality does not
depend on the heads). The TP1 rows are opt-in (AITER_QKV_CHAIN_TP1=1): without it
the checks run the TP1 shape on the TP4 rows' configs and the sweep still times every
candidate; with it they run the table's TP1 rows (49-64 rows: with
AITER_QKV_CHAIN_TP1_64=1 too, else the TP4 rows' config).

Run the checks with: python -m pytest -q op_tests/test_mxfp8_qkv_norm_rope_nvfp4_insert.py
Sweep configs against the unfused path (prints _CHAIN_ROWS rows for a head shape):
    python op_tests/test_mxfp8_qkv_norm_rope_nvfp4_insert.py --heads 64,4,4 -m 8 16 32 64 96 128
"""

import argparse
import itertools

import pandas as pd
import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale, shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

D, PAGE, K = 128, 128, 6144
ROT = 64
EPS = 1e-6
# (q, kv, index-q heads) of a rank
TP4, TP4_CP, TP2, TP1 = (16, 1, 1), (16, 1, 4), (32, 2, 2), (64, 4, 4)


@pytest.fixture(scope="module", autouse=True)
def _gpu():
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250":
        pytest.skip("gfx1250 only")


def make_case(m, heads, seed, pages=512):
    nq, nkv, niq = heads
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    n = (nq + 2 * nkv + niq + 1) * D

    def e8m0(shape, lo, hi):
        return (
            torch.randint(lo, hi, shape, generator=g, device=dev, dtype=torch.int32)
            .to(torch.uint8)
            .view(torch.float8_e8m0fnu)
        )

    x = torch.randn(m, K, generator=g, device=dev).clamp(-8, 8).to(torch.float8_e4m3fn)
    w = (torch.randn(n, K, generator=g, device=dev) * 0.5).clamp(-8, 8).to(torch.float8_e4m3fn)
    c = {"m": m, "n": n, "nq": nq, "nkv": nkv, "niq": niq, "x": x,
         "xs": e8m0((m, K // 32), 120, 127), "w": w, "ws": e8m0((n, K // 32), 118, 126),
         "pages": pages}  # fmt: skip
    c["w_sh"] = shuffle_weight(w, layout=(16, 16))
    c["ws_sh"] = shuffle_mxfp8_bpreshuffle_scale(c["ws"])
    c["nw"] = [(torch.randn(D, generator=g, device=dev) * 0.3).to(torch.bfloat16) for _ in range(4)]
    inv = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, device=dev, dtype=torch.float64) / ROT))
    fr = torch.outer(torch.arange(8192, device=dev, dtype=torch.float64), inv)
    c["cos_sin"] = torch.cat([fr.cos(), fr.sin()], -1).to(torch.bfloat16).contiguous()
    c["pos"] = torch.randint(0, 8192, (m,), generator=g, device=dev, dtype=torch.int64)
    slots = torch.randperm(pages * PAGE, generator=g, device=dev)[:m].to(torch.int64)
    slots[3::11] = -1
    c["slots"] = slots
    return c


def pools(c):
    dev, p, m, nkv = c["x"].device, c["pages"], c["m"], c["nkv"]
    u8 = dict(dtype=torch.uint8, device=dev)
    return dict(
        kp=torch.full((p, nkv, PAGE, D // 2), 0xEE, **u8),
        vp=torch.full((p, nkv, PAGE, D // 2), 0xEE, **u8),
        ksc=torch.full((p, nkv, PAGE, D // 16), 0xEE, **u8),
        vsc=torch.full((p, nkv, PAGE, D // 16), 0xEE, **u8),
        ip=torch.full((p, PAGE, D // 2), 0xEE, **u8),
        isc=torch.full((p, PAGE, D // 16), 0xEE, **u8),
        q=torch.full((m, c["nq"] * D), -7.0, dtype=torch.bfloat16, device=dev),
        iq=torch.full((m, c["niq"] * D), -7.0, dtype=torch.bfloat16, device=dev),
    )


def run_tail(c, qkv, o):
    nw = c["nw"]
    aiter.fused_qknorm_idxrqknorm(
        qkv, nw[0], nw[1], c["cos_sin"], c["pos"], c["nq"], c["nkv"], ROT, EPS, nw[2],
        nw[3], c["niq"], c["slots"], o["kp"], o["vp"], o["ip"], PAGE, o["q"], o["iq"],
        c["slots"], kv_cache_dtype="nvfp4", index_cache_dtype="nvfp4",
        k_scale=o["ksc"], v_scale=o["vsc"], asm_layout=False, index_scale=o["isc"],
    )  # fmt: skip


def run_unfused(c, o):
    """The model's unfused path: the tuned GEMM, then fused_qknorm_idxrqknorm."""
    qkv = aiter.gemm_a8w8_blockscale(
        c["x"], c["w_sh"], c["xs"], c["ws_sh"], dtype=torch.bfloat16, isBpreshuffled=True
    )
    run_tail(c, qkv, o)
    return o["q"]


def run_fused(c, o, qkv_out=None, config=None):
    from aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250 import (
        mxfp8_qkv_norm_rope_nvfp4_insert,
    )

    nw = c["nw"]
    mxfp8_qkv_norm_rope_nvfp4_insert(
        c["x"], c["xs"], c["w_sh"], c["ws_sh"], nw[0], nw[1], nw[2], nw[3],
        c["cos_sin"], c["pos"], c["slots"], c["slots"], o["kp"], o["vp"], o["ksc"],
        o["vsc"], o["ip"], o["isc"], o["q"], o["iq"], EPS,
        num_index_heads=c["niq"], qkv_out=qkv_out, config=config,
    )  # fmt: skip
    return o["q"]


def deq(codes, scales):
    s = torch.exp2(scales.view(torch.uint8).double() - 127.0)
    return (codes.double().view(codes.shape[0], -1, 32) * s[..., None]).view(codes.shape[0], -1)


def table_or_tp4_config(m, heads):
    """The table's config for (m, heads), else the TP4 row's for m (head-independent)."""
    from aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250 import mxfp8_qkv_chain_config

    nq, nkv, niq = heads
    cfg = mxfp8_qkv_chain_config(m, niq, num_heads=nq, num_kv_heads=nkv, hidden_size=K)
    return cfg or mxfp8_qkv_chain_config(m, niq if niq in (1, 4) else 1)


CASES = [(m, TP4) for m in (1, 16, 33, 64, 80, 96, 100, 128, 150, 192)]
CASES += [(m, TP4_CP) for m in (64, 96, 128)]
CASES += [(m, TP2) for m in (8, 64, 96)]
CASES += [(m, TP1) for m in (1, 8, 16, 24, 32, 33, 40, 48, 49, 56, 64, 80, 96, 128)]


@pytest.mark.parametrize("m, heads", CASES)
def test_fused_chain(m, heads):
    cfg = table_or_tp4_config(m, heads)
    assert cfg is not None, (m, heads)
    c = make_case(m, heads, seed=m * 7 + sum(heads))
    of = pools(c)
    qkv = torch.full((m, c["n"]), float("nan"), dtype=torch.bfloat16, device="cuda")
    run_fused(c, of, qkv_out=qkv, config=cfg)
    ref = deq(c["x"], c["xs"]) @ deq(c["w"], c["ws"]).T
    cur = aiter.gemm_a8w8_blockscale(
        c["x"], c["w_sh"], c["xs"], c["ws_sh"], dtype=torch.bfloat16, isBpreshuffled=True
    )
    torch.cuda.synchronize()
    refb = ref.to(torch.bfloat16).double()
    bad = ((qkv.double() - refb).abs() > 1e-2 + 1e-2 * refb.abs()).double().mean().item()
    assert not torch.isnan(qkv).any() and bad < 1e-3, bad
    same = (qkv.view(torch.int16) == cur.view(torch.int16)).double().mean().item()
    assert same > 0.995, same
    ot = pools(c)
    run_tail(c, qkv.clone(), ot)
    o2 = pools(c)
    run_fused(c, o2, config=cfg)
    torch.cuda.synchronize()
    for key in of:
        a = of[key].view(torch.uint8)
        assert torch.equal(a, ot[key].view(torch.uint8)), key
        assert torch.equal(a, o2[key].view(torch.uint8)), key


@pytest.mark.parametrize("heads", [TP4, TP4_CP, TP1])
@pytest.mark.parametrize("opted_in", [False, True])
@pytest.mark.parametrize("row_on", [False, True])
def test_supported_follows_the_table(heads, opted_in, row_on, monkeypatch):
    """The chain takes a head shape exactly where its table has rows: TP4 always,
    any other shape only once rows for it are added -- and an opt-in shape (TP1:
    AITER_QKV_CHAIN_TP1) only with its switch on, an opt-in row (TP1 at 49-64 rows:
    AITER_QKV_CHAIN_TP1_64) only with its own on too."""
    import aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250 as chain

    nq, nkv, niq = heads
    key = (nq, nkv, niq, K)
    env = chain._OPT_IN_ENV.get(key)
    assert (env is not None) == (heads == TP1)
    if env is not None:
        monkeypatch.setenv(env, "1" if opted_in else "0")
    for row_env in chain._OPT_IN_ROWS.values():
        monkeypatch.setenv(row_env, "1" if row_on else "0")
    supported = chain.mxfp8_qkv_chain_supported
    chain._opted_in.cache_clear()  # the switch is read once a process
    try:
        rows = chain._CHAIN_ROWS.get(key, [])
        top = max(
            (r for r, _ in rows if row_on or (key, r) not in chain._OPT_IN_ROWS),
            default=0,
        )
        if env is not None and not opted_in:
            top = 0  # switched off: the unfused pair keeps every row count
        for m in (1, 8, 96, top, top + 1, chain.MAX_TOKENS + 1):
            want = 0 < m <= top
            assert supported(m, nq, nkv, D, ROT, K, num_index_heads=niq) == want, m
        # 128-wide heads and rotary 64 only
        assert not supported(8, nq, nkv, 64, ROT, K, num_index_heads=niq)
        assert not supported(8, nq, nkv, D, 128, K, num_index_heads=niq)
    finally:
        chain._opted_in.cache_clear()


# ---- config sweep against the unfused path (python op_tests/test_...py) ----


def candidate_configs(m, heads):
    """Chain configs worth timing at m rows: one m-tile (or 64-row tiles past 96), ns 1,
    2 or 4 column splits, ks 2..4 K splits (3 fills more CUs at many heads), 4 / 6 / 8
    K-waves (the legal ones), TDM staging from 49 rows as the TP4 rows do. Beside them
    the shapes the TP1 rows took: 2 K-waves of 2 column blocks (2 waves a workgroup,
    so 77 head clusters of 16 workgroups fit at once), and for one column split the
    TDM activation with a rank's own K part kept in LDS."""
    from aiter.ops.flydsl.kernels.mxfp8_qkv_rope_nvfp4_gfx1250 import chain_config_error

    tiles = [t for t in (16, 32, 48, 64, 80, 96) if t >= m][:1] or [64]
    out = []
    for tile_m, ns, ks, kw in itertools.product(tiles, (1, 2, 4), (2, 3, 4), (4, 6, 8)):
        astage = 2 if tile_m > 48 else 1
        for owner_keeps in (0, 1) if tile_m > 64 else (0,):
            cfg = (tile_m, ns, ks, kw, 1, 2, 2, astage, 1, owner_keeps)
            if chain_config_error(*cfg[:8], k=K) is None:
                out.append(cfg)
    for tile_m, ns, ks in itertools.product(tiles, (2, 4), (2, 4)):
        cfg = (tile_m, ns, ks, 2, 1, 1, 2, 1, 1, 0)
        if chain_config_error(*cfg[:8], k=K) is None:
            out.append(cfg)
    for tile_m, ks, kw in itertools.product(tiles, (3, 4), (4, 8)):
        cfg = (tile_m, 1, ks, kw, 1, 2, 2, 2, 1, 1)
        if tile_m <= 48 and chain_config_error(*cfg[:8], k=K) is None:
            out.append(cfg)
    tp4 = table_or_tp4_config(m, heads)
    if tp4 is not None and tp4 not in out:
        out.append(tuple(tp4))
    return out


@benchmark()
def bench_chain(m, nq, nkv, niq):
    heads = (nq, nkv, niq)
    c = make_case(m, heads, seed=m * 7 + sum(heads))
    n = c["n"]
    nbytes = n * K + m * K + 2 * m * n  # weight + activation + bf16 rows
    ret = {}
    ref_q = run_unfused(c, pools(c)).float()
    # one hipgraph of rotated (cold) calls timed by events: the unfused chain's kernel
    # boundary counts, and no profiler (whose kernel records can come back empty)
    timing = {"testGraph": True, "use_cuda_event": True}
    _, us = run_perftest(run_unfused, c, pools(c), **timing)
    ret["unfused us"] = us
    ret["unfused TFLOPS"] = 2 * m * n * K / us / 1e6
    ret["unfused TB/s"] = nbytes / us / 1e6
    best = (us, "unfused")
    for cfg in candidate_configs(m, heads):
        name = "chain" + "_".join(str(v) for v in cfg)
        try:
            q, us = run_perftest(run_fused, c, pools(c), None, cfg, **timing)
        except Exception as e:  # noqa: BLE001 -- a config the kernel refuses
            aiter.logger.info(f"{name}: {e}")
            continue
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 2 * m * n * K / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = checkAllclose(ref_q, q.float(), atol=2e-2, rtol=2e-2, msg=name)
        if us < best[0]:
            best = (us, cfg)
    ret["best"] = str(best[1])
    ret["best us"] = best[0]
    return ret


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-m", type=int, nargs="+", default=[8, 16, 32, 48, 64, 80, 96, 112, 128])
    ap.add_argument("--heads", type=str, nargs="+", default=["64,4,4"],
                    help="q,kv,index-q heads of a rank (e.g. 16,1,1 for TP4, 64,4,4 for TP1)")
    args = ap.parse_args()
    if get_gfx_runtime() != "gfx1250":
        aiter.logger.info("mxfp8_qkv_norm_rope_nvfp4_insert: gfx1250 only, skipped")
        return
    rows = []
    for heads, m in itertools.product(args.heads, args.m):
        nq, nkv, niq = (int(v) for v in heads.split(","))
        rows.append(bench_chain(m, nq, nkv, niq))
    df = pd.DataFrame(rows)
    keep = ["m", "nq", "nkv", "niq", "unfused us", "best us", "best"]
    try:
        table = df[keep].to_markdown(index=False)
    except ImportError:  # pandas' markdown needs tabulate
        table = df[keep].to_string(index=False)
    aiter.logger.info("qkv chain vs unfused:\n%s", table)
    for (nq, nkv, niq), grp in df.groupby(["nq", "nkv", "niq"]):
        wins = grp[grp["best"] != "unfused"].sort_values("m")
        aiter.logger.info(
            "_CHAIN_ROWS[(%d, %d, %d, %d)] candidates (max rows, cfg) where the chain wins:\n%s",
            nq, nkv, niq, K,
            "\n".join(f"    ({r.m}, {r.best})," for r in wins.itertuples()),
        )


if __name__ == "__main__":
    main()
