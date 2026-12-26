# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Multi-GPU correctness, pre-quant, bm32, quant-epi, 2buf-ctrl, and graph tests."""

import os
import socket
import subprocess
import sys

import pytest
import torch
import torch.multiprocessing as mp

_REPO_ROOT = os.path.abspath(f"{__file__}/../../..")
sys.path.insert(0, _REPO_ROOT)
sys.modules["flydsl"] = None
EPS = 1e-6
EPI_ADD = (("add_rmsnorm", False), ("add_rmsnorm", True))
EPI_Q38 = (*EPI_ADD, ("add_rmsnorm_fp4", False), ("add_rmsnorm_fp4", True))
EPI_K3 = (
    ("rmsnorm_only", False),
    ("rmsnorm_only", True),
    *EPI_ADD,
    ("rmsnorm_only_fp8", False),
    ("rmsnorm_only_fp8", True),
    ("add_rmsnorm_fp8", False),
    ("add_rmsnorm_fp8", True),
)
EPI_RAW = (("raw_bf16", False), *EPI_ADD, ("add_rmsnorm_fp4", False))
EPI_DSV41 = (
    ("raw_bf16", False),
    ("rmsnorm_only", False),
    ("add_rmsnorm", False),
    ("rmsnorm_only_fp8", False),
    ("add_rmsnorm_fp8", False),
    ("add_rmsnorm_fp4", False),
)
SHAPES = (
    ("q38", 64, 10, 8192, 256, 256, "fp4", "fp4", "silu", EPI_Q38),
    ("k3", 128, 16, 3584, 384, 384, "fp8", "fp4", "situ", EPI_K3),
    ("flash_next", 64, 10, 2560, 384, 256, "fp4", "fp4", "silu", EPI_RAW),
    ("v4_flash", 64, 6, 4096, 256, 256, "fp4", "fp4", "silu", EPI_RAW),
    ("dsv41_flash", 129, 7, 5120, 640, 640, "fp8", "fp4", "silu", EPI_DSV41),
    ("dsv41_flash_a2fp8", 129, 7, 5120, 640, 640, "fp8", "fp8", "silu", EPI_DSV41),
)


def _dq_mx(q: torch.Tensor, s: torch.Tensor, fp8: bool = False) -> torch.Tensor:
    from aiter.utility import fp4_utils

    u8 = q.view(torch.uint8)
    v = q.view(torch.float8_e4m3fn).float() if fp8 else fp4_utils.mxfp4_to_f32(u8)
    sc = fp4_utils.e8m0_to_f32(s.view(torch.uint8)).view(*v.shape[:-1], -1)
    return (v.view(*v.shape[:-1], -1, 32) * sc.unsqueeze(-1)).view(v.shape)


@torch.no_grad()
def _setup(
    E, D, I, a_dt, act, tp, rank, dev, return_raw: bool = False, a2_dt: str = "fp4"
):
    import aiter as ai
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    gen = torch.Generator(device=dev).manual_seed(2000 + 37 * rank + D + E)
    rn = lambda *s: torch.randn(*s, generator=gen, device=dev)
    hot = torch.ones(D, device=dev)
    hot[torch.randint(0, D, (8,), generator=gen, device=dev)] = 6.0
    w1_q, w1_s = ai.per_1x32_f4_quant((rn(E, 2 * I, D) * (D**-0.5)).bfloat16())
    r2 = rn(E, D, I) * ((I * tp) ** -0.5) * hot.view(1, D, 1)
    w2_q, w2_s = ai.per_1x32_f4_quant(r2.bfloat16())
    w1_dq = _dq_mx(w1_q, w1_s.view(E, 2 * I, D // 32))
    w2_dq = _dq_mx(w2_q, w2_s.view(E, D, I // 32))

    def oracle(x_b, ids, wts):
        q8 = ai.per_1x32_f8_scale_f8_quant
        qa = (x_b, None, ai.dtypes.fp8, ai.dtypes.fp8_e8m0, False)
        xq, xs = q8(*qa) if a_dt == "fp8" else ai.per_1x32_f4_quant(x_b)
        xf = _dq_mx(xq, xs, fp8=(a_dt == "fp8"))
        out = torch.zeros((x_b.shape[0], D), dtype=torch.float32, device=dev)
        for e in range(E):
            ti, si = torch.nonzero(ids.long() == e, as_tuple=True)
            if ti.numel() == 0:
                continue
            gu = xf.index_select(0, ti) @ w1_dq[e].t()
            g, u = gu[:, :I], gu[:, I:]
            gp = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)
            h = gp * (25.0 * torch.tanh(u / 25.0))
            if act != "situ":
                h = torch.nn.functional.silu(g) * u
            if a2_dt == "fp8":
                hq, hs = q8(
                    h.bfloat16().contiguous(),
                    None,
                    ai.dtypes.fp8,
                    ai.dtypes.fp8_e8m0,
                    False,
                )
                h_dq = _dq_mx(hq, hs, fp8=True)
            else:
                hq, hs = ai.per_1x32_f4_quant(h.contiguous())
                h_dq = _dq_mx(hq, hs)
            ye = (h_dq * wts[ti, si].unsqueeze(-1)) @ w2_dq[e].t()
            out.index_add_(0, ti, ye)
        return out

    w1_ss = fp4_utils.e8m0_shuffle(w1_s.view(E * 2 * I, D // 32))
    w2_ss = fp4_utils.e8m0_shuffle(w2_s.view(E * D, I // 32))
    w1_sh, w2_sh = shuffle_weight(w1_q, (16, 16)), shuffle_weight(w2_q, (16, 16))
    if return_raw:
        return w1_sh, w2_sh, w1_ss, w2_ss, oracle, (w1_q, w2_q, w1_s, w2_s)
    return w1_sh, w2_sh, w1_ss, w2_ss, oracle


def _worker(rank: int, tp: int, init_m: str, full: bool) -> None:
    sys.modules["flydsl"] = None
    import torch.distributed as dist

    from aiter import dtypes
    from aiter.ops.asm import (
        TpAsmContext,
        TpMoeCall,
        quantize_moe_input,
        tp_moe_layer_asm,
    )

    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", init_m, world_size=tp, rank=rank, device_id=dev)
    gloo = dist.new_group(backend="gloo")
    sync = lambda: (torch.cuda.synchronize(dev), dist.barrier(group=gloo))

    def rrms(a, b) -> float:
        d, n = (a.float() - b.float()).pow(2).sum(), b.float().pow(2).sum()
        return float((d / n.clamp_min(1e-12)).sqrt().item())

    def alloc_epi(t_cnt: int, d_cnt: int, epi: str):
        is_add = epi.startswith("add_rmsnorm")
        rb = (
            torch.full((t_cnt, d_cnt), float("nan"), dtype=dtypes.bf16, device=dev)
            if is_add
            else None
        )
        if epi.endswith("_fp4"):
            ob = torch.full((t_cnt, d_cnt // 2), 0xFF, dtype=torch.uint8, device=dev)
            ob = ob.view(dtypes.fp4x2)
            sb = torch.full((t_cnt, d_cnt // 32), 0xFF, dtype=torch.uint8, device=dev)
            sb = sb.view(dtypes.fp8_e8m0)
        elif epi.endswith("_fp8"):
            ob = torch.full((t_cnt, d_cnt), 0x7F, dtype=torch.uint8, device=dev)
            ob = ob.view(dtypes.fp8)
            sb = torch.full((t_cnt, d_cnt // 32), 0xFF, dtype=torch.uint8, device=dev)
            sb = sb.view(dtypes.fp8_e8m0)
        else:
            ob = torch.full((t_cnt, d_cnt), float("nan"), dtype=dtypes.bf16, device=dev)
            sb = None
        return ob, rb, sb

    def check(out, ro, os_, moe, res, nw, epi, gm) -> None:
        is_add = epi.startswith("add_rmsnorm")
        is_fp4_o, is_fp8_o = epi.endswith("_fp4"), epi.endswith("_fp8")
        if is_fp4_o or is_fp8_o:
            assert os_ is not None and os_.shape == (moe.shape[0], moe.shape[1] // 32)
            assert bool((os_.view(torch.uint8) != 0xFF).all())
            out_f = _dq_mx(out, os_, fp8=is_fp8_o)
            assert bool(torch.isfinite(out_f).all())
        else:
            assert os_ is None and bool(torch.isfinite(out).all())
            out_f = out.float()
        sc = nw.float() + float(gm)
        norm = lambda z: z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + EPS) * sc
        if is_add:
            rr = moe + res.float()
            assert ro is not None and ro.dtype == dtypes.bf16
            assert bool(torch.isfinite(ro).all()) and rrms(ro, rr) <= 0.08
            ref_o, tol = norm(rr), (0.14 if is_fp4_o else (0.10 if is_fp8_o else 0.08))
        else:
            ref_o = moe if epi == "raw_bf16" else norm(moe)
            tol = 0.16 if is_fp4_o else 0.14
        assert rrms(out_f, ref_o) <= tol
        for buf in (out, *(() if os_ is None else (os_,))):
            bi = buf.contiguous().view(torch.uint8)
            peers = [torch.empty_like(bi) for _ in range(tp)]
            dist.all_gather(peers, bi)
            assert all(torch.equal(bi, p) for p in peers)

    try:
        for sname, E, k, D, i2, i4, a_dt, a2_dt, act, epi_cases in SHAPES:
            if sname in ("dsv41_flash", "dsv41_flash_a2fp8") and tp != 4:
                continue
            I = i2 if tp == 2 else i4
            odd = (16, 517) if sname in ("q38", "flash_next") else (256, 1021)
            med_t = 2048 if full else 1024
            toks = odd if full else (256, 517)
            w1, w2, w1_ss, w2_ss, oracle, raw_w = _setup(
                E, D, I, a_dt, act, tp, rank, dev, return_raw=True, a2_dt=a2_dt
            )
            ctx = TpAsmContext(gloo, dev, max(*toks, med_t), D, k, E, I)
            try:
                for T in toks:
                    gen = torch.Generator(device=dev).manual_seed(998 + T + D)
                    rn = lambda *s, g=gen: torch.randn(*s, generator=g, device=dev)
                    xa, res = rn(T, D).bfloat16(), (rn(T, D) * 0.5).bfloat16()
                    res[:, :2] = (res[:, :2].float() * 12.0).bfloat16()
                    vals, idx = torch.topk(rn(T, E), k, -1)
                    ids = idx.to(torch.int32).contiguous()
                    wts = torch.softmax(vals, -1).float().contiguous()
                    nw = (1.0 + 0.2 * rn(D)).bfloat16()
                    xb = (xa.float() * -0.7).bfloat16()
                    la, lb = oracle(xa, ids, wts), oracle(xb, ids, wts)
                    for t in (la, lb):
                        dist.all_reduce(t)
                    for epi, gm in epi_cases:
                        is_add = epi.startswith("add_rmsnorm")
                        is_norm = not epi.startswith("raw_bf16")
                        ob, rb, sb = alloc_epi(T, D, epi)
                        for t in (*ctx.p8_wins, *ctx.s8_wins, ctx.hq):
                            t.fill_(0xFF)
                        ctx.poison_ipc()
                        sync()
                        kw = {
                            "residual_out": rb,
                            "a_dtype": a_dt,
                            "a2_dtype": a2_dt,
                            "act": act,
                        }
                        ri, wi = (res if is_add else None), (nw if is_norm else None)
                        for xi, li in ((xa, la), (xb, lb)):
                            ca = (xi, ids, wts, w1, w2, w1_ss, w2_ss, ri, wi, EPS, gm)
                            r = tp_moe_layer_asm(TpMoeCall(*ca), ctx, epi, ob, sb, **kw)
                            ctx.check_error()
                            check(
                                r.out, r.residual_out, r.out_scale, li, res, nw, epi, gm
                            )
                            sync()

                # 1. Explicit pre-quantized (x_q, x_scale) + tile_m=32 medium-batch test
                gen_m = torch.Generator(device=dev).manual_seed(4099 + med_t + D)
                rnm = lambda *s, g=gen_m: torch.randn(*s, generator=g, device=dev)
                xm, resm = rnm(med_t, D).bfloat16(), (rnm(med_t, D) * 0.5).bfloat16()
                vm, im = torch.topk(rnm(med_t, E), k, -1)
                idsm = im.to(torch.int32).contiguous()
                wtsm = torch.softmax(vm, -1).float().contiguous()
                nwm = (1.0 + 0.2 * rnm(D)).bfloat16()
                lm = oracle(xm, idsm, wtsm)
                dist.all_reduce(lm)
                xmq, xms = quantize_moe_input(xm, a_dt)
                assert xmq.shape == (med_t, D // 2 if a_dt == "fp4" else D)
                assert xms.shape == (med_t, D // 32) and xms.is_contiguous()
                epi_m, gm_m = epi_cases[0]
                obm, rbm, sbm = alloc_epi(med_t, D, epi_m)
                rim = resm if epi_m.startswith("add_rmsnorm") else None
                wim = nwm if epi_m != "raw_bf16" else None
                pq_call = TpMoeCall(
                    xmq,
                    idsm,
                    wtsm,
                    w1,
                    w2,
                    w1_ss,
                    w2_ss,
                    rim,
                    wim,
                    EPS,
                    gm_m,
                    x_scale=xms,
                )
                from aiter.ops.asm.fmoe_tp_sdma import load_fmoe_tp_sdma_registry

                reg = load_fmoe_tp_sdma_registry()
                tms = [
                    tm_c
                    for tm_c in (32, 64)
                    if (tp, D, I, k, tm_c, a_dt, a2_dt, act, epi_m, int(gm_m), 0) in reg
                ]
                assert 64 in tms
                for tm_try in tms:
                    rm = tp_moe_layer_asm(
                        pq_call,
                        ctx,
                        epi_m,
                        obm,
                        sbm,
                        residual_out=rbm,
                        a_dtype=a_dt,
                        a2_dtype=a2_dt,
                        act=act,
                        tile_m=tm_try,
                    )
                    ctx.check_error()
                    check(
                        rm.out,
                        rm.residual_out,
                        rm.out_scale,
                        lm,
                        resm,
                        nwm,
                        epi_m,
                        gm_m,
                    )
                    sync()

                # 1b. GU-interleaved weights on k3 and dsv41_flash (auto-detected tag & explicit override)
                if sname in ("k3", "dsv41_flash", "dsv41_flash_a2fp8"):
                    from aiter.ops.shuffle import (
                        shuffle_scale_a16w4,
                        shuffle_weight_a16w4,
                    )

                    w1_q, w2_q, w1_s, w2_s = raw_w
                    w1_gu = shuffle_weight_a16w4(w1_q, 16, True)
                    w1s_gu = shuffle_scale_a16w4(w1_s.view(E * 2 * I, D // 32), E, True)
                    w2_gu = shuffle_weight_a16w4(w2_q, 16, False)
                    w2s_gu = shuffle_scale_a16w4(w2_s.view(E * D, I // 32), E, False)
                    epi_gu, gm_gu = epi_cases[0]
                    ri_gu = res if epi_gu.startswith("add_rmsnorm") else None
                    wi_gu = nw if epi_gu != "raw_bf16" else None
                    kw_gu = {"a_dtype": a_dt, "a2_dtype": a2_dt, "act": act}
                    for tm_gu in (32, 64):
                        ob_sep, rb_sep, sb_sep = alloc_epi(xa.shape[0], D, epi_gu)
                        c_sep = TpMoeCall(
                            xa, ids, wts, w1, w2, w1_ss, w2_ss, ri_gu, wi_gu, EPS, gm_gu
                        )
                        r_sep = tp_moe_layer_asm(
                            c_sep,
                            ctx,
                            epi_gu,
                            ob_sep,
                            sb_sep,
                            residual_out=rb_sep,
                            tile_m=tm_gu,
                            gu_interleave=False,
                            **kw_gu,
                        )
                        ctx.check_error()
                        sync()

                        ob_tag, rb_tag, sb_tag = alloc_epi(xa.shape[0], D, epi_gu)
                        c_tag = TpMoeCall(
                            xa,
                            ids,
                            wts,
                            w1_gu,
                            w2_gu,
                            w1s_gu,
                            w2s_gu,
                            ri_gu,
                            wi_gu,
                            EPS,
                            gm_gu,
                        )
                        r_tag = tp_moe_layer_asm(
                            c_tag,
                            ctx,
                            epi_gu,
                            ob_tag,
                            sb_tag,
                            residual_out=rb_tag,
                            tile_m=tm_gu,
                            **kw_gu,
                        )
                        ctx.check_error()
                        sync()
                        assert torch.equal(
                            r_tag.out.view(torch.uint8), r_sep.out.view(torch.uint8)
                        )

                        ob_exp, rb_exp, sb_exp = alloc_epi(xa.shape[0], D, epi_gu)
                        c_exp = TpMoeCall(
                            xa,
                            ids,
                            wts,
                            w1_gu.view(torch.uint8),
                            w2_gu.view(torch.uint8),
                            w1s_gu.view(torch.uint8),
                            w2s_gu.view(torch.uint8),
                            ri_gu,
                            wi_gu,
                            EPS,
                            gm_gu,
                            gu_interleave=True,
                        )
                        r_exp = tp_moe_layer_asm(
                            c_exp,
                            ctx,
                            epi_gu,
                            ob_exp,
                            sb_exp,
                            residual_out=rb_exp,
                            tile_m=tm_gu,
                            **kw_gu,
                        )
                        ctx.check_error()
                        sync()
                        assert torch.equal(
                            r_exp.out.view(torch.uint8), r_sep.out.view(torch.uint8)
                        )

                # 2. Epoch-wrap + >= 4 back-to-back unsynced replays (2-buffer ctrl without zero_)
                epi, gm = epi_cases[0]
                ob, rb, sb = alloc_epi(xa.shape[0], D, epi)
                kw = {
                    "residual_out": rb,
                    "a_dtype": a_dt,
                    "a2_dtype": a2_dt,
                    "act": act,
                }
                ri = res if epi.startswith("add_rmsnorm") else None
                wi = nw if epi != "raw_bf16" else None
                cg = TpMoeCall(xa, ids, wts, w1, w2, w1_ss, w2_ss, ri, wi, EPS, gm)
                if sname == "q38":
                    for ep0 in (0x7FFFFFFE, -2):
                        sync()
                        ctx.reset_epoch(ep0)
                        sync()
                        for _ in range(4):
                            r = tp_moe_layer_asm(cg, ctx, epi, ob, sb, **kw)
                            ctx.check_error()
                            check(
                                r.out, r.residual_out, r.out_scale, la, res, nw, epi, gm
                            )
                tp_moe_layer_asm(cg, ctx, epi, ob, sb, **kw)
                sync()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    tp_moe_layer_asm(cg, ctx, epi, ob, sb, **kw)
                xa.copy_((xa.float() * -0.6).bfloat16())
                res.copy_((res.float() * 0.8).bfloat16())
                lg2 = oracle(xa, ids, wts)
                dist.all_reduce(lg2)
                for buf in (b for b in (ob, rb) if b is not None):
                    buf.fill_(float("nan"))
                sync()
                for _ in range(5):
                    g.replay()
                ctx.check_error()
                check(ob, rb, sb, lg2, res, nw, epi, gm)
                sync()
                del g
            finally:
                ctx.close()
                sync()
            if sname == "q38":
                _check_s4_disjoint_slots(gloo, dev, 64, D, k, E, I)
                sync()
    finally:
        dist.destroy_process_group()
    assert sys.modules["flydsl"] is None


def test_zero_flydsl_import() -> None:
    c1 = (
        "import sys; sys.modules['flydsl']=None; "
        "from aiter.ops.asm import EPI_MODES, TpAsmArenaLease, TpMoeCall, TpMoeOut, quantize_moe_input, tp_moe_layer_asm; "
    )
    c2 = (
        "from aiter.ops.asm.fmoe_tp_sdma import load_fmoe_tp_sdma_registry as r; "
        "assert len(EPI_MODES)==10 and len(r())==370"
    )
    env = {**os.environ, "PYTHONPATH": f"{_REPO_ROOT}:{os.getenv('PYTHONPATH', '')}"}
    subprocess.run([sys.executable, "-c", f"{c1}{c2}"], check=True, env=env)


def test_gate0_host_bounds_and_policies() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    import aiter.ops.asm.fmoe_tp_sdma as mod

    assert mod._CTRL_LAYOUT_VERSION >= 2
    assert mod._CTRL_HRDY_BASE == 5120
    assert mod._CTRL_MAX_HRDY_TILES == 35840
    assert mod._CTRL_WORDS == 40960
    assert mod._CTRL_TOTAL_WORDS == 81920

    # Odd-engine filtering (ROCM-32598): 0xfffc keeps even bits >= 2; 0x4 -> [2]; 0x8 -> []
    assert mod._select_even_sdma_engines(0xFFFC)[0] == 2
    assert all(b % 2 == 0 for b in mod._select_even_sdma_engines(0xFFFC))
    assert mod._select_even_sdma_engines(0x4) == [2]
    assert mod._select_even_sdma_engines(0x8) == []

    # _open_sdma must fail closed when only odd SDMA engines exist
    fake_lib = SimpleNamespace(
        xs_open=lambda: 0,
        xs_node_for_gpu_id=lambda gid, hk: 0,
    )
    st = SimpleNamespace(queues=[], sdma_open=False, dev=torch.device("cpu"))
    with (
        patch.object(mod, "_hsakmt_lib", return_value=fake_lib),
        patch.object(mod, "_alloc_uncached", return_value=4096),
        patch.object(mod.os.path, "isdir", return_value=True),
        patch.object(mod.os, "listdir", return_value=["0"]),
        patch.object(
            mod,
            "_kfd_props",
            return_value={"node_to": 2, "recommended_sdma_engine_id_mask": 0x8},
        ),
        pytest.raises(RuntimeError, match="no even gfx950 SDMA engine"),
    ):
        mod._open_sdma(st, 0, 1, 100, [1, 2])

    # BM=32 auto-dispatch policy: 28*E default, flash_next (2560,256,10) up to 4096
    mk = lambda tm: (4, 3584, 384, 16, tm, "fp8", "situ", "add_rmsnorm", 0)
    reg = {mk(32): ("a.co", "a"), mk(64): ("b.co", "b")}
    assert mod._select_tile_m(224, 128, 3584, 384, 16, reg, mk, "auto") == 32
    assert mod._select_tile_m(225, 128, 3584, 384, 16, reg, mk, "auto") == 64
    mk_fn = lambda tm: (4, 2560, 256, 10, tm, "fp4", "silu", "add_rmsnorm", 0)
    reg_fn = {mk_fn(32): ("c.co", "c"), mk_fn(64): ("d.co", "d")}
    assert mod._select_tile_m(4096, 64, 2560, 256, 10, reg_fn, mk_fn, "auto") == 32
    assert mod._select_tile_m(4097, 64, 2560, 256, 10, reg_fn, mk_fn, "auto") == 64

    # HRDY capacity refusal
    with pytest.raises(ValueError, match="HRDY limit"):
        mod._select_tile_m(2, mod._CTRL_MAX_HRDY_TILES, 3584, 384, 16, reg, mk, 32)

    # 4 GiB P8 SRD overflow refusal on q38 at T=131072
    with (
        patch.object(mod.torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(mod._au, "get_gfx_from_device", return_value="gfx950"),
        patch.object(mod.dist, "get_rank", return_value=0),
        patch.object(mod.dist, "get_world_size", return_value=8),
        pytest.raises(ValueError, match="32-bit MUBUF limit"),
    ):
        mod.TpAsmContext(None, 0, 131072, 8192, 10, 64, 256)

    # P8 window trim: q38 uses 3 windows summing to 8192 (not 9216)
    assert (
        sum(
            max(w)
            for w in zip(*((w[0], w[1], sum(w[2:])) for w in mod._WIN_CFGS[8192]))
        )
        == 8192
    )

    # _resolve_gu_interleave priority: kw > TpMoeCall.gu_interleave > tensor tags > 0
    z = torch.zeros(1)
    w1_gui, w1_shuf_gui, w1s_gui = z.clone(), z.clone(), z.clone()
    w1_gui.gate_up_interleave = True
    w1_shuf_gui.aiter_shuffle_is_guinterleave = True
    w1s_gui.gate_up_interleave = True
    mk_call = lambda w1=None, w1s=None, gui=None: mod.TpMoeCall(
        z,
        z,
        z,
        z if w1 is None else w1,
        z,
        z if w1s is None else w1s,
        z,
        gu_interleave=gui,
    )
    assert mod._resolve_gu_interleave(mk_call(), {}) == 0
    assert mod._resolve_gu_interleave(mk_call(w1=w1_gui), {}) == 1
    assert mod._resolve_gu_interleave(mk_call(w1=w1_shuf_gui), {}) == 1
    assert mod._resolve_gu_interleave(mk_call(w1s=w1s_gui), {}) == 1
    assert mod._resolve_gu_interleave(mk_call(gui=True), {}) == 1
    assert mod._resolve_gu_interleave(mk_call(w1=w1_gui, gui=False), {}) == 0
    assert mod._resolve_gu_interleave(mk_call(gui=False), {"gu_interleave": True}) == 1
    assert (
        mod._resolve_gu_interleave(mk_call(gui=False), {"gate_up_interleave": True})
        == 1
    )
    assert (
        mod._resolve_gu_interleave(
            mk_call(gui=True), {"gu_interleave": False, "gate_up_interleave": True}
        )
        == 0
    )


def test_hardened_v2_validation_and_manifest(tmp_path) -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    import aiter.ops.asm.fmoe_tp_sdma as mod
    from aiter import dtypes
    from aiter.ops.asm import TpMoeCall, tp_moe_layer_asm

    # 1. Manifest layout_version mismatch & missing .co refusal
    mod.load_fmoe_tp_sdma_registry.cache_clear()
    d_v1 = tmp_path / "v1"
    d_v1.mkdir()
    (d_v1 / "fmoe_tp_sdma.csv").write_text(
        "world,model_dim,inter_dim,topk,tile_m,a_dtype,act,epi_mode,gemma,layout_version,sha256,knl_name,co_name\n"
        "2,8192,256,10,64,fp4,silu,add_rmsnorm,0,1,deadbeef,k,missing.co\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="layout_version=1"):
        mod.load_fmoe_tp_sdma_registry(str(d_v1))

    mod.load_fmoe_tp_sdma_registry.cache_clear()
    d_miss = tmp_path / "missing"
    d_miss.mkdir()
    (d_miss / "fmoe_tp_sdma.csv").write_text(
        "world,model_dim,inter_dim,topk,tile_m,a_dtype,act,epi_mode,gemma,layout_version,sha256,knl_name,co_name\n"
        "2,8192,256,10,64,fp4,silu,add_rmsnorm,0,2,deadbeef,k,missing.co\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing.co"):
        mod.load_fmoe_tp_sdma_registry(str(d_miss))
    mod.load_fmoe_tp_sdma_registry.cache_clear()

    # 2. Safe reset_epoch: refuses reset_ipc_flags=False; zeroes ipc_ptr[:_FLAG_B] when True
    memsets = []
    fake_hip = SimpleNamespace(
        hipMemset=lambda vp, val, sz: (memsets.append((vp.value, val, sz)), 0)[1]
    )
    ctx_fake = mod.TpAsmContext.__new__(mod.TpAsmContext)
    ctx_fake._closed = False
    ctx_fake._pkey = ("fake",)
    ctx_fake.device = torch.device("cpu")
    ctx_fake.device_idx = 0
    ctx_fake.group = None
    ctx_fake.slot_id = 0
    ctx_fake.model_dim, ctx_fake.topk, ctx_fake.inter_dim, ctx_fake.num_experts = (
        8192,
        10,
        256,
        64,
    )
    ctx_fake.max_tokens = 16
    ctx_fake._st = SimpleNamespace(
        ipc_ptr=0x10000,
        ctrl=torch.ones(16, dtype=torch.int32),
        err=torch.ones(4, dtype=torch.int32),
        epoch=torch.tensor([9], dtype=torch.int32),
        refcount=1,
        sdma_open=False,
        queues=[],
        opened=[],
        quiet=0,
        send_ptr=0,
    )
    with pytest.raises(ValueError, match="reset_ipc_flags=True"):
        ctx_fake.reset_epoch(0, reset_ipc_flags=False)
    with (
        patch.object(mod, "_hip_ext", return_value=fake_hip),
        patch.object(mod.torch.cuda, "synchronize", return_value=None),
    ):
        ctx_fake.reset_epoch(0)
    assert memsets == [(0x10000, 0, mod._FLAG_B)]
    assert int(ctx_fake._st.ctrl.sum().item()) == 0
    assert int(ctx_fake._st.err.sum().item()) == 0
    assert int(ctx_fake._st.epoch.item()) == 0

    # 3. Caller validation: bad topk_ids shape, bad out dtype, overlapping out/out_scale
    t, d, k, e, i = 4, 8192, 10, 64, 256
    x = torch.empty((t, d), dtype=dtypes.bf16)
    ids_ok = torch.zeros((t, k), dtype=torch.int32)
    ids_bad = torch.zeros((t - 1, k), dtype=torch.int32)
    wts = torch.ones((t, k), dtype=torch.float32)
    w1 = torch.empty((e, 2 * i, d // 2), dtype=torch.uint8)
    w2 = torch.empty((e, d, i // 2), dtype=torch.uint8)
    w1s = torch.empty((e, 2 * i, d // 32), dtype=torch.uint8)
    w2s = torch.empty((e, d, i // 32), dtype=torch.uint8)
    nw = torch.ones((d,), dtype=dtypes.bf16)

    with pytest.raises(ValueError, match="topk_ids must be contiguous"):
        tp_moe_layer_asm(
            TpMoeCall(x, ids_bad, wts, w1, w2, w1s, w2s, norm_weight=nw),
            ctx_fake,
            "raw_bf16",
        )
    out_u8 = torch.empty((t, d), dtype=torch.uint8)
    with pytest.raises(ValueError, match="invalid bf16 out"):
        tp_moe_layer_asm(
            TpMoeCall(x, ids_ok, wts, w1, w2, w1s, w2s, norm_weight=nw),
            ctx_fake,
            "raw_bf16",
            out=out_u8,
        )
    backing = torch.empty((t, d // 2), dtype=torch.uint8)
    out_fp4 = backing.view(dtypes.fp4x2)
    sc_overlap = (
        backing.view(-1)[: t * (d // 32)].view(t, d // 32).view(dtypes.fp8_e8m0)
    )
    with pytest.raises(ValueError, match="must not overlap"):
        tp_moe_layer_asm(
            TpMoeCall(x, ids_ok, wts, w1, w2, w1s, w2s, residual=x, norm_weight=nw),
            ctx_fake,
            "add_rmsnorm_fp4",
            out=out_fp4,
            out_scale=sc_overlap,
        )

    # 3b. raw_bf16_sp & add_rmsnorm_fp4_shuf host validation + prepare_downstream_mx_inputs
    assert mod.sp_pad_rows(19, 2560, 4) == (32, 128)
    assert mod.sp_pad_rows(517, 4096, 4) == (160, 640)
    with pytest.raises(ValueError, match="out_scale_shuffled=True"):
        tp_moe_layer_asm(
            TpMoeCall(x, ids_ok, wts, w1, w2, w1s, w2s, residual=x, norm_weight=nw),
            ctx_fake,
            "add_rmsnorm",
            out_scale_shuffled=True,
        )
    sc_plain_t = torch.empty((t, d // 32), dtype=dtypes.fp8_e8m0)
    sc_shuf_t = torch.empty((256, d // 32), dtype=dtypes.fp8_e8m0)
    q_pass, s_pass = mod.prepare_downstream_mx_inputs(
        out_fp4, sc_shuf_t, "fp4", scale_shuffled=True
    )
    assert q_pass.data_ptr() == out_fp4.data_ptr()
    assert s_pass.data_ptr() == sc_shuf_t.data_ptr()
    with pytest.raises(ValueError, match="invalid out or out_scale"):
        tp_moe_layer_asm(
            TpMoeCall(x, ids_ok, wts, w1, w2, w1s, w2s, residual=x, norm_weight=nw),
            ctx_fake,
            "add_rmsnorm_fp4_shuf",
            out=out_fp4,
            out_scale=sc_plain_t,
        )

    # 4. Use-after-close refusal
    ctx_fake._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        tp_moe_layer_asm(
            TpMoeCall(x, ids_ok, wts, w1, w2, w1s, w2s), ctx_fake, "raw_bf16"
        )
    with pytest.raises(RuntimeError, match="closed"):
        ctx_fake.check_error()
    with pytest.raises(RuntimeError, match="closed"):
        ctx_fake.acquire_arena(1)


def _check_s4_disjoint_slots(gloo, dev, T, D, k, E, I) -> None:
    from aiter.ops.asm import TpAsmContext

    ctx0 = TpAsmContext(gloo, dev, T, D, k, E, I, slot_id=0)
    try:
        with ctx0.acquire_arena(1) as ctx1:
            assert ctx0.slot_id == 0 and ctx1.slot_id == 1
            ptrs0 = [
                ctx0.ipc_ptr,
                ctx0.send_ptr,
                ctx0.ctrl.data_ptr(),
                ctx0.epoch.data_ptr(),
                ctx0.err.data_ptr(),
                ctx0.hq.data_ptr(),
                ctx0.hss.data_ptr(),
                ctx0.s_ids.data_ptr(),
                ctx0.s_exp.data_ptr(),
                ctx0.s_w.data_ptr(),
                ctx0.n_val.data_ptr(),
                ctx0.handles.data_ptr(),
                *(t.data_ptr() for t in ctx0.p8_wins),
                *(t.data_ptr() for t in ctx0.s8_wins),
                *((ctx0.sort_ws.data_ptr(),) if ctx0.sort_ws.numel() else ()),
            ]
            ptrs1 = [
                ctx1.ipc_ptr,
                ctx1.send_ptr,
                ctx1.ctrl.data_ptr(),
                ctx1.epoch.data_ptr(),
                ctx1.err.data_ptr(),
                ctx1.hq.data_ptr(),
                ctx1.hss.data_ptr(),
                ctx1.s_ids.data_ptr(),
                ctx1.s_exp.data_ptr(),
                ctx1.s_w.data_ptr(),
                ctx1.n_val.data_ptr(),
                ctx1.handles.data_ptr(),
                *(t.data_ptr() for t in ctx1.p8_wins),
                *(t.data_ptr() for t in ctx1.s8_wins),
                *((ctx1.sort_ws.data_ptr(),) if ctx1.sort_ws.numel() else ()),
            ]
            assert all(ptrs0) and all(ptrs1)
            assert set(ptrs0).isdisjoint(set(ptrs1))
    finally:
        ctx0.close()


@pytest.mark.parametrize(("tp", "full"), [(2, True), (4, False)])
def test_fmoe_tp_sdma_asm(tp: int, full: bool) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < tp:
        pytest.skip(f"requires >= {tp} GPUs")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0].lower()
    if arch != "gfx950":
        pytest.skip("fmoe_tp_sdma requires gfx950")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        init = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    mp.spawn(_worker, args=(tp, init, full), nprocs=tp, join=True)


def _wave2_worker(rank: int, world: int, init: str) -> None:
    import torch.distributed as dist

    import aiter
    from aiter import dtypes

    sys.modules["flydsl"] = None
    os.environ["AITER_USE_CK_MOE_SORTING"] = "1"
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl", init_method=init, world_size=world, rank=rank, device_id=dev
    )
    gloo = dist.new_group(backend="gloo")
    sync = torch.cuda.synchronize
    try:
        from aiter.ops.asm import (
            TpAsmContext,
            TpMoeCall,
            prepare_downstream_mx_inputs,
            sp_pad_rows,
            tp_moe_layer_asm,
        )
        from aiter.ops.shuffle import shuffle_weight
        from aiter.utility import fp4_utils

        shapes = [
            ("q38", 8192, 256, 10, 64, False),
            ("v4_flash", 4096, 256, 6, 64, True),
            ("flash_next", 2560, 384 if world == 2 else 256, 10, 64, True),
        ]
        ts_test = [19, 512, 517, 1021, 4096]
        max_t = max(ts_test)
        for s_idx, (sname, D, I, k, E, has_sp) in enumerate(shapes):
            ctx = TpAsmContext(gloo, dev, max_t, D, k, E, I, slot_id=s_idx)
            try:
                g = torch.Generator(device="cuda").manual_seed(120 + rank)
                w1 = torch.randint(
                    0,
                    256,
                    (E, 2 * I, D // 2),
                    device=dev,
                    dtype=torch.uint8,
                    generator=g,
                ).view(dtypes.fp4x2)
                w2 = torch.randint(
                    0, 256, (E, D, I // 2), device=dev, dtype=torch.uint8, generator=g
                ).view(dtypes.fp4x2)
                w1s = torch.randint(
                    121,
                    124,
                    (E, 2 * I, D // 32),
                    device=dev,
                    dtype=torch.uint8,
                    generator=g,
                ).view(dtypes.fp8_e8m0)
                w2s = torch.randint(
                    121,
                    124,
                    (E, D, I // 32),
                    device=dev,
                    dtype=torch.uint8,
                    generator=g,
                ).view(dtypes.fp8_e8m0)
                # Downstream GEMM weight (N=256, K=D) in MXFP4 preshuffled format
                n_gemm = 256
                gw_raw = torch.randint(
                    0, 256, (n_gemm, D // 2), device=dev, dtype=torch.uint8, generator=g
                ).view(dtypes.fp4x2)
                gws_raw = torch.randint(
                    122,
                    129,
                    (n_gemm, D // 32),
                    device=dev,
                    dtype=torch.uint8,
                    generator=g,
                ).view(dtypes.fp8_e8m0)
                gw = shuffle_weight(gw_raw, layout=(16, 16))
                gws = fp4_utils.e8m0_shuffle(gws_raw)

                for T in ts_test:
                    g_in = torch.Generator(device="cuda").manual_seed(700 + T + rank)
                    xa = (
                        torch.randn(
                            (T, D), device=dev, dtype=dtypes.bf16, generator=g_in
                        )
                        * 0.25
                    )
                    res = (
                        torch.randn(
                            (T, D), device=dev, dtype=dtypes.bf16, generator=g_in
                        )
                        * 0.25
                    )
                    nw = (
                        torch.rand((D,), device=dev, dtype=dtypes.bf16, generator=g_in)
                        * 0.5
                        + 0.75
                    )
                    ids = (
                        torch.topk(
                            torch.randn((T, E), device=dev, generator=g_in),
                            k,
                            dim=-1,
                        )
                        .indices.to(torch.int32)
                        .contiguous()
                    )
                    wts = torch.softmax(
                        torch.randn(
                            (T, k), device=dev, dtype=torch.float32, generator=g_in
                        ),
                        dim=-1,
                    )
                    call = TpMoeCall(
                        xa, ids, wts, w1, w2, w1s, w2s, residual=res, norm_weight=nw
                    )

                    # 1. Verify add_rmsnorm_fp4_shuf byte-exact vs fp4_utils.e8m0_shuffle
                    _ = tp_moe_layer_asm(call, ctx, "add_rmsnorm_fp4")
                    ctx.check_error()
                    sync()
                    out_p = tp_moe_layer_asm(call, ctx, "add_rmsnorm_fp4")
                    ctx.check_error()
                    sync()
                    t_pad = ((T + 255) // 256) * 256
                    s_cols = (((D // 32) + 7) // 8) * 8
                    sc_shuf_buf = torch.full(
                        (t_pad, s_cols), 0xAA, device=dev, dtype=torch.uint8
                    ).view(dtypes.fp8_e8m0)
                    out_s = tp_moe_layer_asm(
                        call,
                        ctx,
                        "add_rmsnorm_fp4",
                        out_scale=sc_shuf_buf,
                        out_scale_shuffled=True,
                    )
                    ctx.check_error()
                    sync()

                    q_ref, sc_ref = prepare_downstream_mx_inputs(
                        out_p.out, out_p.out_scale, "fp4", scale_shuffled=False
                    )
                    q_shuf, sc_shuf = prepare_downstream_mx_inputs(
                        out_s.out, out_s.out_scale, "fp4", scale_shuffled=True
                    )
                    assert sc_shuf.data_ptr() == sc_shuf_buf.data_ptr()

                    if torch.equal(out_s.residual_out, out_p.residual_out):
                        assert torch.equal(
                            out_s.out.view(torch.uint8), out_p.out.view(torch.uint8)
                        ), f"{sname} T={T} out_q mismatch"
                        assert torch.equal(
                            sc_shuf.view(torch.uint8), sc_ref.view(torch.uint8)
                        ), f"{sname} T={T} out_scale byte mismatch"

                        gemm_ref = aiter.gemm_a4w4(
                            q_ref, gw, sc_ref, gws, None, dtypes.bf16, bpreshuffle=True
                        )
                        gemm_shuf = aiter.gemm_a4w4(
                            q_shuf,
                            gw,
                            sc_shuf,
                            gws,
                            None,
                            dtypes.bf16,
                            bpreshuffle=True,
                        )
                        assert torch.equal(
                            gemm_ref, gemm_shuf
                        ), f"{sname} T={T} gemm_a4w4 not bit-identical"
                    else:
                        assert (
                            sname == "flash_next" and world == 2
                        ), f"{sname} TP={world} T={T} unexpected residual_out diff"
                        gemm_shuf = aiter.gemm_a4w4(
                            q_shuf,
                            gw,
                            sc_shuf,
                            gws,
                            None,
                            dtypes.bf16,
                            bpreshuffle=True,
                        )
                        assert torch.isfinite(gemm_shuf).all()

                    # 2. Verify raw_bf16_sp ragged & poisoned-tail correctness
                    if has_sp:
                        l_rows, _ = sp_pad_rows(T, D, world)
                        sp_buf = torch.full(
                            (l_rows, D), 777.0, device=dev, dtype=dtypes.bf16
                        )
                        out_raw = tp_moe_layer_asm(call, ctx, "raw_bf16")
                        ctx.check_error()
                        out_sp = tp_moe_layer_asm(call, ctx, "raw_bf16_sp", out=sp_buf)
                        ctx.check_error()
                        sync()

                        r0 = out_sp.row_start
                        vr = out_sp.valid_rows
                        assert vr == max(0, min(l_rows, T - r0))
                        if vr > 0:
                            sp_f = out_sp.out[:vr].float()
                            raw_f = out_raw.out[r0 : r0 + vr].float()
                            assert torch.isfinite(sp_f).all()
                            sc_n = raw_f.abs().max().clamp_min(1.0)
                            rel = float(
                                ((sp_f - raw_f) / sc_n).norm()
                                / (raw_f / sc_n).norm().clamp_min(1e-6)
                            )
                            assert (
                                rel < 0.12
                            ), f"{sname} T={T} raw_bf16_sp rel diff vs raw_bf16 too high: {rel:.4f}"
                        if vr < l_rows:
                            assert torch.all(
                                out_sp.out[vr:] == 777.0
                            ), f"{sname} T={T} raw_bf16_sp clobbered tail"
            finally:
                ctx.close()
                sync()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp", [2, 4])
def test_fmoe_tp_sdma_wave2_sp_and_shuf_scale(tp: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < tp:
        pytest.skip(f"requires >= {tp} GPUs")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0].lower()
    if arch != "gfx950":
        pytest.skip("fmoe_tp_sdma requires gfx950")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        init = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    mp.spawn(_wave2_worker, args=(tp, init), nprocs=tp, join=True)
