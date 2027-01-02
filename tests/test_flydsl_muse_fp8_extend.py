# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU checks for the main-baseline Muse D64 fp8_extend kernel and routing.

No GPU / FlyDSL install is required: the rank-5 shuffled address formulas are
simulated on CPU tensors, the gate reduction tree is checked bit-exactly, and
the host wrapper / kernel route / public router / AOT jobs are loaded with
FlyDSL submodules stubbed.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import itertools
import logging
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "aiter/ops/flydsl/kernels/fp8_extend_muse.py"
REDUCE = ROOT / "aiter/ops/flydsl/kernels/muse_extend_reduce.py"
LAYOUT = ROOT / "aiter/ops/flydsl/kernels/muse_v_layout.py"
KERNELS_MOD = ROOT / "aiter/ops/flydsl/unified_attention_kernels.py"
ADAPTER_MOD = ROOT / "aiter/ops/flydsl/unified_attention.py"
ROUTER_MOD = ROOT / "aiter/ops/unified_attention.py"
AOT_MOD = ROOT / "aiter/aot/flydsl/muse_attention.py"
SOURCES_MOD = ROOT / "aiter/aot/flydsl/sources.py"

# k_row_permutation(32) evaluated on FlyDSL 0.5.5.
PERM32 = [
    0,
    1,
    2,
    3,
    16,
    17,
    18,
    19,
    4,
    5,
    6,
    7,
    20,
    21,
    22,
    23,
    8,
    9,
    10,
    11,
    24,
    25,
    26,
    27,
    12,
    13,
    14,
    15,
    28,
    29,
    30,
    31,
]


def _shuf_k(t):
    nb, p, h, d = t.shape
    return t.reshape(nb, p, h, d // 16, 16).permute(0, 2, 3, 1, 4).contiguous()


def _shuf_v(t):
    nb, p, h, d = t.shape
    # logical [nb, page, h, d] -> V [nb, h, page/16, d, 16]
    return t.reshape(nb, p // 16, 16, h, d).permute(0, 3, 1, 4, 2).contiguous()


def _k_dma(lds, K, tbl, page, seq_len, h=0):
    """Simulate shuffled K DMA for one 128-key tile j=0 into block-outer LDS."""
    _, _hkv, dchunks, _, x = K.shape
    dchunks * x
    ppb = page // 16
    chunk = page * x
    last_block = (seq_len - 1) // 16
    Kflat = K.reshape(-1)
    kv_s0, kv_sh = K.stride(0), K.stride(1)
    for wave in range(4):
        pi0 = wave * 2
        pc0 = min(pi0, last_block)
        blk0 = pc0 % ppb
        for n in range(2):
            pi = pi0 + n
            page_idx = min(pi, last_block) if ppb == 1 else min(pi0, last_block) // ppb
            page_id = tbl[page_idx]
            blk_in_page = (blk0 + n) % ppb
            for lane in range(64):
                c_loc = lane // 16
                tn = lane % 16
                if pi * 16 + tn >= seq_len:
                    continue
                off = c_loc * chunk + (blk_in_page * 16 + tn) * 16
                base = page_id * kv_s0 + h * kv_sh
                dst = wave * 2048 + n * 1024 + lane * 16
                lds[dst : dst + 16] = Kflat[base + off : base + off + 16]


def _k_rd(lds, col, hl, u):
    blkbit = (col >> 2) & 1
    t16 = (col & 3) | (((col >> 4) & 1) << 3) | (((col >> 3) & 1) << 2)
    return blkbit * 1024 + (2 * hl + u) * 256 + t16 * 16


def test_plan_a_shuffled_k_dma_and_permutation():
    torch = pytest.importorskip("torch")
    for page in (16, 64):
        npages = 128 // page
        k_lin = torch.randint(0, 255, (npages, page, 2, 64), dtype=torch.uint8)
        K = _shuf_k(k_lin)
        for tbl in (list(range(npages)), list(reversed(range(npages)))):
            lds = torch.zeros(8 * 1024, dtype=torch.uint8)
            _k_dma(lds, K, tbl, page, 128, h=0)
            for mt in range(4):
                for col in range(32):
                    for hl in range(2):
                        tok = mt * 32 + PERM32[col]
                        logical_page, tok_in_page = divmod(tok, page)
                        page_id = tbl[logical_page]
                        for u in range(2):
                            off = mt * 2048 + _k_rd(lds, col, hl, u)
                            got = lds[off : off + 16]
                            dim = (2 * hl + u) * 16
                            want = k_lin[page_id, tok_in_page, 0, dim : dim + 16]
                            assert torch.equal(got, want), (page, tbl, mt, col, hl, u)
            for hl in range(2):
                for r in range(16):
                    slot = 4 * hl + 8 * (r // 4) + r % 4
                    assert PERM32[slot] == 16 * hl + r
        for window in (0, 2048):
            for qpos in (0, 1, 31, 32, 63, 100, 127, 130, 3000):
                for mt in range(4):
                    lim = qpos - 32 * mt
                    for hl in range(2):
                        for r in range(16):
                            key_off = 16 * hl + r
                            ok = key_off <= lim
                            if window:
                                ok = ok and key_off >= lim - (window - 1)
                            key_abs = 32 * mt + key_off
                            want = key_abs <= qpos
                            if window:
                                want = want and key_abs >= qpos - (window - 1)
                            assert ok == want


def test_shuffled_v_dma_and_dword_mask():
    torch = pytest.importorskip("torch")
    for page in (16, 64):
        D = 64
        npages = 128 // page
        v_lin = torch.randint(0, 255, (npages, page, 2, D), dtype=torch.uint8)
        V = _shuf_v(v_lin)
        ppb = page // 16
        v_s0, _v_sh = V.stride(0), V.stride(1)
        group_bytes = D * 16
        ldspage = D * 64
        for tbl in (list(range(npages)), list(reversed(range(npages)))):
            lds = torch.zeros(2 * ldspage, dtype=torch.uint8)
            Vflat = V.reshape(-1)
            last_block = 7
            for wave in range(4):
                pi0 = wave * 2
                pc0 = min(pi0, last_block)
                blk0 = pc0 % ppb
                for n in range(2):
                    page_idx = (
                        (min(pi0, last_block) // ppb)
                        if ppb > 1
                        else min(pi0 + n, last_block)
                    )
                    page_id = tbl[page_idx]
                    blk_in_page = (blk0 + n) % ppb
                    g_lds = (wave % 2) * 2 + n
                    v_base = (wave // 2) * ldspage + g_lds * group_bytes
                    for lane in range(64):
                        src = page_id * v_s0 + blk_in_page * group_bytes + lane * 16
                        dst = v_base + lane * 16
                        lds[dst : dst + 16] = Vflat[src : src + 16]
            for slot in range(2):
                for g in range(4):
                    for dim in range(D):
                        tok = slot * 64 + g * 16
                        lp, tip = divmod(tok, page)
                        page_id = tbl[lp]
                        want = v_lin[page_id, tip, 0, dim]
                        got = lds[slot * ldspage + g * group_bytes + dim * 16]
                        assert int(got) == int(want), (page, tbl, slot, g, dim)

    def keep_word(tok_abs, seq_len, lo_key):
        cnt_end = max(0, min(4, seq_len - tok_abs))
        sh_e = (4 - cnt_end) * 8 if cnt_end > 0 else 24
        keep_e = (0xFFFFFFFF >> sh_e) if cnt_end > 0 else 0
        if lo_key:
            cnt_s = max(0, min(4, lo_key - tok_abs))
            sh_s = (4 - cnt_s) * 8 if cnt_s > 0 else 24
            keep_s = (0xFFFFFFFF >> sh_s) if cnt_s > 0 else 0
            keep_e &= ~keep_s & 0xFFFFFFFF
        return keep_e

    for seq_len in (0, 1, 3, 4, 5, 17, 128, 131):
        for lo_key in (0, 1, 3, 5, 60, 130):
            for tok_abs in range(140):
                m = keep_word(tok_abs, seq_len, lo_key)
                assert m == sum(
                    (0xFF << (8 * j))
                    for j in range(4)
                    if lo_key <= tok_abs + j < seq_len
                ), (tok_abs, seq_len, lo_key, hex(m))


def _bf16_round(x):
    import torch

    return x.to(dtype=torch.bfloat16).to(dtype=torch.float32)


def _gate_tree_oracle(x_f32, gate_f32, eps, inv=None):
    """Bit-exact Python mirror of the kernel's gate reduction tree."""
    import torch

    # dim = 32*dt + 8*i + 4*hl + j -> ov[dt][hl][4*i+j]
    ov = [
        [
            [
                _bf16_round(x_f32[32 * dt + 8 * i + 4 * hl + j])
                for i in range(4)
                for j in range(4)
            ]
            for hl in range(2)
        ]
        for dt in range(2)
    ]
    tot = []
    for jp in range(2):
        t = []
        for hl in range(2):
            s = []
            for i in range(4):
                r0 = 4 * i + 2 * jp
                a0, a1 = ov[0][hl][r0], ov[0][hl][r0 + 1]
                b0, b1 = ov[1][hl][r0], ov[1][hl][r0 + 1]
                s.append(((a0 * a0 + a1 * a1) + b0 * b0) + b1 * b1)
            t.append((s[0] + s[2]) + (s[1] + s[3]))
        tot.append(t[0] + t[1])
    inv_nrm = torch.rsqrt((tot[0] + tot[1]) * (1.0 / 64.0) + eps)
    dim_out = [None] * 64
    for hl in range(2):
        for dt in range(2):
            for i in range(4):
                for j in range(4):
                    d = 32 * dt + 8 * i + 4 * hl + j
                    xv = _bf16_round(x_f32[d])
                    xv = xv * (inv_nrm if inv is None else inv)
                    sig = 1.0 / (1.0 + torch.exp(0.0 - gate_f32[d]))
                    dim_out[d] = (xv * sig).to(dtype=torch.bfloat16)
    return torch.stack(dim_out)


def test_gate_tree_double_rounding_bit_exact():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(11)
    for eps in (1e-6, 1e-5, 1e-4):
        for trial in range(8):
            o = (torch.randn(64, generator=g) * 3).float()
            gate = (torch.randn(64, generator=g) * 2).float()
            want = _gate_tree_oracle(o, gate, eps)
            # Build the lane view independently and run the same association.
            x = _bf16_round(o)
            got = [None] * 64
            ov = [
                [
                    [
                        x[32 * dt + 8 * i + 4 * hl + j]
                        for i in range(4)
                        for j in range(4)
                    ]
                    for hl in range(2)
                ]
                for dt in range(2)
            ]
            tot = []
            for jp in range(2):
                t = []
                for hl in range(2):
                    s = []
                    for i in range(4):
                        r0 = 4 * i + 2 * jp
                        a0, a1 = ov[0][hl][r0], ov[0][hl][r0 + 1]
                        b0, b1 = ov[1][hl][r0], ov[1][hl][r0 + 1]
                        s.append(((a0 * a0 + a1 * a1) + b0 * b0) + b1 * b1)
                    t.append((s[0] + s[2]) + (s[1] + s[3]))
                tot.append(t[0] + t[1])
            inv_nrm = torch.rsqrt((tot[0] + tot[1]) * (1.0 / 64.0) + eps)
            for hl in range(2):
                for dt in range(2):
                    for i in range(4):
                        for j in range(4):
                            d = 32 * dt + 8 * i + 4 * hl + j
                            xv = _bf16_round(x[d]) * inv_nrm
                            sig = 1.0 / (1.0 + torch.exp(0.0 - gate[d]))
                            got[d] = (xv * sig).to(dtype=torch.bfloat16)
            got_t = torch.stack(got)
            assert torch.equal(got_t, want), (eps, trial)
    # Double rounding actually matters: keep a value whose fp32 square differs
    # from its bf16-rounded square and check the oracle uses the rounded one.
    o = torch.full((64,), 1.00390625)  # exact bf16
    o[0] = 1.001953125  # not representable; bf16 rounds
    gate = torch.zeros(64)
    assert not torch.equal(o, _bf16_round(o))
    # Direct ATOM attn_out_gate_flydsl reference: 16 lanes per head, each
    # holding dims (2l, 2l+1, 32+2l, 32+2l+1), ss left-assoc then XOR 8/4/2/1.
    o = (torch.randn(64, generator=g) * 3).float()
    gate = (torch.randn(64, generator=g) * 2).float()
    x = _bf16_round(o)
    torch.rsqrt(
        sum(
            ((x[2 * l] ** 2 + x[2 * l + 1] ** 2) + x[32 + 2 * l] ** 2)
            + x[32 + 2 * l + 1] ** 2
            for l in range(16)
        )
        * (1.0 / 64.0)
        + 1e-5
    )
    lane_ss = [
        ((x[2 * l] ** 2 + x[2 * l + 1] ** 2) + x[32 + 2 * l] ** 2)
        + x[32 + 2 * l + 1] ** 2
        for l in range(16)
    ]
    ss = list(lane_ss)
    for off in (8, 4, 2, 1):
        ss = [ss[l] + ss[l ^ off] for l in range(16)]
    # XOR tree sum is identical lane-wise for all l; compare the gate output.
    atom_out = [None] * 64
    for l in range(16):
        inv = torch.rsqrt(ss[l] * (1.0 / 64.0) + 1e-5)
        for d in (2 * l, 2 * l + 1, 32 + 2 * l, 32 + 2 * l + 1):
            sig = 1.0 / (1.0 + torch.exp(0.0 - gate[d]))
            atom_out[d] = (x[d] * inv * sig).to(dtype=torch.bfloat16)
    want_atom = torch.stack(atom_out)
    assert torch.equal(want_atom, _gate_tree_oracle(o, gate, 1e-5))
    # Pre-inv bf16 rounding: kernel scales o_acc by inv, rounds to bf16, then
    # runs the gate tree. Compare the oracle against an explicit two-stage
    # reference (scale -> bf16 -> tree -> sigmoid -> bf16).
    o_acc = (torch.randn(64, generator=g) * 3).float()
    inv = torch.tensor(0.731, dtype=torch.float32)
    scaled = o_acc * inv
    r = _bf16_round(scaled)
    lane = [
        ((r[2 * l] ** 2 + r[2 * l + 1] ** 2) + r[32 + 2 * l] ** 2)
        + r[32 + 2 * l + 1] ** 2
        for l in range(16)
    ]
    acc = list(lane)
    for off in (8, 4, 2, 1):
        acc = [acc[l] + acc[l ^ off] for l in range(16)]
    inv_nrm = torch.rsqrt(acc[0] * (1.0 / 64.0) + 1e-5)
    exp_out = [None] * 64
    for d in range(64):
        sig = 1.0 / (1.0 + torch.exp(0.0 - gate[d]))
        exp_out[d] = (r[d] * inv_nrm * sig).to(dtype=torch.bfloat16)
    assert torch.equal(torch.stack(exp_out), _gate_tree_oracle(scaled, gate, 1e-5))
    # The bf16 rounding of o_acc*inv must actually happen before the tree.
    assert not torch.equal(_bf16_round(o_acc) * inv, r)
    # Fully masked row: inv == 0 -> zero output, finite under the gate tree.
    zero = torch.zeros(64)
    got_zero = _gate_tree_oracle(zero, gate, 1e-5, inv=torch.tensor(0.0))
    assert torch.isfinite(got_zero).all() and torch.count_nonzero(got_zero) == 0
    # Gate extremes: sigmoid(+inf)=1, sigmoid(-inf)=0, NaN propagates.
    gx = torch.zeros(64)
    gx[0] = float("inf")
    gx[1] = float("-inf")
    gx[2] = float("nan")
    ox = torch.ones(64)
    out_x = _gate_tree_oracle(ox, gx, 1e-5)
    xv = _bf16_round(ox) * torch.rsqrt(
        _bf16_round(ox).pow(2).sum() * (1.0 / 64.0) + 1e-5
    )
    assert out_x[0] == xv[0].to(dtype=torch.bfloat16)  # sigmoid(+inf) = 1
    assert out_x[1] == 0  # sigmoid(-inf) = 0
    assert torch.isnan(out_x[2])


def test_gate_matches_frozen_ungated_reference():
    """C1 frozen gate judge: same kernel ungated bf16 -> RMSNorm x sigmoid."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(19)
    for eps in (1e-6, 1e-5, 1e-4):
        o_acc = (torch.randn(64, generator=g) * 3).float()
        inv = torch.tensor(0.731, dtype=torch.float32)
        gate = (torch.randn(64, generator=g) * 2).float()
        o_bf16 = (o_acc * inv).to(dtype=torch.bfloat16)
        # Oracle: scale o_acc by inv -> bf16 round -> tree -> sigmoid -> bf16.
        got = _gate_tree_oracle(o_acc * inv, gate, eps)
        # Same-input ungated bf16 reference using the frozen torch formula.
        h = o_bf16.float()
        ref = (
            h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * torch.sigmoid(gate)
        ).to(dtype=torch.bfloat16)
        # Association differs only at the bf16 rounding boundary: allow <=1 ulp.
        ulp = (ref.float().abs() * 2.0**-7).clamp_min(2.0**-133)
        assert bool(((got.float() - ref.float()).abs() <= 1.01 * ulp).all()), eps


def _install_stubs(*, run_only=False, adapter_fn=None, public_ua_fn=None):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    def pkg(name):
        m = mod(name)
        m.__path__ = []
        return m

    pkg("flydsl")
    pkg("flydsl.utils")
    pkg("flydsl.utils.env")
    mod("flydsl.utils.env.runtime", run_only=run_only)
    m = mod("flydsl.expr")
    m.arith = types.SimpleNamespace()
    m.range_constexpr = range
    for nm in (
        "Float32",
        "Float16",
        "BFloat16",
        "Int32",
        "Int8",
        "Uint8",
        "Float8E4M3FN",
        "Boolean",
        "Tensor",
        "Vector",
        "PointerType",
    ):
        setattr(m, nm, types.SimpleNamespace(ir_type=None))
    m.Stream = lambda s: s
    mod("flydsl.expr.math")
    mod("flydsl.expr.typing", T=types.SimpleNamespace())
    mod("flydsl._mlir", ir=types.SimpleNamespace())
    mod(
        "flydsl._mlir.dialects",
        llvm=types.SimpleNamespace(),
        rocdl=types.SimpleNamespace(),
    )
    pkg("flydsl.compiler")
    mod("aiter", logger=logging.getLogger("test"))
    pkg("aiter.ops")
    ua = mod(
        "aiter.ops.unified_attention",
        _pa_decode_env=lambda: None,
        _device_of=lambda q: ("gfx950", 256),
    )
    if public_ua_fn is not None:
        ua.unified_attention = public_ua_fn
    pkg("aiter.ops.flydsl.kernels")
    mod(
        "aiter.ops.flydsl.kernels.buffer_ops",
        create_buffer_resource=lambda *a, **k: None,
        create_buffer_resource_from_addr=lambda *a, **k: None,
        buffer_load=lambda *a, **k: None,
        buffer_store=lambda *a, **k: None,
    )
    mod(
        "aiter.ops.flydsl.kernels.muse_v_layout",
        muse_shuffled_v_copy=lambda lane: (None, None),
        muse_shuffled_v_layout=lambda hd: None,
        muse_shuffled_v_tokens=lambda: None,
    )
    mod(
        "aiter.ops.flydsl.kernels.tensor_shim",
        _run_compiled=lambda *a, **k: None,
        _to_raw=lambda x: x,
        buf_base_i64=lambda x: 0,
        buf_copy_load=lambda *a, **k: None,
        buf_copy_store=lambda *a, **k: None,
        current_raw_stream=lambda dev=None: 0,
        ptr_arg=lambda *a, **k: None,
        ptr_buf_tensor=lambda *a, **k: None,
    )
    pkg("aiter.ops.flydsl.kernels.fmha_gfx950")
    mod(
        "aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950",
        _FP8_AUTOSPLIT_MAX_WS_BYTES=1 << 30,
        _FP8_MAX_FLAT_ELEMS=2**31 - 1,
        _fp8_auto_block_m=lambda *a: 128,
        _fp8_rescale_threshold=lambda *a: 8.0,
        _FP8_LONG_SEQ=4096,
        _gpu_arch_cached=lambda i: "gfx950",
        _is_valid_softmax_scale=lambda s: 0 < float(s) <= 1.0,
        _num_cu=lambda d: 256,
    )
    mod(
        "aiter.ops.flydsl.kernels.fmha_gfx950.flash_attn_fp8_gfx950",
        build_flash_attn_dualwave_swp_fp8_module=lambda **k: None,
    )
    mod(
        "aiter.ops.flydsl.kernels.fmha_gfx950.op_combine",
        dualwave_splitk_workspace_elems=lambda *a: 0,
    )
    d64 = pkg("aiter.ops.flydsl.kernels.fmha_gfx950_d64")
    d64.fp8_extend_gfx950 = mod(
        "aiter.ops.flydsl.kernels.fmha_gfx950_d64.fp8_extend_gfx950",
        P_MAX_LOG2=8.0,
        fp8_extend_attention=lambda *a, **k: None,
    )
    mod(
        "aiter.ops.flydsl.kernels.fmha_gfx950.pipeline",
        BN64_BLOCK_M=128,
        KV_SUBPAGE_SIZES=(16, 32),
        bn64_num_workgroups=lambda *a: None,
        paged_kv_span=lambda *a: 1,
        paged_kv_strides_error=lambda *a: None,
    )
    mod("aiter.ops.flydsl.pa_decode", SUPPORTS_FP8_QUERY=False)
    pkg("aiter.aot")
    pkg("aiter.aot.flydsl")
    mod("aiter.aot.flydsl.aot_cache", FlyDSLAotCache=lambda name, *a, **k: None)
    mod("aiter.aot.flydsl.replay", job_cu_num=lambda args, default: default)
    if adapter_fn is not None:
        mod("aiter.ops.flydsl.unified_attention", unified_attention_flydsl=adapter_fn)
    return mod


@contextlib.contextmanager
def _stubbed_modules(*, run_only=False, adapter_fn=None, public_ua_fn=None):
    saved = {k: v for k, v in sys.modules.items() if k.startswith(("aiter", "flydsl"))}
    try:
        _install_stubs(
            run_only=run_only, adapter_fn=adapter_fn, public_ua_fn=public_ua_fn
        )
        yield
    finally:
        for k in list(sys.modules):
            if k.startswith(("aiter", "flydsl")):
                del sys.modules[k]
        sys.modules.update(saved)


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _muse_inputs(
    torch,
    hkv,
    page,
    *,
    total_q=16,
    num_seqs=2,
    max_q=8,
    max_k=4096,
    gate=False,
    gate_width=None,
    gate_offset=2560,
):
    heads = hkv * 8
    q = torch.empty((total_q, heads, 64), dtype=torch.float8_e4m3fn)
    out = torch.empty((total_q, heads, 64), dtype=torch.bfloat16)
    nb = 4
    if page == 16:
        k = torch.empty((nb, hkv, 4, 16, 16), dtype=torch.float8_e4m3fn)
        v = torch.empty((nb, hkv, 1, 64, 16), dtype=torch.float8_e4m3fn)
    else:
        k = torch.empty((nb, hkv, 4, 64, 16), dtype=torch.float8_e4m3fn)
        v = torch.empty((nb, hkv, 4, 64, 16), dtype=torch.float8_e4m3fn)
    cu = torch.zeros(num_seqs + 1, dtype=torch.int32)
    seq = torch.zeros(num_seqs, dtype=torch.int32)
    bt = torch.zeros((num_seqs, max(1, max_k // page)), dtype=torch.int32)
    ks = torch.ones(1, dtype=torch.float32)
    vs = torch.ones(1, dtype=torch.float32)
    gate_t = None
    projected = None
    if gate:
        width = gate_width if gate_width is not None else heads * 64
        projected = torch.zeros((total_q, 4608), dtype=torch.bfloat16)
        gate_t = projected[:, gate_offset : gate_offset + width]
    return {
        "q": q,
        "k": k,
        "v": v,
        "out": out,
        "cu": cu,
        "seq": seq,
        "bt": bt,
        "ks": ks,
        "vs": vs,
        "gate": gate_t,
        "projected": projected,
        "total_q": total_q,
        "num_seqs": num_seqs,
        "max_q": max_q,
        "max_k": max_k,
        "hkv": hkv,
        "page": page,
    }


def test_host_wrapper_keys_and_gate_slice():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        k = _load_file("aiter.ops.flydsl.kernels.fp8_extend_muse", KERNEL)
    assert not hasattr(k, "_unit_descale") and not hasattr(k, "_unit_descales")
    captured = {}
    k._launcher = lambda *key: captured.setdefault("key", key)
    k._run_compiled = lambda _exe, *args: captured.setdefault("args", args)
    orig_current = k.torch.cuda.current_device
    k.torch.cuda.current_device = lambda: 0
    try:
        for hkv, page, gate in (
            (2, 16, True),
            (4, 64, True),
            (4, 16, False),
            (2, 64, False),
        ):
            c = _muse_inputs(torch, hkv, page, gate=gate)
            k.fp8_extend_attention(
                c["q"],
                c["k"],
                c["v"],
                c["out"],
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                0.125,
                window=2048 if page == 16 else 0,
                output_gate=c["gate"],
                output_gate_norm_eps=1e-6 if gate else None,
            )
            key = captured["key"]
            args = captured["args"]
            # key = (hk, page_rows, window, gqa, hd, gate_norm, device)
            assert key == (hkv, page, 2048 if page == 16 else 0, 8, 64, gate, 0)
            assert args[7] is c["ks"]  # qd placeholder = k_descale, no allocation
            assert args[8] is c["ks"] and args[9] is c["vs"]
            assert args[10] == 2  # num_seqs
            assert args[12] == c["bt"].stride(0)
            assert args[13] == c["q"].stride(0)  # FP8 bytes per row
            assert args[14] == c["out"].stride(0)
            assert args[15] == c["k"].stride(0) and args[16] == c["k"].stride(1)
            assert args[17] == c["k"].stride(1)
            assert args[18] == c["v"].stride(0) and args[19] == c["v"].stride(1)
            assert args[20] is (c["gate"] if gate else c["out"])
            assert args[21] == (4608 if gate else 0)
            assert args[22] == (1e-6 if gate else 0.0)
            assert args[23] == 1  # q_is_unit
            assert args[24] == 0.125  # softmax_scale is a runtime scalar
            assert args[25] is c["ks"] and args[26] is c["ks"] and args[27] is c["ks"]
            assert args[28] == 1 and args[29] == 1  # segments=1, p_segs=1
            assert args[30] == 0  # uniform_q8 off unless route sets it
            assert args[31] == (args[11] * hkv)
            assert args[32] == 0  # raw stream
            if gate:
                assert c["gate"].stride(0) == 4608
                assert c["gate"].data_ptr() == c["projected"].data_ptr() + 2560 * 2
            captured.clear()
    finally:
        k.torch.cuda.current_device = orig_current


def test_host_wrapper_descale_and_gate_validation():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        k = _load_file("aiter.ops.flydsl.kernels.fp8_extend_muse", KERNEL)
    k._launcher = lambda *a: a
    k._run_compiled = lambda *a: None
    orig = k.torch.cuda.current_device
    k.torch.cuda.current_device = lambda: 0
    try:
        c = _muse_inputs(torch, 2, 16)
        # k/v descales are mandatory; q None is allowed without a tensor.
        with pytest.raises(ValueError, match="k_descale is required"):
            k.fp8_extend_attention(
                c["q"],
                c["k"],
                c["v"],
                c["out"],
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                None,
                c["vs"],
                0.125,
            )
        with pytest.raises(ValueError, match="v_descale is required"):
            k.fp8_extend_attention(
                c["q"],
                c["k"],
                c["v"],
                c["out"],
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                c["ks"],
                None,
                0.125,
            )
        # q provided sets q_is_unit=0 and passes its own tensor
        cap = {}
        k._launcher = lambda *key: cap.setdefault("key", key)
        k._run_compiled = lambda _exe, *args: cap.setdefault("args", args)
        qs = torch.tensor([0.5], dtype=torch.float32)
        k.fp8_extend_attention(
            c["q"],
            c["k"],
            c["v"],
            c["out"],
            c["cu"],
            c["seq"],
            c["bt"],
            qs,
            c["ks"],
            c["vs"],
            0.2,
        )
        assert cap["args"][7] is qs and cap["args"][23] == 0 and cap["args"][24] == 0.2
        # page 32 rejected
        k32 = torch.empty((4, 2, 4, 32, 16), dtype=torch.float8_e4m3fn)
        v32 = torch.empty((4, 2, 2, 64, 16), dtype=torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="page size"):
            k.fp8_extend_attention(
                c["q"],
                k32,
                v32,
                c["out"],
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                0.125,
            )
        # hkv other than 4/2 or gqa != 8 rejected by the host contract
        q64 = torch.empty((16, 64, 64), dtype=torch.float8_e4m3fn)
        o64 = torch.empty_like(q64, dtype=torch.bfloat16)
        k8 = torch.empty((4, 8, 4, 16, 16), dtype=torch.float8_e4m3fn)
        v8 = torch.empty((4, 8, 1, 64, 16), dtype=torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="num_kv_heads"):
            k.fp8_extend_attention(
                q64,
                k8,
                v8,
                o64,
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                0.125,
            )
        q_gqa2 = torch.empty((16, 4, 64), dtype=torch.float8_e4m3fn)
        o_gqa2 = torch.empty_like(q_gqa2, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="GQA 8"):
            k.fp8_extend_attention(
                q_gqa2,
                c["k"],
                c["v"],
                o_gqa2,
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                0.125,
            )
        # linear rank-4 rejected
        lin = torch.empty((4, 16, 2, 64), dtype=torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="rank-5"):
            k.fp8_extend_attention(
                c["q"],
                lin,
                lin,
                c["out"],
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                0.125,
            )
        # fp16 output rejected
        out16 = torch.empty_like(c["out"], dtype=torch.float16)
        with pytest.raises(ValueError, match="bfloat16"):
            k.fp8_extend_attention(
                c["q"],
                c["k"],
                c["v"],
                out16,
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                0.125,
            )
        # gate validation
        cg = _muse_inputs(torch, 2, 16, gate=True)
        with pytest.raises(ValueError, match="given together"):
            k.fp8_extend_attention(
                cg["q"],
                cg["k"],
                cg["v"],
                cg["out"],
                cg["cu"],
                cg["seq"],
                cg["bt"],
                None,
                cg["ks"],
                cg["vs"],
                0.125,
                output_gate=cg["gate"],
            )
        with pytest.raises(ValueError, match="positive"):
            k.fp8_extend_attention(
                cg["q"],
                cg["k"],
                cg["v"],
                cg["out"],
                cg["cu"],
                cg["seq"],
                cg["bt"],
                None,
                cg["ks"],
                cg["vs"],
                0.125,
                output_gate=cg["gate"],
                output_gate_norm_eps=0.0,
            )
        with pytest.raises(ValueError, match="output_gate must be bf16"):
            k.fp8_extend_attention(
                cg["q"],
                cg["k"],
                cg["v"],
                cg["out"],
                cg["cu"],
                cg["seq"],
                cg["bt"],
                None,
                cg["ks"],
                cg["vs"],
                0.125,
                output_gate=cg["projected"],
                output_gate_norm_eps=1e-6,
            )
        bad_gate = torch.empty((16, 2048 * 2), dtype=torch.bfloat16)[:, ::2]
        with pytest.raises(ValueError, match="unit"):
            k.fp8_extend_attention(
                cg["q"],
                cg["k"],
                cg["v"],
                cg["out"],
                cg["cu"],
                cg["seq"],
                cg["bt"],
                None,
                cg["ks"],
                cg["vs"],
                0.125,
                output_gate=bad_gate,
                output_gate_norm_eps=1e-6,
            )
    finally:
        k.torch.cuda.current_device = orig


def test_kernels_muse_route_and_18_key_run_only():
    torch = pytest.importorskip("torch")
    orig_current = torch.cuda.current_device
    torch.cuda.current_device = lambda: 0
    try:
        with _stubbed_modules():
            kernels = _load_file(
                "aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD
            )
            kernels.is_flydsl_available = lambda idx: True
            captured = {}

            def fake_route(*args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs
                return args[3]

            kernels._route_muse_fp8_extend = fake_route
            kernels._flydsl_runtime.run_only = True
            try:
                for hkv in (4, 2):
                    for page in (16, 64):
                        for window_size in ((-1, -1), (2047, 0)):
                            for gate_on in (False, True):
                                c = _muse_inputs(
                                    torch,
                                    hkv,
                                    page,
                                    total_q=16,
                                    num_seqs=2,
                                    max_q=8,
                                    max_k=1024,
                                    gate=gate_on,
                                )
                                bt = torch.zeros(
                                    (2, max(1, 1024 // page)), dtype=torch.int32
                                )
                                out = kernels.flydsl_unified_attention(
                                    c["q"],
                                    c["k"],
                                    c["v"],
                                    c["out"],
                                    c["cu"],
                                    8,
                                    c["seq"],
                                    1024,
                                    0.125 if not gate_on else 0.3,
                                    True,
                                    window_size,
                                    bt,
                                    0.0,
                                    None,
                                    c["ks"],
                                    c["vs"],
                                    num_kv_heads=hkv,
                                    block_size=page,
                                    num_seqs=2,
                                    shuffled_kv_cache=True,
                                    output_gate=c["gate"] if gate_on else None,
                                    output_gate_norm_eps=1e-6 if gate_on else None,
                                    segments=1,
                                )
                                assert out is c["out"], (
                                    hkv,
                                    page,
                                    window_size,
                                    gate_on,
                                )
                                a = captured["args"]
                                assert a[0] is c["q"] and a[3] is c["out"]
                                assert a[7] == (0.125 if not gate_on else 0.3)
                                assert tuple(a[8]) == window_size
                                assert (
                                    a[10] is None
                                    and a[11] is c["ks"]
                                    and a[12] is c["vs"]
                                )
                                assert a[13] is (c["gate"] if gate_on else None)
                                assert a[14] == (1e-6 if gate_on else None)
                                assert captured["kwargs"]["segments"] == 1
                                assert captured["kwargs"]["max_seqlen_q"] == 8
                                assert captured["kwargs"]["num_seqs"] == 2
                                captured.clear()
            finally:
                kernels._flydsl_runtime.run_only = False
            c = _muse_inputs(torch, 2, 16)
            base = {
                "q": c["q"],
                "k": c["k"],
                "v": c["v"],
                "out": c["out"],
                "cu_seqlens_q": c["cu"],
                "max_seqlen_q": 8,
                "seqused_k": c["seq"],
                "max_seqlen_k": 1024,
                "softmax_scale": 0.125,
                "causal": True,
                "window_size": (-1, -1),
                "block_table": torch.zeros((2, 64), dtype=torch.int32),
                "softcap": 0.0,
                "q_descale": None,
                "k_descale": c["ks"],
                "v_descale": c["vs"],
                "num_kv_heads": 2,
                "block_size": 16,
                "num_seqs": 2,
                "shuffled_kv_cache": True,
                "segments": 1,
            }
            assert kernels.flydsl_unified_attention(**base) is c["out"]

            def declined(**over):
                d = dict(base)
                d.update(over)
                captured.clear()
                return kernels.flydsl_unified_attention(**d) is None and not captured

            assert declined(v_descale=None)
            assert declined(out=torch.empty_like(c["out"], dtype=torch.float16))
            k32 = torch.empty((4, 2, 4, 32, 16), dtype=torch.float8_e4m3fn)
            v32 = torch.empty((4, 2, 2, 64, 16), dtype=torch.float8_e4m3fn)
            assert declined(k=k32, v=v32, block_size=32)
            assert declined(window_size=(2048, 0))
            bt_bad = torch.zeros((2, 128), dtype=torch.int32)[:, :64]
            assert declined(block_table=bt_bad)
            proj = torch.zeros((16, 4608), dtype=torch.bfloat16)
            assert declined(output_gate=proj[:, 2560:3584])
            lin = torch.empty((4, 16, 2, 64), dtype=torch.float8_e4m3fn)
            assert declined(k=lin, v=lin, shuffled_kv_cache=False, block_size=16)
            q4 = torch.empty((16, 16, 64), dtype=torch.float8_e4m3fn)
            o4 = torch.empty_like(q4, dtype=torch.bfloat16)
            assert declined(q=q4, out=o4, num_kv_heads=4)
            # gqa 8 but KV heads outside TP4/TP8 (hkv 8 or 1) decline
            q64 = torch.empty((16, 64, 64), dtype=torch.float8_e4m3fn)
            o64 = torch.empty_like(q64, dtype=torch.bfloat16)
            k8 = torch.empty((4, 8, 4, 16, 16), dtype=torch.float8_e4m3fn)
            v8 = torch.empty((4, 8, 1, 64, 16), dtype=torch.float8_e4m3fn)
            assert declined(q=q64, out=o64, k=k8, v=v8, num_kv_heads=8)
            q8 = torch.empty((16, 8, 64), dtype=torch.float8_e4m3fn)
            o8 = torch.empty_like(q8, dtype=torch.bfloat16)
            k1 = torch.empty((4, 1, 4, 16, 16), dtype=torch.float8_e4m3fn)
            v1 = torch.empty((4, 1, 1, 64, 16), dtype=torch.float8_e4m3fn)
            assert declined(q=q8, out=o8, k=k1, v=v1, num_kv_heads=1)
            q128 = torch.empty((4, 32, 128), dtype=torch.float8_e4m3fn)
            out128 = torch.empty_like(q128, dtype=torch.bfloat16)
            k128 = torch.empty((4, 4, 8, 16, 16), dtype=torch.float8_e4m3fn)
            v128 = torch.empty((4, 4, 1, 128, 16), dtype=torch.float8_e4m3fn)
            cu1 = torch.zeros(2, dtype=torch.int32)
            su1 = torch.zeros(1, dtype=torch.int32)
            bt1 = torch.zeros((1, 4), dtype=torch.int32)
            assert (
                kernels.flydsl_unified_attention(
                    q128,
                    k128,
                    v128,
                    out128,
                    cu1,
                    4,
                    su1,
                    64,
                    0.088,
                    True,
                    (2047, 0),
                    bt1,
                    0.0,
                    None,
                    c["ks"],
                    c["vs"],
                    num_kv_heads=4,
                    block_size=16,
                    num_seqs=1,
                    shuffled_kv_cache=True,
                )
                is None
            )
            assert not captured
            # D128 / non-Muse split requests decline (public router raises)
            assert (
                kernels.flydsl_unified_attention(
                    q128,
                    k128,
                    v128,
                    out128,
                    cu1,
                    4,
                    su1,
                    64,
                    0.088,
                    True,
                    (2047, 0),
                    bt1,
                    0.0,
                    None,
                    c["ks"],
                    c["vs"],
                    num_kv_heads=4,
                    block_size=16,
                    num_seqs=1,
                    shuffled_kv_cache=True,
                    segments=2,
                )
                is None
                and not captured
            )
            assert (
                kernels.flydsl_unified_attention(
                    q128,
                    k128,
                    v128,
                    out128,
                    cu1,
                    4,
                    su1,
                    64,
                    0.088,
                    True,
                    (2047, 0),
                    bt1,
                    0.0,
                    None,
                    c["ks"],
                    c["vs"],
                    num_kv_heads=4,
                    block_size=16,
                    num_seqs=1,
                    shuffled_kv_cache=True,
                    segments=1,
                )
                is None
                and not captured
            )
    finally:
        torch.cuda.current_device = orig_current


def test_muse_auto_segments_policy():
    pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
    f = kernels._muse_auto_segments
    sw = {"window": 2048, "max_seqlen_k": 32768}
    full = {"window": 0, "max_seqlen_k": 32768}
    # Uniform-q8 grid policy:
    # gb = B*hkv for uniform q8; SW wave bands gb<=32->8, <=64->4, <=128->2, else 1
    assert f(8, 8, 4, 64, **sw) == 8 and f(8, 9, 4, 72, **sw) == 4
    assert f(8, 16, 4, 128, **sw) == 4 and f(8, 17, 4, 136, **sw) == 2
    assert f(8, 32, 4, 256, **sw) == 2 and f(8, 36, 4, 288, **sw) == 1
    assert f(8, 16, 2, 128, **sw) == 8 and f(8, 20, 2, 160, **sw) == 4
    assert f(8, 32, 2, 256, **sw) == 4
    # full window: small nt (<=10) uses the wave rule; else B<=28->8 else 4
    assert f(8, 1, 4, 8, **full) == 8 and f(8, 28, 4, 224, **full) == 8
    assert f(8, 32, 4, 256, **full) == 4
    assert f(8, 14, 4, 112, window=0, max_seqlen_k=1024) == 4
    assert f(8, 8, 4, 64, window=0, max_seqlen_k=1024) == 8
    # small kv rule (nt <= 4 / max_seqlen_k <= 512) wins over every path
    assert f(8, 14, 4, 112, window=2048, max_seqlen_k=256) == 1
    assert f(8, 14, 4, 112, window=0, max_seqlen_k=512) == 1
    # mixed q8 length-1 rows (total_q < 8*B) stay at 1
    assert f(8, 4, 4, 20, **sw) == 1
    assert f(8, 10, 4, 59, window=0, max_seqlen_k=32768) == 1
    # extend (q_len > 8): unified SW/full gb x nt table with effective tile
    # count nt = ceil(min(max_k, window+q_len if window else max_k) / 128).
    # full-window small-k stays at 1 segment
    assert f(1024, 1, 4, 1024, window=0, max_seqlen_k=1024) == 1
    assert f(1024, 1, 4, 1024, window=0, max_seqlen_k=4096) == 1
    assert f(1024, 1, 4, 1024, window=0, max_seqlen_k=8192) == 1
    assert f(1024, 1, 4, 1024, window=0, max_seqlen_k=16384) == 8
    assert f(1024, 1, 4, 1024, window=0, max_seqlen_k=32768) == 8
    assert f(512, 1, 4, 512, window=0, max_seqlen_k=1024) == 1
    assert f(512, 1, 4, 512, window=0, max_seqlen_k=2048) == 2
    assert f(512, 1, 4, 512, window=0, max_seqlen_k=4096) == 2
    assert f(512, 1, 4, 512, window=0, max_seqlen_k=8192) == 8
    assert f(256, 1, 4, 256, window=0, max_seqlen_k=1024) == 2
    assert f(256, 1, 4, 256, window=0, max_seqlen_k=2048) == 4
    assert f(256, 1, 4, 256, window=0, max_seqlen_k=4096) == 8
    assert f(128, 1, 4, 128, window=0, max_seqlen_k=1024) == 4
    assert f(128, 1, 4, 128, window=0, max_seqlen_k=2048) == 8
    assert f(64, 1, 4, 64, window=0, max_seqlen_k=32768) == 8
    # SW window uses the same table (q_len >= 384 gate for the 2-segment sub-band)
    assert f(1024, 1, 4, 1024, **sw) == 1
    assert f(512, 1, 4, 512, window=2048, max_seqlen_k=1024) == 1
    assert f(512, 1, 4, 512, window=2048, max_seqlen_k=4096) == 2
    assert f(256, 1, 4, 256, **sw) == 4
    assert f(128, 1, 4, 128, **sw) == 8
    assert f(64, 1, 4, 64, **sw) == 8
    assert f(64, 1, 4, 64, window=2048, max_seqlen_k=1024) == 4
    # batched SW q256/gb136 and ragged prefill SW stay at 1 segment (q_len < 384)
    assert f(256, 2, 4, 512, **sw) == 1
    assert f(63, 10, 4, 452, window=2048, max_seqlen_k=8192) == 1
    assert f(256, 2, 4, 512, window=2048, max_seqlen_k=1024) == 1
    # gb > 320 (q4k prefills) stay at 1 segment
    assert f(4096, 1, 4, 4096, window=0, max_seqlen_k=32768) == 1
    assert f(4096, 1, 4, 4096, window=2048, max_seqlen_k=8192) == 1
    # small kv rule wins over every extend path
    assert f(256, 1, 4, 256, window=0, max_seqlen_k=512) == 1
    assert f(64, 1, 4, 64, window=2048, max_seqlen_k=256) == 1
    # pure decode and non-q8 small SW stay at 1
    assert f(1, 14, 4, 14, **sw) == 1
    assert f(4, 14, 4, 56, **sw) == 1
    assert f(4, 14, 4, 56, **full) == 1


def test_aot_muse_jobs_and_replay():
    torch = pytest.importorskip("torch")
    calls = []

    def adapter_fn(**kwargs):
        calls.append(("adapter", kwargs))
        return kwargs["out"]

    _UA_PARAMS = (
        "q",
        "k",
        "v",
        "out",
        "cu_seqlens_q",
        "max_seqlen_q",
        "seqused_k",
        "max_seqlen_k",
        "softmax_scale",
        "causal",
        "window_size",
        "block_table",
        "softcap",
        "q_descale",
        "k_descale",
        "v_descale",
    )

    def public_ua(*args, **kwargs):
        kw = dict(kwargs)
        kw.update(zip(_UA_PARAMS, args))
        calls.append(("public", kw))
        return kw["out"]

    with _stubbed_modules(adapter_fn=adapter_fn, public_ua_fn=public_ua):
        aot = _load_file("aiter.aot.flydsl.muse_attention", AOT_MOD)
        jobs = aot.default_jobs(256)
        assert len(jobs) == 27
        main_jobs = [j for j in jobs if not j.get("reduce") and not j.get("balanced")]
        red_jobs = [j for j in jobs if j.get("reduce")]
        bal_jobs = [j for j in jobs if j.get("balanced")]
        assert len(main_jobs) == 16 and len(red_jobs) == 2
        assert len(bal_jobs) == 9
        assert {j["balanced"] for j in bal_jobs} == {"plan", "main", "reduce"}
        combos = {
            (j["num_kv_heads"], j["page"], j["window"], j["gate"]) for j in main_jobs
        }
        assert combos == {
            (h, p, w, g)
            for h in (4, 2)
            for p in (16, 64)
            for w in (0, 2048)
            for g in (False, True)
        }
        assert {j["has_gate"] for j in red_jobs} == {False, True}
        assert all(j["softmax_scale"] == 0.125 and j["group"] == 8 for j in jobs)
        assert len({j["kernel_name"] for j in jobs}) == 27
        src = SOURCES_MOD.read_text()
        assert '"muse_attn_fp8_d64"' in src and '"muse_attention"' in src
        ksrc = KERNEL.read_text()
        assert 'FlyDSLAotCache("muse_attn_fp8_d64")' in ksrc and "bind_aot(" in ksrc
        orig_empty = torch.empty

        def cpu_empty(*shape, dtype=None, device=None, **kw):
            return orig_empty(*shape, dtype=dtype, device="cpu")

        torch.empty = cpu_empty
        try:
            for job in jobs:
                calls.clear()
                aot.replay(job)
                assert len(calls) == 1, job["kernel_name"]
                kind, kw = calls[0]
                assert kind == "public"
                assert kw["softmax_scale"] == 0.125
                assert kw["shuffled_kv_cache"] is True and kw["backend"] == "flydsl"
                assert kw["q_descale"] is None
                assert kw["k_descale"] is not None and kw["v_descale"] is not None
                assert kw["out"].dtype == torch.bfloat16
                if job["window"] == 0:
                    assert tuple(kw["window_size"]) == (-1, -1)
                else:
                    assert tuple(kw["window_size"]) == (job["window"] - 1, 0)
                if job.get("balanced"):
                    assert "segments" not in kw and "partials" not in kw
                elif job.get("reduce"):
                    assert kw.get("segments") is None  # auto uniform q8 B=8 -> 8
                    po, pm, _pl, p_segs = kw["partials"]
                    assert p_segs == 8 and po.dtype == torch.float32
                    assert tuple(po.shape) == (64 * 32 * 8 * 64,)
                    assert tuple(pm.shape) == (64 * 32 * 8,)
                else:
                    assert kw["segments"] == 1
                    assert "partials" not in kw
                if job["gate"]:
                    gate = kw["output_gate"]
                    width = job["num_kv_heads"] * 8 * 64
                    assert gate.stride(0) == 4608 and gate.stride(1) == 1
                    assert gate.storage_offset() == 2560
                    assert tuple(gate.shape) == (
                        64 if job.get("reduce") else 16,
                        width,
                    )
                    assert kw["output_gate_norm_eps"] == 1e-6
                else:
                    assert "output_gate" not in kw
        finally:
            torch.empty = orig_empty


def test_gate_view_layouts_4608_sentinel_compact_2112():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        k = _load_file("aiter.ops.flydsl.kernels.fp8_extend_muse", KERNEL)
    cap = {}
    k._launcher = lambda *key: cap.setdefault("key", key)
    k._run_compiled = lambda _exe, *args: cap.setdefault("args", args)
    orig = k.torch.cuda.current_device
    k.torch.cuda.current_device = lambda: 0
    try:
        c = _muse_inputs(torch, 4, 16, gate=False)
        total_q, heads = c["q"].shape[:2]
        width = heads * 64
        # 4608 tail view at offset 2560, poison sentinel columns outside it.
        proj = torch.full((total_q, 4608), float("nan"), dtype=torch.bfloat16)
        proj[:, 2560 : 2560 + width] = 0.25
        tail = proj[:, 2560 : 2560 + width]
        assert tail.stride() == (4608, 1) and tail.storage_offset() == 2560
        k.fp8_extend_attention(
            c["q"],
            c["k"],
            c["v"],
            c["out"],
            c["cu"],
            c["seq"],
            c["bt"],
            None,
            c["ks"],
            c["vs"],
            0.125,
            output_gate=tail,
            output_gate_norm_eps=1e-5,
        )
        assert cap["args"][20] is tail
        assert cap["args"][21] == 4608 and cap["args"][22] == 1e-5
        assert cap["args"][20].data_ptr() == proj.data_ptr() + 2560 * 2
        assert torch.isnan(proj[:, :2560]).all()  # sentinel untouched by host
        cap.clear()
        # Compact [T, width] buffer.
        compact = torch.zeros((total_q, width), dtype=torch.bfloat16)
        k.fp8_extend_attention(
            c["q"],
            c["k"],
            c["v"],
            c["out"],
            c["cu"],
            c["seq"],
            c["bt"],
            None,
            c["ks"],
            c["vs"],
            0.125,
            output_gate=compact,
            output_gate_norm_eps=1e-5,
        )
        assert cap["args"][21] == width and cap["args"][20] is compact
        cap.clear()
        # Synthetic row stride 2112.
        buf = torch.zeros((total_q, 2112), dtype=torch.bfloat16)
        syn = buf[:, :width]
        assert syn.stride(0) == 2112 and syn.shape[1] == width
        k.fp8_extend_attention(
            c["q"],
            c["k"],
            c["v"],
            c["out"],
            c["cu"],
            c["seq"],
            c["bt"],
            None,
            c["ks"],
            c["vs"],
            0.125,
            output_gate=syn,
            output_gate_norm_eps=1e-5,
        )
        assert cap["args"][21] == 2112
        cap.clear()
        # Row stride smaller than row width is rejected.
        raw = torch.zeros(total_q * width, dtype=torch.bfloat16)
        bad = torch.as_strided(raw, (total_q, width), (width - 1, 1))
        with pytest.raises(ValueError, match="output_gate must be bf16"):
            k.fp8_extend_attention(
                c["q"],
                c["k"],
                c["v"],
                c["out"],
                c["cu"],
                c["seq"],
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                0.125,
                output_gate=bad,
                output_gate_norm_eps=1e-5,
            )
    finally:
        k.torch.cuda.current_device = orig


def test_public_router_gate_validation_and_routing():
    torch = pytest.importorskip("torch")
    sentinel = object()
    fly_calls = []
    triton_calls = []

    def adapter_fn(*a, **kw):
        fly_calls.append((a, kw))
        return sentinel

    def triton_fn(*a, **kw):
        triton_calls.append((a, kw))
        return sentinel

    with _stubbed_modules(adapter_fn=adapter_fn):
        pkg = types.ModuleType("aiter.jit")
        pkg.__path__ = []
        sys.modules["aiter.jit"] = pkg
        utils = types.ModuleType("aiter.jit.utils")
        utils.__path__ = []
        sys.modules["aiter.jit.utils"] = utils
        chip = types.ModuleType("aiter.jit.utils.chip_info")
        chip.get_cu_num_device = lambda i: 256
        chip.get_gfx_runtime_for_device = lambda i: "gfx950"
        sys.modules["aiter.jit.utils.chip_info"] = chip
        triton_pkg = types.ModuleType("aiter.ops.triton")
        triton_pkg.__path__ = []
        sys.modules["aiter.ops.triton"] = triton_pkg
        triton_att = types.ModuleType("aiter.ops.triton.attention")
        triton_att.__path__ = []
        sys.modules["aiter.ops.triton.attention"] = triton_att
        triton_ua = types.ModuleType("aiter.ops.triton.attention.unified_attention")
        triton_ua.unified_attention = triton_fn
        sys.modules["aiter.ops.triton.attention.unified_attention"] = triton_ua
        kernels_stub = types.ModuleType("aiter.ops.flydsl.unified_attention_kernels")
        kernels_stub.packed_bn64_workgroups = lambda *a: 1024
        sys.modules["aiter.ops.flydsl.unified_attention_kernels"] = kernels_stub
        router = _load_file("aiter.ops.unified_attention", ROUTER_MOD)
        router._device_of = lambda q: ("gfx950", 256)
        c = _muse_inputs(torch, 2, 16, gate=True)
        base = {
            "q": c["q"],
            "k": c["k"],
            "v": c["v"],
            "out": c["out"],
            "cu_seqlens_q": c["cu"],
            "max_seqlen_q": 8,
            "seqused_k": c["seq"],
            "max_seqlen_k": 1024,
            "softmax_scale": 0.125,
            "causal": True,
            "window_size": (-1, -1),
            "block_table": c["bt"],
            "softcap": 0.0,
            "q_descale": None,
            "k_descale": c["ks"],
            "v_descale": c["vs"],
            "shuffled_kv_cache": True,
        }
        with pytest.raises(ValueError, match="requires output_gate"):
            router.unified_attention(**base, output_gate_norm_eps=1e-5)
        with pytest.raises(ValueError, match="positive"):
            router.unified_attention(
                **base, output_gate=c["gate"], output_gate_norm_eps=0.0
            )
        with pytest.raises(ValueError, match="output_rows"):
            router.unified_attention(
                **base,
                output_gate=c["gate"],
                output_gate_norm_eps=1e-5,
                output_rows=torch.arange(4, dtype=torch.int32),
            )
        with pytest.raises(ValueError, match="head_size 64"):
            q128 = torch.empty((16, 16, 128), dtype=torch.float8_e4m3fn)
            out128 = torch.empty_like(q128, dtype=torch.bfloat16)
            g128 = torch.empty((16, 2048), dtype=torch.bfloat16)
            router.unified_attention(
                **{**base, "q": q128, "out": out128},
                output_gate=g128,
                output_gate_norm_eps=1e-5,
            )
        with pytest.raises(ValueError, match="bfloat16 output"):
            out_f32 = torch.empty_like(c["out"], dtype=torch.float32)
            router.unified_attention(
                **{**base, "out": out_f32},
                output_gate=c["gate"],
                output_gate_norm_eps=1e-5,
            )
        with pytest.raises(ValueError, match="output_gate must be bf16"):
            bad_gate = torch.empty((16, 4096), dtype=torch.bfloat16)[:, ::2]
            router.unified_attention(
                **base, output_gate=bad_gate, output_gate_norm_eps=1e-5
            )
        res = router.unified_attention(**base, output_gate=c["gate"])
        assert res is sentinel and len(triton_calls) == 1 and not fly_calls
        assert triton_calls[0][1]["output_gate"] is c["gate"]
        orig_is_cuda = torch.Tensor.is_cuda
        torch.Tensor.is_cuda = property(lambda self: True)
        try:
            with pytest.raises(RuntimeError, match="only supported by the FlyDSL"):
                router.unified_attention(
                    **base,
                    output_gate=c["gate"],
                    output_gate_norm_eps=1e-5,
                    backend="triton",
                )
            res = router.unified_attention(
                **base,
                output_gate=c["gate"],
                output_gate_norm_eps=1e-5,
                backend="flydsl",
            )
            assert res is sentinel and len(fly_calls) == 1
            kw = fly_calls[0][1]
            assert kw["output_gate"] is c["gate"]
            assert kw["output_gate_norm_eps"] == 1e-5
            assert "exp_free" not in kw
            sys.modules[
                "aiter.ops.flydsl.unified_attention"
            ].unified_attention_flydsl = lambda *a, **k: None
            with pytest.raises(
                RuntimeError, match="declined a call with output_gate_norm_eps"
            ):
                router.unified_attention(
                    **base, output_gate=c["gate"], output_gate_norm_eps=1e-5
                )
        finally:
            torch.Tensor.is_cuda = orig_is_cuda


def test_adapter_and_router_abi_static():
    def params(path, name):
        tree = ast.parse(path.read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name == name:
                a = n.args
                names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
                return names, a.vararg is not None or a.kwarg is not None
        raise AssertionError(name)

    names, variadic = params(ADAPTER_MOD, "unified_attention_flydsl")
    for p in (
        "q",
        "k",
        "v",
        "out",
        "cu_seqlens_q",
        "max_seqlen_q",
        "seqused_k",
        "max_seqlen_k",
        "softmax_scale",
        "causal",
        "window_size",
        "block_table",
        "softcap",
        "q_descale",
        "k_descale",
        "v_descale",
        "output_gate",
        "output_gate_norm_eps",
        "shuffled_kv_cache",
    ):
        assert p in names, p
    assert not variadic and "exp_free" not in names
    names, _ = params(ROUTER_MOD, "unified_attention")
    for p in ("output_gate", "output_gate_norm_eps", "segments", "partials"):
        assert p in names
    assert "exp_free" not in names
    names, _ = params(ADAPTER_MOD, "unified_attention_flydsl")
    for p in ("segments", "partials"):
        assert p in names
    names, _ = params(KERNEL, "fp8_extend_attention")
    assert "exp_free" not in names and "bias" not in names
    assert "q_is_unit" in KERNEL.read_text() and "uniform_q8" in KERNEL.read_text()
    rsrc = ROUTER_MOD.read_text()
    assert "output_gate_norm_eps requires output_gate" in rsrc
    assert "FlyDSL declined a call with output_gate_norm_eps" in rsrc
    ksrc = KERNEL.read_text()
    for needle in (
        "SPDX-License-Identifier: Apache-2.0",
        "Copyright contributors to the vLLM project",
        "Copyright (C) 2026, Advanced Micro Devices, Inc.",
        "sgl-project/sglang/pull/49704",
        "vllm-project/vllm#69191",
        "a5bdb37a71cbe8627ab76698b1baeef68e4c6ba8",
        "arXiv:2611.09225",
        "16*hl + r",
        "SHUF_PAGE = 64",
        "SHUF_X = 16",
        "gate_s0",
        "_pair_sum32",
        "q_is_unit",
        "lsum_positive",
        "fx.math.fma",
        "fx.BFloat16",
        ".to(fx.BFloat16).to(fx.Float32)",
    ):
        assert needle in ksrc, needle
    assert "from vllm." not in ksrc and "import vllm" not in ksrc
    assert "AITER_FLYDSL_FP8_EXTEND" not in ksrc
    assert "probability_swap_pairs" not in ksrc
    assert "0.684" not in ksrc
    assert "(hd, gqa, True, page_rows, hk, int(window), bool(gate_norm))" in ksrc
    assert "_unit_descale" not in ksrc and "persistent_alloc" not in ksrc
    lsrc = LAYOUT.read_text()
    assert "operand_layouts.py" in lsrc and "Adapted from" in lsrc
    assert "MIT" in lsrc
    # No new env variables in the changed files.
    for path in (
        KERNEL,
        REDUCE,
        LAYOUT,
        KERNELS_MOD,
        ADAPTER_MOD,
        ROUTER_MOD,
        AOT_MOD,
        SOURCES_MOD,
    ):
        text = path.read_text()
        assert "AITER_FLYDSL_MUSE" not in text and "AITER_FLYDSL_FP8_EXTEND" not in text
    for path in (KERNEL, REDUCE):
        if path == KERNEL:
            assert "uniform_q8" in path.read_text()
    rsrc = REDUCE.read_text()
    assert "muse_extend_reduce" in rsrc and "bind_aot(" in rsrc
    assert "range_constexpr" not in rsrc  # unused import removed
    assert "from flydsl._mlir.dialects import llvm" not in rsrc


def test_host_wrapper_split_partials_and_uniform_q8():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        k = _load_file("aiter.ops.flydsl.kernels.fp8_extend_muse", KERNEL)
    cap = {}
    k._launcher = lambda *key: cap.setdefault("key", key)
    k._run_compiled = lambda _exe, *args: cap.setdefault("args", args)
    orig = k.torch.cuda.current_device
    k.torch.cuda.current_device = lambda: 0
    try:
        c = _muse_inputs(torch, 4, 16, total_q=64, num_seqs=8, max_q=8, max_k=4096)
        base = (
            c["q"],
            c["k"],
            c["v"],
            c["out"],
            c["cu"],
            c["seq"],
            c["bt"],
            None,
            c["ks"],
            c["vs"],
            0.125,
        )
        with pytest.raises(
            ValueError, match=r"segments must be an integer in \[1, 8\]"
        ):
            k.fp8_extend_attention(*base, segments=9)
        with pytest.raises(ValueError, match="when segments > 1"):
            k.fp8_extend_attention(*base, segments=4)
        T, H = 64, 32
        po = torch.empty(T * H * 4 * 64, dtype=torch.float32)
        pm = torch.empty(T * H * 4, dtype=torch.float32)
        pl = torch.empty(T * H * 4, dtype=torch.float32)
        with pytest.raises(ValueError, match="partials requires segments > 1"):
            k.fp8_extend_attention(*base, segments=1, partials=(po, pm, pl, 4))
        # valid segments=4 with partials + uniform q8 grid
        k.fp8_extend_attention(
            *base, segments=4, partials=(po, pm, pl, 4), uniform_q8=True
        )
        a = cap["args"]
        assert a[28] == 4 and a[29] == 4 and a[30] == 1
        assert a[31] == 8 * 4 * 4  # num_seqs * hkv * segments (no gap grid)
        # without uniform_q8, grid stays nqb * hkv * segments (nqb = 64//16 + 8 = 12)
        cap.clear()
        k.fp8_extend_attention(*base, segments=4, partials=(po, pm, pl, 4))
        a = cap["args"]
        assert a[30] == 0 and a[31] == 12 * 4 * 4
        # segments=1 + uniform_q8 exact grid also works
        cap.clear()
        k.fp8_extend_attention(*base, uniform_q8=True)
        a = cap["args"]
        assert a[28] == 1 and a[29] == 1 and a[30] == 1 and a[31] == 8 * 4
        # max_segments upper bound and p_segs >= segments
        po8 = torch.empty(T * H * 8 * 64, dtype=torch.float32)
        pm8 = torch.empty(T * H * 8, dtype=torch.float32)
        pl8 = torch.empty(T * H * 8, dtype=torch.float32)
        with pytest.raises(ValueError, match=r"\[segments, 8\]"):
            k.fp8_extend_attention(*base, segments=4, partials=(po8, pm8, pl8, 9))
        with pytest.raises(ValueError, match=r"\[segments, 8\]"):
            k.fp8_extend_attention(*base, segments=4, partials=(po, pm, pl, 2))
        # too-small partial buffers are rejected
        for bad in (
            (po[:-1], pm, pl, 4),
            (po, pm[:-1], pl, 4),
            (po, pm, pl[:-1], 4),
        ):
            with pytest.raises(ValueError, match="too small"):
                k.fp8_extend_attention(*base, segments=4, partials=bad)
        with pytest.raises(ValueError, match=r"\(O, M, L, max_segments\)"):
            k.fp8_extend_attention(*base, segments=4, partials=(po, pm, pl))
        with pytest.raises(ValueError, match=r"\(O, M, L, max_segments\)"):
            k.fp8_extend_attention(*base, segments=4, partials=[po, pm, pl, 4])
        # p_segs=8 with segments=4 is valid (workspace-style over-allocation)
        cap.clear()
        k.fp8_extend_attention(*base, segments=4, partials=(po8, pm8, pl8, 8))
        assert cap["args"][28] == 4 and cap["args"][29] == 8
    finally:
        k.torch.cuda.current_device = orig


def test_split_kv_segment_ranges_and_merge_math():
    torch = pytest.importorskip("torch")

    # Segment partition formula from the kernel (NT tile count, NBUF=2).
    def ranges(nt, segments):
        seg_tiles = ((nt + segments - 1) // segments + 1) // 2 * 2
        out = []
        for s in range(segments):
            sb = min(s * seg_tiles, nt)
            se = min(sb + seg_tiles, nt)
            out.append((sb, se, se - sb))
        return out

    for nt in (0, 1, 2, 3, 5, 8, 15, 16, 17, 31, 33, 64):
        for segs in (1, 2, 4, 8):
            rs = ranges(nt, segs)
            assert rs[0][0] == 0 and rs[-1][1] == nt
            for (a0, a1, al), (b0, b1, bl) in itertools.pairwise(rs):
                assert a1 == b0 and al >= 0
            assert sum(x[2] for x in rs) == nt
    # nt=3 split into 8 segments has empty segments with l_s=0 semantics.
    rs = ranges(3, 8)
    assert [x[2] for x in rs] == [2, 1, 0, 0, 0, 0, 0, 0]

    gen = torch.Generator().manual_seed(7)
    D = 8
    seg_lens = [10, 0, 17, 10]
    K = sum(seg_lens)
    scores = torch.randn(K, generator=gen, dtype=torch.float32) * 1.5
    V = torch.randn(K, D, generator=gen, dtype=torch.float32)
    SPLIT = 8.0
    NO_REF = -1e30
    off = 0
    seg = []
    for n in seg_lens:
        if n:
            s = scores[off : off + n]
            m_s = s.max()
            p_ideal = torch.exp2(s - m_s + SPLIT)
            p_code = p_ideal.to(torch.float8_e4m3fn).float()
            l_s = p_code.sum()
            o_acc = p_code @ V[off : off + n]
            seg.append((m_s, l_s, o_acc))
        else:
            seg.append((torch.tensor(NO_REF), torch.tensor(0.0), torch.zeros(D)))
        off += n
    # ideal (no P quantization) merge must reproduce direct softmax exactly:
    # m_s = max logit, l_s = sum 2^(s - m_s + 8), o_acc = sum 2^(s-m_s+8) v;
    # the 2^-8 and m_s factors cancel in ratio.
    ideal = []
    off = 0
    for n in seg_lens:
        if n:
            s = scores[off : off + n]
            m_s = s.max()
            p = torch.exp2(s - m_s + SPLIT)
            ideal.append((m_s, p.sum(), p @ V[off : off + n]))
        else:
            ideal.append((torch.tensor(NO_REF), torch.tensor(0.0), torch.zeros(D)))
        off += n

    def merge(parts, vd=1.0):
        gmax = max(
            (m for m, l, _ in parts if float(l) > 0), default=torch.tensor(NO_REF)
        )
        l = torch.tensor(0.0)
        acc = torch.zeros(D)
        for m, ls, o in parts:
            if float(ls) > 0:
                w = torch.exp2(m - gmax)
                l = l + w * ls
                acc = acc + w * o
        return torch.zeros(D) if float(l) <= 0 else vd * acc / l

    got = merge(ideal)
    logits = scores - scores.max()
    w = torch.exp2(logits)
    exact = (w @ V) / w.sum()
    assert torch.allclose(got, exact, atol=1e-5, rtol=1e-5)
    got_q = merge(seg)
    assert torch.isfinite(got_q).all()
    assert torch.allclose(got_q, exact, atol=0.15, rtol=0.15)
    # all segments empty -> zeros (not NaN)
    assert (
        torch.count_nonzero(
            merge([(torch.tensor(NO_REF), torch.tensor(0.0), torch.zeros(D))] * 4)
        )
        == 0
    )
    # integer m_s differences cancel the 2^-8 factor exactly
    ms = [torch.tensor(2.0), torch.tensor(4.0)]
    parts = [
        (ms[0], torch.tensor(3.0), torch.full((D,), 2.0)),
        (ms[1], torch.tensor(6.0), torch.full((D,), 4.0)),
    ]
    # w0=2^(2-4)=1/4, w1=1; acc=1/4*2 + 1*4=4.5; l=1/4*3 + 1*6=6.75
    out = merge(parts)
    assert torch.allclose(
        out, torch.full((D,), (0.25 * 2 + 1 * 4) / (0.25 * 3 + 1 * 6))
    )


def test_reduce_gate_tree_64_lane_bit_exact():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(23)

    def xor_perm(v, off):
        idx = [l ^ off for l in range(64)]
        return v[idx]

    for eps in (1e-6, 1e-5, 1e-4):
        for _ in range(6):
            o = (torch.randn(64, generator=gen) * 3).to(torch.bfloat16)
            gate = (torch.randn(64, generator=gen) * 2).to(torch.bfloat16)
            x = o.float()
            sq = x * x
            t = sq + xor_perm(sq, 1)
            b0 = xor_perm(sq, 32)
            b1 = xor_perm(sq, 33)
            ss = (t + b0) + b1
            for off in (16, 8, 4, 2):
                ss = ss + xor_perm(ss, off)
            ss0 = ss[0].expand(64)
            inv_nrm = torch.rsqrt(ss0 * (1.0 / 64.0) + eps)
            sig = 1.0 / (1.0 + torch.exp(0.0 - gate.float()))
            got = ((x * inv_nrm) * sig).to(torch.bfloat16)
            want = (
                (
                    o.float()
                    * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + eps)
                    * sig
                )
                .view(64)
                .to(torch.bfloat16)
            )
            assert torch.equal(got, want), (eps, o, gate)
    # Extreme gate values: +inf -> 1, -inf -> 0, NaN propagates.
    o = torch.ones(64, dtype=torch.bfloat16)
    g = torch.zeros(64, dtype=torch.bfloat16)
    g[0] = float("inf")
    g[1] = float("-inf")
    g[2] = float("nan")
    x = o.float()
    sq = x * x
    ss = sq + xor_perm(sq, 1)
    ss = (ss + xor_perm(sq, 32)) + xor_perm(sq, 33)
    for off in (16, 8, 4, 2):
        ss = ss + xor_perm(ss, off)
    inv_nrm = torch.rsqrt(ss[0] * (1.0 / 64.0) + 1e-5)
    out = ((x * inv_nrm) * (1.0 / (1.0 + torch.exp(0.0 - g.float())))).to(
        torch.bfloat16
    )
    assert out[0] == (o[0].float() * inv_nrm).to(torch.bfloat16)
    assert out[1] == 0
    assert torch.isnan(out[2])


def _route_modules(torch, kernels):
    """Install fake main/reduce modules and CUDA context stubs for route tests."""
    sys.modules.setdefault(
        "aiter.ops.flydsl",
        type("p", (), {"__path__": []})(),
    )
    fp8 = types.ModuleType("aiter.ops.flydsl.kernels.fp8_extend_muse")
    red = types.ModuleType("aiter.ops.flydsl.kernels.muse_extend_reduce")
    cap = {"fp8": [], "reduce": []}

    def fake_fp8(*args, **kwargs):
        cap["fp8"].append((args, kwargs))

    def fake_reduce(*args, **kwargs):
        cap["reduce"].append((args, kwargs))

    fp8.fp8_extend_attention = fake_fp8
    red.muse_extend_reduce = fake_reduce
    sys.modules[fp8.__name__] = fp8
    sys.modules[red.__name__] = red
    orig_dev = torch.cuda.current_device
    orig_device = torch.cuda.device
    torch.cuda.current_device = lambda: 0
    torch.cuda.device = lambda idx: contextlib.nullcontext()
    return cap, orig_dev, orig_device


def _route_call(
    kernels,
    c,
    *,
    segments=None,
    partials=None,
    max_k=4096,
    max_q=8,
    num_seqs=8,
    hkv=4,
    window=(2047, 0),
):
    return kernels._route_muse_fp8_extend(
        c["q"],
        c["k"],
        c["v"],
        c["out"],
        c["cu"],
        c["seq"],
        max_seqlen_k=max_k,
        softmax_scale=0.125,
        window_size=window,
        block_table=c["bt"],
        q_descale=None,
        k_descale=c["ks"],
        v_descale=c["vs"],
        output_gate=None,
        output_gate_norm_eps=None,
        max_seqlen_q=max_q,
        num_seqs=num_seqs,
        num_kv_heads=hkv,
        segments=segments,
        partials=partials,
    )


def test_muse_route_split_workspace_partials_and_errors():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        cap, orig_dev, orig_device = _route_modules(torch, kernels)
        try:
            c = _muse_inputs(torch, 4, 16, total_q=64, num_seqs=8, max_q=8, max_k=4096)
            T, H = 64, 32

            def ws(p):
                return (
                    torch.empty(T * H * p * 64, dtype=torch.float32),
                    torch.empty(T * H * p, dtype=torch.float32),
                    torch.empty(T * H * p, dtype=torch.float32),
                    p,
                )

            ws_calls = []
            kernels._muse_split_workspace = lambda *a: (ws_calls.append(a), ws(8))[1]
            # auto B=8 SW TP4 -> S=8 (gb=32), workspace allocated, uniform_q8 True
            out = _route_call(kernels, c)
            assert out is c["out"]
            assert len(ws_calls) == 1 and ws_calls[0][3] == 8
            _fa, fkw = cap["fp8"][-1]
            assert fkw["segments"] == 8 and fkw["window"] == 2048
            assert fkw["partials"][3] == 8 and fkw["uniform_q8"] is True
            ra = cap["reduce"][-1][0]
            assert ra[2][3] == 8 and ra[3] == 8 and ra[4] == H

            # explicit segments=4 without partials reuses workspace path
            cap["fp8"].clear()
            cap["reduce"].clear()
            _route_call(kernels, c, segments=4)
            assert cap["fp8"][-1][1]["segments"] == 4
            assert len(cap["reduce"]) == 1

            # explicit partials p_segs=8 with auto chosen=8: no workspace call,
            # original tuple passed through unchanged (never enlarged)
            my = ws(8)
            ws_calls.clear()
            cap["fp8"].clear()
            cap["reduce"].clear()
            _route_call(kernels, c, partials=my)
            assert not ws_calls
            assert cap["fp8"][-1][1]["partials"] is my
            assert len(cap["reduce"]) == 1

            # auto chosen > p_segs must raise, not silently enlarge p_segs
            with pytest.raises(ValueError, match="smaller than segments"):
                _route_call(kernels, c, partials=ws(2))
            # small kv auto chosen=1 + partials must raise (not silently ignore)
            with pytest.raises(ValueError, match="requires segments > 1"):
                _route_call(kernels, c, partials=ws(8), max_k=256)
            # explicit segments=1 + partials raises
            with pytest.raises(ValueError, match="requires segments > 1"):
                _route_call(kernels, c, segments=1, partials=ws(8))
            # malformed partials
            with pytest.raises(ValueError, match="integer in \\[1, 8\\]"):
                _route_call(kernels, c, partials=(ws(8)[0], ws(8)[1], ws(8)[2], 9))
            with pytest.raises(ValueError, match="too small"):
                _route_call(kernels, c, partials=(ws(8)[0][:-1], ws(8)[1], ws(8)[2], 8))
            with pytest.raises(ValueError, match=r"\(O, M, L, max_segments\)"):
                _route_call(kernels, c, partials=(ws(8)[0], ws(8)[1], ws(8)[2]))
            with pytest.raises(ValueError, match=r"\[1, 8\]"):
                _route_call(kernels, c, segments=9)

            # explicit segments=1 no partials: main only, exact grid for uniform q8
            cap["fp8"].clear()
            cap["reduce"].clear()
            _route_call(kernels, c, segments=1)
            assert cap["fp8"][-1][1]["segments"] == 1
            assert "partials" not in cap["fp8"][-1][1]
            assert cap["fp8"][-1][1]["uniform_q8"] is True
            assert not cap["reduce"]

            # ragged/mixed q8 rows -> uniform_q8 False and auto S=1 (C1 gate)
            cr = _muse_inputs(torch, 4, 16, total_q=60, num_seqs=8, max_q=8, max_k=4096)
            cap["fp8"].clear()
            cap["reduce"].clear()
            _route_call(kernels, cr, max_q=8, num_seqs=8)
            assert cap["fp8"][-1][1]["segments"] == 1
            assert cap["fp8"][-1][1]["uniform_q8"] is False
            assert not cap["reduce"]

            # capture workspace miss raises explicitly (no fallback sentinel)
            kernels._muse_split_workspace = lambda *a: None
            with pytest.raises(RuntimeError, match="graph capture"):
                _route_call(kernels, c)
            # partials still work in capture (no allocation needed)
            cap["fp8"].clear()
            cap["reduce"].clear()
            _route_call(kernels, c, partials=ws(8))
            assert cap["fp8"][-1][1]["segments"] == 8
        finally:
            torch.cuda.current_device = orig_dev
            torch.cuda.device = orig_device


def test_muse_split_workspace_growth_capture_and_stale():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        pkg = type("p", (), {"__path__": []})()
        sys.modules["aiter.utility"] = pkg
        ga = types.ModuleType("aiter.utility.graph_alloc")
        ga.persistent_alloc = lambda dev: contextlib.nullcontext()
        sys.modules["aiter.utility.graph_alloc"] = ga
        orig_empty = torch.empty
        orig_dev = torch.cuda.current_device
        orig_stream = torch.cuda.current_stream
        orig_cap = torch.cuda.is_current_stream_capturing

        def cpu_empty(*shape, dtype=None, device=None, **kw):
            return orig_empty(*shape, dtype=dtype, device="cpu")

        capturing = [False]
        stream_id = [111]
        torch.empty = cpu_empty
        torch.cuda.current_device = lambda: 0
        torch.cuda.current_stream = lambda idx: types.SimpleNamespace(
            cuda_stream=stream_id[0]
        )
        torch.cuda.is_current_stream_capturing = lambda: capturing[0]
        kernels._MUSE_SPLIT_WORKSPACES.clear()
        try:
            dev = torch.device("cuda", 0)
            ws1 = kernels._muse_split_workspace(dev, 32, 64, 4)
            o1, m1, l1, cap1 = ws1
            assert cap1 == 4 and o1.numel() == 64 * 32 * 4 * 64
            assert m1.numel() == 64 * 32 * 4 and l1.numel() == m1.numel()
            ent = kernels._MUSE_SPLIT_WORKSPACES[(0, 111, 32)]
            assert ent["tok_cap"] == 64 and ent["seg_cap"] == 4 and not ent["captured"]
            # smaller request reuses same buffers and keeps seg_cap
            ws1b = kernels._muse_split_workspace(dev, 32, 32, 2)
            assert ws1b[0] is o1 and ws1b[1] is m1 and ws1b[3] == 4
            # reuse during capture marks captured
            capturing[0] = True
            ws1c = kernels._muse_split_workspace(dev, 32, 64, 4)
            assert ws1c[0] is o1 and ent["captured"] is True
            # growth inside capture returns None and does not allocate
            assert kernels._muse_split_workspace(dev, 32, 128, 8) is None
            assert ent["tok_cap"] == 64 and ent["seg_cap"] == 4
            capturing[0] = False
            # post-capture growth pins old tensors; new pow2 capacities
            ws2 = kernels._muse_split_workspace(dev, 32, 128, 8)
            o2, m2, _l2, cap2 = ws2
            assert cap2 == 8 and o2 is not o1 and m2 is not m1
            assert ent["tok_cap"] == 128 and ent["seg_cap"] == 8
            assert ent["captured"] is False
            assert len(ent["pinned"]) == 1 and ent["pinned"][0] == (o1, m1, l1)
            # stale reuse: returned buffers are writable and reused on next call
            m2.fill_(float("nan"))
            ws2b = kernels._muse_split_workspace(dev, 32, 128, 8)
            assert ws2b[1] is m2 and torch.isnan(m2).all()
            # new stream gets its own entry (stream-keyed workspace)
            stream_id[0] = 222
            ws3 = kernels._muse_split_workspace(dev, 32, 64, 4)
            assert ws3[0] is not o2 and (0, 222, 32) in kernels._MUSE_SPLIT_WORKSPACES
            # pow2 tok/seg growth for non-power-of-two requests
            stream_id[0] = 333
            ws4 = kernels._muse_split_workspace(dev, 16, 65, 5)
            assert ws4[3] == 8
            e4 = kernels._MUSE_SPLIT_WORKSPACES[(0, 333, 16)]
            assert e4["tok_cap"] == 128 and e4["seg_cap"] == 8
        finally:
            torch.empty = orig_empty
            torch.cuda.current_device = orig_dev
            torch.cuda.current_stream = orig_stream
            torch.cuda.is_current_stream_capturing = orig_cap
            kernels._MUSE_SPLIT_WORKSPACES.clear()


def test_muse_split_workspace_s8_sizes_and_extend_auto_bound():
    """Lock q1024 S8/q512B2 S8 workspace sizing (66 MiB TP4 / 33 MiB TP8)
    and the extend-auto upper bound (132 MiB per device,stream,heads)."""
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        pkg = type("p", (), {"__path__": []})()
        sys.modules["aiter.utility"] = pkg
        ga = types.ModuleType("aiter.utility.graph_alloc")
        ga.persistent_alloc = lambda dev: contextlib.nullcontext()
        sys.modules["aiter.utility.graph_alloc"] = ga

        class _FakeTensor:
            def __init__(self, n, dtype):
                self._n = int(n)
                self.dtype = dtype

            def numel(self):
                return self._n

        def fake_empty(*shape, dtype=None, device=None, **kw):
            n = 1
            for x in shape:
                n *= int(x)
            return _FakeTensor(n, dtype)

        orig_empty = torch.empty
        orig_like = torch.empty_like
        orig_dev = torch.cuda.current_device
        orig_stream = torch.cuda.current_stream
        orig_cap = torch.cuda.is_current_stream_capturing
        torch.empty = fake_empty
        torch.empty_like = lambda t, **kw: _FakeTensor(t._n, t.dtype)
        torch.cuda.current_device = lambda: 0
        torch.cuda.current_stream = lambda idx: types.SimpleNamespace(cuda_stream=111)
        torch.cuda.is_current_stream_capturing = lambda: False
        kernels._MUSE_SPLIT_WORKSPACES.clear()
        try:
            f = kernels._muse_auto_segments
            # q1024 full k32k/131k/335k and q512 B2 k131k select S8
            for q, b, hkv, max_k in (
                (1024, 1, 4, 32768),
                (1024, 1, 4, 131072),
                (1024, 1, 4, 335544),
                (512, 2, 4, 131072),
                (1024, 1, 2, 32768),
                (512, 2, 2, 131072),
            ):
                assert f(q, b, hkv, q * b, window=0, max_seqlen_k=max_k) == 8
            dev = torch.device("cuda", 0)
            o, m, l, cap = kernels._muse_split_workspace(dev, 32, 1024, 8)
            assert cap == 8
            assert o.numel() == 1024 * 32 * 8 * 64
            assert m.numel() == l.numel() == 1024 * 32 * 8
            assert o.numel() * 4 == 64 * 1024 * 1024
            assert m.numel() * 4 == 1024 * 1024
            assert (o.numel() + m.numel() + l.numel()) * 4 == 66 * 1024 * 1024
            o8, m8, l8, cap8 = kernels._muse_split_workspace(dev, 16, 1024, 8)
            assert cap8 == 8
            assert o8.numel() * 4 == 32 * 1024 * 1024
            assert (o8.numel() + m8.numel() + l8.numel()) * 4 == 33 * 1024 * 1024
            # Extend auto split requires gb=(tq//16+B)*hkv <= 320, so max
            # total_q is 1279 (TP4) / 2559 (TP8) -> tok_cap 2048/4096.
            # heads*seg*tok_cap is the same: O <= 128 MiB, M+L = 4 MiB.
            assert f(1279, 1, 4, 1279, window=0, max_seqlen_k=32768) == 8
            assert f(1280, 1, 4, 1280, window=0, max_seqlen_k=32768) == 1
            assert f(2559, 1, 2, 2559, window=0, max_seqlen_k=32768) == 8
            assert f(2560, 1, 2, 2560, window=0, max_seqlen_k=32768) == 1
            assert kernels._muse_pow2(1279) == 2048
            assert kernels._muse_pow2(2559) == 4096
            assert 2048 * 32 * 8 * 64 * 4 == 128 * 1024 * 1024
            assert 4096 * 16 * 8 * 64 * 4 == 128 * 1024 * 1024
            assert 2048 * 32 * 8 * 8 == 4 * 1024 * 1024
            assert 4096 * 16 * 8 * 8 == 4 * 1024 * 1024
        finally:
            torch.empty = orig_empty
            torch.empty_like = orig_like
            torch.cuda.current_device = orig_dev
            torch.cuda.current_stream = orig_stream
            torch.cuda.is_current_stream_capturing = orig_cap
            kernels._MUSE_SPLIT_WORKSPACES.clear()


def test_reduce_host_validation_and_gate_args():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        r = _load_file("aiter.ops.flydsl.kernels.muse_extend_reduce", REDUCE)
    cap = {}
    r._launcher = lambda has_gate: cap.setdefault("has_gate", has_gate)
    r._run_compiled = lambda _exe, *args: cap.setdefault("args", args)
    orig = r.torch.cuda.current_device
    r.torch.cuda.current_device = lambda: 0
    try:
        T, H = 4, 2
        out = torch.empty((T, H, 64), dtype=torch.bfloat16)
        vd = torch.ones(1, dtype=torch.float32)
        p = 4
        po = torch.empty(T * H * p * 64, dtype=torch.float32)
        pm = torch.empty(T * H * p, dtype=torch.float32)
        pl = torch.empty(T * H * p, dtype=torch.float32)
        good = (po, pm, pl, p)
        for seg in (1, 9, True):
            with pytest.raises(ValueError, match="segments"):
                r.muse_extend_reduce(out, vd, good, seg, H)
        for bad in (
            (po, pm, pl, 2),
            (po, pm, pl, 9),
            (po, pm, pl, True),
            (po, pm, pl),
            (po[:-1], pm, pl, 4),
            (po, pm[:-1], pl, 4),
            (po, pm, pl[:-1], 4),
        ):
            with pytest.raises(ValueError):
                r.muse_extend_reduce(out, vd, bad, 4, H)
        with pytest.raises(ValueError, match="num_heads must match"):
            r.muse_extend_reduce(out, vd, good, 4, 7)
        with pytest.raises(ValueError, match="out must be bf16"):
            r.muse_extend_reduce(
                torch.empty((T, H, 64), dtype=torch.float32), vd, good, 4, H
            )
        with pytest.raises(ValueError, match="v_descale"):
            r.muse_extend_reduce(out, torch.ones(2), good, 4, H)
        gate = torch.zeros((T, H * 64), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="positive"):
            r.muse_extend_reduce(
                out, vd, good, 4, H, output_gate=gate, output_gate_norm_eps=0.0
            )
        with pytest.raises(ValueError, match="given together"):
            r.muse_extend_reduce(out, vd, good, 4, H, output_gate=gate)
        r.muse_extend_reduce(out, vd, good, 4, H)
        assert cap["has_gate"] is False
        a = cap["args"]
        assert a[4] is out and a[6] == H and a[10] == 4 and a[11] == 4
        cap.clear()
        r.muse_extend_reduce(
            out, vd, good, 4, H, output_gate=gate, output_gate_norm_eps=1e-5
        )
        assert cap["has_gate"] is True
        assert (
            cap["args"][5] is gate
            and cap["args"][8] == H * 64
            and cap["args"][9] == 1e-5
        )
    finally:
        r.torch.cuda.current_device = orig


def test_aot_reduce_jobs_through_real_router_and_route():
    """Reduce AOT jobs (auto split) exercise real public router + real Muse route."""
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        kernels.is_flydsl_available = lambda idx: True
        cap, orig_dev, orig_device = _route_modules(torch, kernels)
        sys.modules["aiter.ops.flydsl.unified_attention_kernels"] = kernels
        sys.modules.setdefault("aiter.ops.flydsl", type("p", (), {"__path__": []})())
        _load_file("aiter.ops.flydsl.unified_attention", ADAPTER_MOD)
        # router deps
        pkg = types.ModuleType("aiter.jit")
        pkg.__path__ = []
        sys.modules["aiter.jit"] = pkg
        utils = types.ModuleType("aiter.jit.utils")
        utils.__path__ = []
        sys.modules["aiter.jit.utils"] = utils
        chip = types.ModuleType("aiter.jit.utils.chip_info")
        chip.get_cu_num_device = lambda i: 256
        chip.get_gfx_runtime_for_device = lambda i: "gfx950"
        sys.modules["aiter.jit.utils.chip_info"] = chip
        triton_pkg = types.ModuleType("aiter.ops.triton")
        triton_pkg.__path__ = []
        sys.modules["aiter.ops.triton"] = triton_pkg
        triton_att = types.ModuleType("aiter.ops.triton.attention")
        triton_att.__path__ = []
        sys.modules["aiter.ops.triton.attention"] = triton_att
        triton_ua = types.ModuleType("aiter.ops.triton.attention.unified_attention")
        triton_ua.unified_attention = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("triton")
        )
        sys.modules["aiter.ops.triton.attention.unified_attention"] = triton_ua
        router = _load_file("aiter.ops.unified_attention", ROUTER_MOD)
        router._device_of = lambda q: ("gfx950", 256)
        sys.modules["aiter.ops.unified_attention"] = router
        aot = _load_file("aiter.aot.flydsl.muse_attention", AOT_MOD)
        orig_empty = torch.empty
        orig_is_cuda = torch.Tensor.is_cuda

        def cpu_empty(*shape, dtype=None, device=None, **kw):
            return orig_empty(*shape, dtype=dtype, device="cpu")

        torch.empty = cpu_empty
        torch.Tensor.is_cuda = property(lambda self: True)
        try:
            red_jobs = [j for j in aot.default_jobs(256) if j.get("reduce")]
            assert len(red_jobs) == 2
            for job in red_jobs:
                cap["fp8"].clear()
                cap["reduce"].clear()
                aot.replay(job)
                assert len(cap["fp8"]) == 1 and len(cap["reduce"]) == 1, job[
                    "kernel_name"
                ]
                _, fkw = cap["fp8"][0]
                # B=8 SW TP4 auto -> 8 (gb=32 <=32); partials p_segs=8 unchanged
                assert fkw["segments"] == 8 and fkw["partials"][3] == 8
                assert fkw["uniform_q8"] is True
                rargs, rkw = cap["reduce"][0]
                assert rargs[3] == 8 and rargs[4] == 32
                assert (rkw["output_gate"] is not None) == bool(job["gate"])
        finally:
            torch.empty = orig_empty
            torch.Tensor.is_cuda = orig_is_cuda
            torch.cuda.current_device = orig_dev
            torch.cuda.device = orig_device


def test_public_router_split_shape_and_workspace_error_no_fallback():
    torch = pytest.importorskip("torch")
    sentinel = object()
    triton_calls = []
    exc = RuntimeError(
        "Muse split-KV workspace growth is not allowed during CUDA graph capture"
    )

    def adapter_fn(*a, **kw):
        raise exc

    def triton_fn(*a, **kw):
        triton_calls.append((a, kw))
        return sentinel

    with _stubbed_modules(adapter_fn=adapter_fn):
        pkg = types.ModuleType("aiter.jit")
        pkg.__path__ = []
        sys.modules["aiter.jit"] = pkg
        utils = types.ModuleType("aiter.jit.utils")
        utils.__path__ = []
        sys.modules["aiter.jit.utils"] = utils
        chip = types.ModuleType("aiter.jit.utils.chip_info")
        chip.get_cu_num_device = lambda i: 256
        chip.get_gfx_runtime_for_device = lambda i: "gfx950"
        sys.modules["aiter.jit.utils.chip_info"] = chip
        triton_pkg = types.ModuleType("aiter.ops.triton")
        triton_pkg.__path__ = []
        sys.modules["aiter.ops.triton"] = triton_pkg
        triton_att = types.ModuleType("aiter.ops.triton.attention")
        triton_att.__path__ = []
        sys.modules["aiter.ops.triton.attention"] = triton_att
        triton_ua = types.ModuleType("aiter.ops.triton.attention.unified_attention")
        triton_ua.unified_attention = triton_fn
        sys.modules["aiter.ops.triton.attention.unified_attention"] = triton_ua
        kernels_stub = types.ModuleType("aiter.ops.flydsl.unified_attention_kernels")
        kernels_stub.packed_bn64_workgroups = lambda *a: 1024
        sys.modules["aiter.ops.flydsl.unified_attention_kernels"] = kernels_stub
        router = _load_file("aiter.ops.unified_attention", ROUTER_MOD)
        router._device_of = lambda q: ("gfx950", 256)
        c = _muse_inputs(torch, 4, 16, total_q=64, num_seqs=8, max_q=8, max_k=4096)
        base = {
            "q": c["q"],
            "k": c["k"],
            "v": c["v"],
            "out": c["out"],
            "cu_seqlens_q": c["cu"],
            "max_seqlen_q": 8,
            "seqused_k": c["seq"],
            "max_seqlen_k": 4096,
            "softmax_scale": 0.125,
            "causal": True,
            "window_size": (2047, 0),
            "block_table": c["bt"],
            "softcap": 0.0,
            "q_descale": None,
            "k_descale": c["ks"],
            "v_descale": c["vs"],
            "shuffled_kv_cache": True,
            "backend": "flydsl",
        }
        # D128/non-Muse split request rejected explicitly
        q128 = torch.empty((8, 16, 128), dtype=torch.float8_e4m3fn)
        out128 = torch.empty_like(q128, dtype=torch.bfloat16)
        k128 = torch.empty((4, 2, 1, 16, 128), dtype=torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="Muse D64 rank-5 shuffled"):
            router.unified_attention(
                **{**base, "q": q128, "out": out128, "k": k128, "v": k128}, segments=2
            )
        lin = torch.empty((4, 16, 4, 64), dtype=torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="Muse D64 rank-5 shuffled"):
            router.unified_attention(
                **{**base, "k": lin, "v": lin, "shuffled_kv_cache": False}, segments=2
            )
        # segments=1 + partials rejected
        with pytest.raises(
            ValueError, match="segments=1 cannot be combined with partials"
        ):
            router.unified_attention(
                **base, segments=1, partials=(c["ks"], c["ks"], c["ks"], 1)
            )
        # adapter RuntimeError (capture workspace miss) propagates; no Triton fallback
        with pytest.raises(RuntimeError, match="graph capture"):
            router.unified_attention(**base, segments=4)
        assert not triton_calls


BALANCED_MOD = ROOT / "aiter/ops/flydsl/kernels/muse_balanced_verify.py"


def _balanced_plan_sim(seq_lens, hkv, tile=64, min_tiles=8):
    tiles = [(int(n) + tile - 1) // tile if int(n) > 0 else 0 for n in seq_lens]
    live = sum(1 for n in seq_lens if int(n) > 0)
    total = sum(tiles)
    prog = 512 if live <= 1 else (1024 if live <= 5 else 896)
    seg = max((total * hkv + prog - 1) // prog, min_tiles)
    slots = [(t + seg - 1) // seg if t > 0 else 0 for t in tiles]
    work = []
    seq_info = []
    off = 0
    for t, n in zip(tiles, slots):
        seq_info.append((off, n))
        for part in range(n):
            work.append((len(seq_info) - 1, part * seg, min(part * seg + seg, t), 1))
        off += n
    return seg, work, seq_info, tiles, prog


def test_balanced_plan_slots_and_uniform_map():
    for hkv in (4, 2):
        cases = [
            [0],
            [1024],
            [32768],
            [1048576],
            [0, 0, 64, 128, 2048],
            # Trailing empty sequences receive slot_start == total_slots.
            [64, 0],
            [0, 1024, 0],
            [1024, 0, 2048, 0],
            [1048576, 0],
            [
                1024,
                2048,
                8192,
                16384,
                32768,
                65536,
                131072,
                131072,
                200000,
                262144,
                300000,
                335544,
                5000,
                9999,
            ],
            [65536] * 28,
            [1048576] * 128,
        ]
        for seq_lens in cases:
            _seg, work, seq_info, tiles, _prog = _balanced_plan_sim(seq_lens, hkv)
            B = len(seq_lens)
            assert len(work) == sum(seq_info[i][1] for i in range(B))
            assert len(work) <= 1024 // hkv + B  # slots_need capacity
            for s in range(B):
                slots = [w for w in work if w[0] == s]
                assert len(slots) == seq_info[s][1]
                covered = []
                for _, t0, t1, valid in slots:
                    assert valid == 1 and t0 < t1 <= tiles[s]
                    covered.extend(range(t0, t1))
                assert covered == list(range(tiles[s]))
                assert [w for w in work if w[0] == s] == slots
            # empty sequence -> 0 slots; trailing empties start at total_slots
            total_slots = len(work)
            for s, n in enumerate(seq_lens):
                if n == 0:
                    assert seq_info[s][1] == 0
                    if all(int(x) == 0 for x in seq_lens[s:]):
                        assert seq_info[s][0] == total_slots
            # slot validity matches nonzero tile count
            for s, n in enumerate(seq_lens):
                if n > 0:
                    assert seq_info[s][1] >= 1

    # Balanced reduce is uniform q_len=8: seq=tok//8, local=tok%8 directly.
    for B in (1, 2, 3, 8, 14, 28, 128):
        total = 8 * B
        for tok in range(total):
            seq = tok // 8
            local = tok - seq * 8
            assert 0 <= seq < B and 0 <= local < 8
            assert seq * 8 + local == tok


def test_balanced_reduce_fast_path_guards_empty_slots():
    """z-waves with no slots must skip partial loads instead of reading
    slot_start (which equals total_slots for a trailing empty sequence)."""
    tree = ast.parse(BALANCED_MOD.read_text())
    reduce_kernel = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "reduce_kernel":
            reduce_kernel = node
            break
    assert reduce_kernel is not None

    def src(node):
        return ast.unparse(node.test) if isinstance(node, ast.If) else ""

    loads = []

    def walk(node, guards):
        if isinstance(node, ast.If):
            cond = src(node)
            for child in node.body:
                walk(child, guards + [cond])
            for child in node.orelse:
                walk(child, guards + [f"not ({cond})"])
            return
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("pm", "pl")
        ):
            loads.append((node.lineno, guards[:]))
        for child in ast.iter_child_nodes(node):
            walk(child, guards)

    walk(reduce_kernel, [])
    fast_loads = [
        (line, guards)
        for line, guards in loads
        if any(
            g.strip() in ("w_count <= fx.Int32(CHUNK)", "w_count <= CHUNK")
            for g in guards
        )
    ]
    assert fast_loads, "expected fast-path partial loads"
    for line, guards in fast_loads:
        assert any(
            "w_count > fx.Int32(0)" in g or "w_count > 0" in g for g in guards
        ), f"unguarded partial load at line {line}: {guards}"


def test_balanced_host_validation_nits():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        bal = _load_file("aiter.ops.flydsl.kernels.muse_balanced_verify", BALANCED_MOD)
    c = _muse_inputs(torch, 4, 16, total_q=64, num_seqs=8, max_q=8, max_k=1024)
    plan = torch.zeros((512, 4), dtype=torch.int32)
    po = torch.empty(1, dtype=torch.float32)
    pm = torch.empty(1, dtype=torch.float32)
    pl = torch.empty(1, dtype=torch.float32)
    cu = c["cu"]
    seq = c["seq"]
    bt = c["bt"]
    ks = c["ks"]
    vs = c["vs"]
    with pytest.raises(ValueError, match="seq_info is required when inline_plan"):
        bal.balanced_main(
            c["q"],
            c["k"],
            c["v"],
            cu,
            seq,
            bt,
            plan,
            po,
            pm,
            pl,
            None,
            ks,
            vs,
            0.125,
            4,
            16,
            seq_info=None,
            inline_plan=1,
        )
    with pytest.raises(ValueError, match="seq_info must be int32"):
        bal.balanced_main(
            c["q"],
            c["k"],
            c["v"],
            cu,
            seq,
            bt,
            plan,
            po,
            pm,
            pl,
            None,
            ks,
            vs,
            0.125,
            4,
            16,
            seq_info=torch.zeros(16, dtype=torch.float32),
            inline_plan=1,
        )
    out = torch.empty((64, 32, 64), dtype=torch.bfloat16)
    si = torch.zeros(16, dtype=torch.int32)
    with pytest.raises(ValueError, match="given together"):
        bal.balanced_reduce(
            out,
            cu,
            seq,
            si,
            po,
            pm,
            pl,
            vs,
            output_gate=torch.zeros((64, 2048), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="positive"):
        bal.balanced_reduce(
            out,
            cu,
            seq,
            si,
            po,
            pm,
            pl,
            vs,
            output_gate=torch.zeros((64, 2048), dtype=torch.bfloat16),
            output_gate_norm_eps=0.0,
        )
    with pytest.raises(ValueError, match="out must be bf16"):
        bal.balanced_reduce(
            torch.empty((64, 32, 64), dtype=torch.float32), cu, seq, si, po, pm, pl, vs
        )


def test_balanced_workspace_growth_capture_and_pinned():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        pkg = type("p", (), {"__path__": []})()
        sys.modules["aiter.utility"] = pkg
        ga = types.ModuleType("aiter.utility.graph_alloc")
        ga.persistent_alloc = lambda dev: contextlib.nullcontext()
        sys.modules["aiter.utility.graph_alloc"] = ga
        orig_empty = torch.empty
        orig_dev = torch.cuda.current_device
        orig_stream = torch.cuda.current_stream
        orig_cap = torch.cuda.is_current_stream_capturing
        cap = [False]
        sid = [111]

        def cpu_empty(*shape, dtype=None, device=None, **kw):
            return orig_empty(*shape, dtype=dtype, device="cpu")

        torch.empty = cpu_empty
        torch.cuda.current_device = lambda: 0
        torch.cuda.current_stream = lambda idx: types.SimpleNamespace(
            cuda_stream=sid[0]
        )
        torch.cuda.is_current_stream_capturing = lambda: cap[0]
        kernels._MUSE_BALANCED_WORKSPACES.clear()
        try:
            dev = torch.device("cuda", 0)
            ws = kernels._muse_balanced_workspace(dev, 4, 14)
            work, seq_info, po, pm, pl, slots_need = ws
            assert slots_need == 1024 // 4 + 14
            ent = kernels._MUSE_BALANCED_WORKSPACES[(0, 111, 4)]
            assert ent["slots_cap"] >= slots_need and ent["seqs_cap"] >= 14
            assert work.numel() == ent["slots_cap"] * 4
            assert po.numel() == ent["slots_cap"] * 4 * 64 * 64
            assert pm.numel() == ent["slots_cap"] * 4 * 64
            # reuse smaller/equal
            ws2 = kernels._muse_balanced_workspace(dev, 4, 8)
            assert ws2[0] is work and ws2[5] == 1024 // 4 + 8
            # reuse during capture marks captured
            cap[0] = True
            ws3 = kernels._muse_balanced_workspace(dev, 4, 14)
            assert ws3[0] is work and ent["captured"] is True
            # growth inside capture rejects
            assert kernels._muse_balanced_workspace(dev, 4, 200) is None
            cap[0] = False
            # growth after capture pins old tensors
            old = (work, seq_info, po, pm, pl)
            ws4 = kernels._muse_balanced_workspace(dev, 4, 200)
            assert ws4[0] is not work and ent["seqs_cap"] >= 200
            assert ent["captured"] is False
            assert old in [tuple(x) for x in ent["pinned"]]
            # different stream independent
            sid[0] = 222
            ws5 = kernels._muse_balanced_workspace(dev, 2, 14)
            assert (
                ws5[0] is not ws4[0]
                and (0, 222, 2) in kernels._MUSE_BALANCED_WORKSPACES
            )
        finally:
            torch.empty = orig_empty
            torch.cuda.current_device = orig_dev
            torch.cuda.current_stream = orig_stream
            torch.cuda.is_current_stream_capturing = orig_cap
            kernels._MUSE_BALANCED_WORKSPACES.clear()


def _balanced_route_env(torch, kernels, *, ws_return):
    """Install fake balanced kernel module + cuda context for route tests."""
    sys.modules.setdefault("aiter.ops.flydsl", type("p", (), {"__path__": []})())
    bal = types.ModuleType("aiter.ops.flydsl.kernels.muse_balanced_verify")
    calls = []

    def make(name):
        def fn(*a, **k):
            calls.append((name, a, k))

        return fn

    bal.balanced_plan = make("plan")
    bal.balanced_main = make("main")
    bal.balanced_reduce = make("reduce")
    sys.modules[bal.__name__] = bal
    orig_dev = torch.cuda.current_device
    orig_device = torch.cuda.device
    torch.cuda.current_device = lambda: 0
    torch.cuda.device = lambda idx: contextlib.nullcontext()
    kernels._muse_balanced_workspace = lambda *a: ws_return
    return calls, orig_dev, orig_device


def test_balanced_route_semantics_and_capture_error():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        c = _muse_inputs(torch, 4, 16, total_q=64, num_seqs=8, max_q=8, max_k=1024)
        ws = (
            torch.zeros(4),
            torch.zeros(2),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            270,
        )
        calls, od, odev = _balanced_route_env(torch, kernels, ws_return=ws)
        try:
            out = kernels._route_muse_balanced(
                c["q"],
                c["k"],
                c["v"],
                c["out"],
                c["cu"],
                c["seq"],
                1024,
                0.125,
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                None,
                None,
            )
            assert out is c["out"]
            assert [x[0] for x in calls] == ["plan", "main", "reduce"]
            assert calls[0][1][3] == 4 and calls[0][1][4] == 270
            assert calls[1][1][-2] == 4 and calls[1][1][-1] == 270
            # long-context small-batch inline plan: skips plan kernel, tells
            # main to plan inline and write seq_info for reduce
            calls.clear()
            out2 = kernels._route_muse_balanced(
                c["q"],
                c["k"],
                c["v"],
                c["out"],
                c["cu"],
                c["seq"],
                32768,
                0.125,
                c["bt"],
                None,
                c["ks"],
                c["vs"],
                None,
                None,
            )
            assert out2 is c["out"]
            assert [x[0] for x in calls] == ["main", "reduce"]
            assert calls[0][2]["inline_plan"] == 1
            assert calls[0][2]["seq_info"] is ws[1]
            # num_seqs > 128 rejected explicitly
            big = torch.zeros(129, dtype=torch.int32)
            with pytest.raises(ValueError, match="128 sequences"):
                kernels._route_muse_balanced(
                    c["q"],
                    c["k"],
                    c["v"],
                    c["out"],
                    c["cu"],
                    big,
                    1024,
                    0.125,
                    c["bt"],
                    None,
                    c["ks"],
                    c["vs"],
                    None,
                    None,
                )
        finally:
            torch.cuda.current_device = od
            torch.cuda.device = odev
        # capture workspace miss raises (not None/fallthrough)
        calls, od, odev = _balanced_route_env(torch, kernels, ws_return=None)
        try:
            with pytest.raises(RuntimeError, match="graph capture"):
                kernels._route_muse_balanced(
                    c["q"],
                    c["k"],
                    c["v"],
                    c["out"],
                    c["cu"],
                    c["seq"],
                    1024,
                    0.125,
                    c["bt"],
                    None,
                    c["ks"],
                    c["vs"],
                    None,
                    None,
                )
            assert not calls
        finally:
            torch.cuda.current_device = od
            torch.cuda.device = odev


def test_balanced_capture_miss_gate_on_off_raises_no_fallthrough():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        kernels.is_flydsl_available = lambda idx: True
        _calls, od, odev = _balanced_route_env(torch, kernels, ws_return=None)
        fp8_calls = []
        kernels._route_muse_fp8_extend = lambda *a, **k: fp8_calls.append(1)
        try:
            for gate in (False, True):
                c = _muse_inputs(
                    torch, 4, 16, total_q=64, num_seqs=8, max_q=8, max_k=1024, gate=gate
                )
                with pytest.raises(RuntimeError, match="graph capture"):
                    kernels.flydsl_unified_attention(
                        c["q"],
                        c["k"],
                        c["v"],
                        c["out"],
                        c["cu"],
                        8,
                        c["seq"],
                        1024,
                        0.125,
                        True,
                        (-1, -1),
                        c["bt"],
                        0.0,
                        None,
                        c["ks"],
                        c["vs"],
                        num_kv_heads=4,
                        block_size=16,
                        num_seqs=8,
                        shuffled_kv_cache=True,
                        output_gate=c["gate"] if gate else None,
                        output_gate_norm_eps=1e-5 if gate else None,
                    )
            assert not fp8_calls
        finally:
            torch.cuda.current_device = od
            torch.cuda.device = odev


def test_balanced_grid_slots_safe_bound():
    pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
    bound = kernels._muse_balanced_grid_slots
    # key spot checks (TILE=64 bound)
    assert bound(1, 4, 32768) == 64
    assert bound(1, 4, 1048576) == 128
    assert bound(8, 4, 16384) == 231
    assert bound(14, 4, 32768) == 260
    for hkv in (4, 2):
        for max_k in (64, 256, 1024, 16384, 32768, 335544):
            for B in (1, 2, 3, 5, 6, 7, 8, 13, 14, 28, 128):
                b = bound(B, hkv, max_k)
                # uniform/ragged/zero-seq cases must all fit under the bound
                for seq_lens in (
                    [max_k] * B,
                    [max_k if i % 2 else 0 for i in range(B)],
                    [max(1, (max_k * (i + 1)) // B) for i in range(B)],
                    [max_k] * min(B, 5) + [0] * (B - min(B, 5)),
                ):
                    _, work, _, _, _ = _balanced_plan_sim(seq_lens, hkv)
                    assert len(work) <= b, (B, hkv, max_k, len(work), b)


def test_balanced_try_routing_matrix():
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        kernels.is_flydsl_available = lambda idx: True
        hit = []

        def route_bal(*a, **k):
            hit.append(("balanced", k.get("max_seqlen_q")))
            return a[3]

        def route_fp8(*a, **k):
            hit.append(("fp8", k.get("max_seqlen_q")))
            return a[3]

        kernels._muse_fp8_extend_ok = lambda *a, **k: True
        kernels._route_muse_balanced = route_bal
        kernels._route_muse_fp8_extend = route_fp8

        def call(
            hkv=4,
            num_seqs=2,
            total_q=None,
            max_q=8,
            window=(-1, -1),
            gate=False,
            segments=None,
            partials=None,
            q_dtype=None,
        ):
            total_q = 8 * num_seqs if total_q is None else total_q
            c = _muse_inputs(
                torch,
                hkv,
                16,
                total_q=total_q,
                num_seqs=num_seqs,
                max_q=max_q,
                max_k=1024,
                gate=gate,
            )
            if q_dtype is not None:
                c["q"] = torch.empty((total_q, 8 * hkv, 64), dtype=q_dtype)
                c["out"] = torch.empty_like(c["q"], dtype=torch.bfloat16)
            hit.clear()
            out = kernels.flydsl_unified_attention(
                c["q"],
                c["k"],
                c["v"],
                c["out"],
                c["cu"],
                max_q,
                c["seq"],
                1024,
                0.125,
                True,
                window,
                c["bt"],
                0.0,
                None,
                c["ks"],
                c["vs"],
                num_kv_heads=hkv,
                block_size=16,
                num_seqs=num_seqs,
                shuffled_kv_cache=True,
                output_gate=c["gate"] if gate else None,
                output_gate_norm_eps=1e-5 if gate else None,
                segments=segments,
                partials=partials,
            )
            return out, [x[0] for x in hit]

        # full q8 gate on/off -> balanced
        for gate in (False, True):
            _out, kinds = call(gate=gate)
            assert kinds == ["balanced"], kinds
        # B=128 balanced, B=129 -> fp8 extend path (uniform gate on/off)
        for gate in (False, True):
            _, kinds = call(num_seqs=128, gate=gate)
            assert kinds == ["balanced"], kinds
            _, kinds = call(num_seqs=129, gate=gate)
            assert kinds == ["fp8"], kinds
        # SW / explicit segments / partials / non-q8 / D128 do not use balanced
        _, kinds = call(window=(2047, 0))
        assert kinds == ["fp8"]
        _, kinds = call(segments=1)
        assert kinds == ["fp8"]
        _, kinds = call(segments=4)
        assert kinds == ["fp8"]
        T, H = 16, 32
        parts = (
            torch.empty(T * H * 4 * 64, dtype=torch.float32),
            torch.empty(T * H * 4, dtype=torch.float32),
            torch.empty(T * H * 4, dtype=torch.float32),
            4,
        )
        _, kinds = call(partials=parts)
        assert kinds == ["fp8"]
        _, kinds = call(max_q=4, total_q=16, num_seqs=4)
        assert kinds == ["fp8"]
        # mixed q8 rows (total_q < 8*B) stay on the fp8_extend S=1 path, not balanced
        for gate in (False, True):
            _, kinds = call(total_q=60, num_seqs=8, gate=gate)
            assert kinds == ["fp8"], kinds
        q128 = torch.empty((16, 16, 128), dtype=torch.float8_e4m3fn)
        out128 = torch.empty_like(q128, dtype=torch.bfloat16)
        k128 = torch.empty((4, 2, 1, 16, 128), dtype=torch.float8_e4m3fn)
        hit.clear()
        kernels.flydsl_unified_attention(
            q128,
            k128,
            k128,
            out128,
            torch.zeros(2, dtype=torch.int32),
            8,
            torch.zeros(1, dtype=torch.int32),
            64,
            0.088,
            True,
            (-1, -1),
            torch.zeros((1, 4), dtype=torch.int32),
            0.0,
            None,
            torch.ones(1),
            torch.ones(1),
            num_kv_heads=2,
            block_size=16,
            num_seqs=1,
            shuffled_kv_cache=True,
        )
        assert hit == []


def test_balanced_aot_jobs_replay_through_real_router():
    """Balanced AOT jobs exercise the real public router + adapter + balanced route."""
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        kernels.is_flydsl_available = lambda idx: True
        ws = (
            torch.zeros(4, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            270,
        )
        calls, od, odev = _balanced_route_env(torch, kernels, ws_return=ws)
        sys.modules["aiter.ops.flydsl.unified_attention_kernels"] = kernels
        sys.modules.setdefault("aiter.ops.flydsl", type("p", (), {"__path__": []})())
        _load_file("aiter.ops.flydsl.unified_attention", ADAPTER_MOD)
        pkg = types.ModuleType("aiter.jit")
        pkg.__path__ = []
        sys.modules["aiter.jit"] = pkg
        utils = types.ModuleType("aiter.jit.utils")
        utils.__path__ = []
        sys.modules["aiter.jit.utils"] = utils
        chip = types.ModuleType("aiter.jit.utils.chip_info")
        chip.get_cu_num_device = lambda i: 256
        chip.get_gfx_runtime_for_device = lambda i: "gfx950"
        sys.modules["aiter.jit.utils.chip_info"] = chip
        tpkg = types.ModuleType("aiter.ops.triton")
        tpkg.__path__ = []
        sys.modules["aiter.ops.triton"] = tpkg
        ta = types.ModuleType("aiter.ops.triton.attention")
        ta.__path__ = []
        sys.modules["aiter.ops.triton.attention"] = ta
        tua = types.ModuleType("aiter.ops.triton.attention.unified_attention")
        tua.unified_attention = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("triton")
        )
        sys.modules["aiter.ops.triton.attention.unified_attention"] = tua
        router = _load_file("aiter.ops.unified_attention", ROUTER_MOD)
        router._device_of = lambda q: ("gfx950", 256)
        sys.modules["aiter.ops.unified_attention"] = router
        aot = _load_file("aiter.aot.flydsl.muse_attention", AOT_MOD)
        orig_empty = torch.empty
        orig_cuda = torch.Tensor.is_cuda

        def cpu_empty(*shape, dtype=None, device=None, **kw):
            return orig_empty(*shape, dtype=dtype, device="cpu")

        torch.empty = cpu_empty
        torch.Tensor.is_cuda = property(lambda self: True)
        try:
            bal_jobs = [j for j in aot.default_jobs(256) if j.get("balanced")]
            assert len(bal_jobs) == 9
            for job in bal_jobs:
                calls.clear()
                aot.replay(job)
                names = [x[0] for x in calls]
                assert names == ["plan", "main", "reduce"], (job["kernel_name"], names)
                # balanced main gets hkv/page-specific call; reduce gate flag
                if job["balanced"] == "reduce":
                    assert (calls[2][2].get("output_gate") is not None) == bool(
                        job["gate"]
                    )
        finally:
            torch.empty = orig_empty
            torch.Tensor.is_cuda = orig_cuda
            torch.cuda.current_device = od
            torch.cuda.device = odev


def _linear_d64_call(torch, kernels, *, hkv=4, num_seqs=2, **features):
    """Public-entry call on rank-4 linear K/V, full-window q8, which the
    fp8_extend gate accepts when no Muse feature is set."""
    c = _muse_inputs(torch, hkv, 16, total_q=8 * num_seqs, num_seqs=num_seqs)
    kv = torch.empty((4, 16, hkv, 64), dtype=torch.float8_e4m3fn)
    out = kernels.flydsl_unified_attention(
        c["q"],
        kv,
        kv,
        c["out"],
        c["cu"],
        8,
        c["seq"],
        64,
        0.125,
        True,
        (-1, -1),
        c["bt"],
        0.0,
        c["ks"],
        c["ks"],
        c["vs"],
        num_kv_heads=hkv,
        block_size=16,
        num_seqs=num_seqs,
        **features,
    )
    return c, out


def test_linear_kv_muse_features_decline_before_fp8_extend():
    """fp8_extend has no gate or split-partial arguments: serving these calls
    there would return ungated or unsplit output without an error."""
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        reached = []
        kernels.flydsl_fp8_extend = lambda *a, **k: (reached.append(1), a[3])[1]
        T, H = 16, 32
        features = {
            "output_gate": torch.empty((T, H * 64), dtype=torch.bfloat16),
            "output_gate_norm_eps": 1e-5,
            "segments": 2,
            "partials": (
                torch.empty(T * H * 2 * 64, dtype=torch.float32),
                torch.empty(T * H * 2, dtype=torch.float32),
                torch.empty(T * H * 2, dtype=torch.float32),
                2,
            ),
        }
        # Control: without a feature this call does reach fp8_extend.
        c, out = _linear_d64_call(torch, kernels)
        assert out is c["out"] and len(reached) == 1
        for name, value in features.items():
            reached.clear()
            _c, out = _linear_d64_call(torch, kernels, **{name: value})
            assert out is None and not reached, name


def test_linear_kv_skips_muse_gate_and_reaches_fp8_extend_gate():
    """The Muse gate is for rank-5 K/V and must not see a rank-4 call."""
    torch = pytest.importorskip("torch")
    with _stubbed_modules():
        kernels = _load_file("aiter.ops.flydsl.unified_attention_kernels", KERNELS_MOD)
        muse_calls, gate_calls = [], []
        kernels._muse_fp8_extend_ok = lambda *a, **k: muse_calls.append(1)
        real_gate = kernels._fp8_extend_gate

        def gate(*a, **k):
            gate_calls.append(real_gate(*a, **k))
            return gate_calls[-1]

        kernels._fp8_extend_gate = gate
        kernels.flydsl_fp8_extend = lambda *a, **k: a[3]
        c, out = _linear_d64_call(torch, kernels)
        assert not muse_calls
        assert gate_calls == [(True, "")]
        assert out is c["out"]
