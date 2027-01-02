#!/usr/bin/env python3
"""Benchmark and numerical/address-safety verification for the gfx1250 Native FP8xFP4 Sparse MLA prototype."""

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

os.environ.pop("ROCPROFILER_REGISTER_LIBRARY", None)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from aiter.ops.mla_sparse_prefill_v41_asm import (
    _asm_sparse_prefill_v41,
    _auto_v41_asm_splits,
)
from aiter.utility import dtypes
from aiter.utility.fp4_utils import f32_to_mxfp4, mxfp4_to_f32
from op_tests.test_mla_sparse_prefill import (
    _make_inputs_v41,
    _prepare_v41_qo_inputs,
    _qo_dequantize,
    _qo_rotate,
    _ref_mla_sparse_prefill_qo,
)


def build_shared_library(hip_src: Path, so_path: Path) -> None:
    cmd = [
        "hipcc",
        "-O3",
        "-shared",
        "-fPIC",
        "--offload-arch=gfx1250",
        "-std=c++20",
        str(hip_src),
        "-o",
        str(so_path),
    ]
    print(f"Compiling prototype shared library: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def load_library(so_path: Path, force_build: bool = False) -> ctypes.CDLL:
    hip_src = SCRIPT_DIR / "mla_fp8xfp4_gfx1250.hip"
    if force_build or not so_path.exists():
        build_shared_library(hip_src, so_path)

    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    lib.launch_c4_mla_native_fp8xfp4.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        vp, vp, vp, vp, vp,
    ]
    lib.launch_c4_mla_native_32x16x128_f4.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ctypes.c_float, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        vp, vp, vp, vp, vp,
    ]
    lib.launch_c4_mla_dropin_v41.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ctypes.c_float, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        vp, vp, vp, vp, vp,
    ]
    return lib


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def make_paged16_dual_nvfp4(real_kv: torch.Tensor):
    """Quantize [Pc, D] (Pc multiple of 16, block_size=16) with shared 16x16 tile E4M3 scales.

    For single-buffer latent MLA where K and V read the same 4-bit nibbles `q_fp4`:
    quantizing each 16x16 tile [page p, dim_blk b] with one shared E4M3 scale `s_tile[p, b]`
    makes both row-axis scale16 (`ukv_kscale[tok, b] = s_tile[tok//16, b]`) and token-axis
    scale16 (`v_blk_scale[p, d] = s_tile[p, d//16]`) exact for the same 4-bit buffer `ukv`.
    """
    pc, d = real_kv.shape
    assert pc % 16 == 0 and d % 16 == 0
    pages = pc // 16
    dblks = d // 16
    tiles = real_kv.reshape(pages, 16, dblks, 16).float()
    amax = tiles.abs().amax(dim=(1, 3))  # [pages, dblks]
    s_e4 = (amax / 6.0).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
    s_f32 = s_e4.float()[:, None, :, None]
    q_u8 = f32_to_mxfp4((tiles / s_f32).reshape(pc, d)).view(torch.uint8)
    deq = (mxfp4_to_f32(q_u8).reshape(pages, 16, dblks, 16) * s_f32).reshape(pc, d)

    ukv_kscale = s_e4[:, None, :].expand(pages, 16, dblks).contiguous().reshape(pc, dblks).view(torch.uint8)
    v_blk_scale = s_e4[:, :, None].expand(pages, dblks, 16).contiguous().reshape(pages, d).view(torch.uint8)
    return q_u8, ukv_kscale, v_blk_scale, deq


def bench_us(fn, warmup=20, iters=120, use_graph=True):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if use_graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            s_ev[i].record()
            g.replay()
            e_ev[i].record()
        torch.cuda.synchronize()
    else:
        s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            s_ev[i].record()
            fn()
            e_ev[i].record()
        torch.cuda.synchronize()
    times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(s_ev, e_ev)]
    return statistics.median(times_us), statistics.mean(times_us)


def cur_stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def test_4gb_address_safety(lib: ctypes.CDLL):
    print("\n=== [1] 4 GiB Unified KV (> 2^32 Bytes, row >= 17,500,000) 64-Bit Address Safety Check ===")
    device = torch.device("cuda:0")
    total_rows = 18_000_000  # 18M * 256B = 4.608 GB (> 4.295 GB = 2^32 B)
    n = 4
    topk = 256
    ukv = torch.zeros((total_rows, 256), dtype=torch.uint8, device=device)
    ukv_sc = torch.zeros((total_rows, 32), dtype=torch.uint8, device=device)

    # Populate high rows [17,500,000 .. 17,500,255] (byte offset = 4.48 GB > 2^32)
    high_base = 17_500_000
    gen = torch.Generator(device=device).manual_seed(42)
    real_hi = torch.randn((topk, 512), generator=gen, device=device) * 0.5
    q_u8, ksc_u8, _, deq_hi = make_paged16_dual_nvfp4(real_hi)
    ukv[high_base : high_base + topk] = q_u8
    ukv_sc[high_base : high_base + topk] = ksc_u8

    q_nope = (torch.randn((n, 64, 512), generator=gen, device=device) * 0.5).bfloat16()
    angle = torch.arange(64, device=device, dtype=torch.float32)[:, None] * torch.exp(
        -torch.arange(32, device=device, dtype=torch.float32)[None, :] / 8.0
    )
    cos_t, sin_t = angle.cos().bfloat16(), angle.sin().bfloat16()
    pos = torch.arange(n, device=device, dtype=torch.int64)
    sink = torch.full((64,), -4.0, device=device, dtype=torch.float32)

    indptr_p = torch.arange(0, (n + 1) * topk, topk, device=device, dtype=torch.int32)
    indices_p = (torch.arange(topk, device=device, dtype=torch.int32) + high_base).repeat(n)
    indptr_e = torch.zeros(n + 1, device=device, dtype=torch.int32)
    indices_e = torch.empty(0, device=device, dtype=torch.int32)
    kv_e = torch.zeros((1, 512), device=device, dtype=torch.float8_e4m3fn)
    kv_esc = torch.full((1, 16), 127, device=device, dtype=torch.uint8)

    # Exact FP32 reference on the high_base rows
    q_rot = _qo_rotate(q_nope, cos_t, sin_t, pos)
    scores = torch.einsum("nhd,kd->nhk", q_rot, deq_hi) * (512**-0.5)
    probs = torch.softmax(torch.cat([scores, sink[None, :, None].expand(n, 64, 1)], dim=-1), dim=-1)[..., :-1]
    ref_attn = torch.einsum("nhk,kd->nhd", probs, deq_hi)
    ref_inv = _qo_rotate(ref_attn, cos_t, sin_t, pos, inverse=True)

    # Check mla_v41.co
    out_v41, sc_v41 = _asm_sparse_prefill_v41(
        q_nope=q_nope, cos=cos_t, sin=sin_t, positions=pos,
        unified_kv=ukv.view(dtypes.fp4x2), unified_kv_scale=ukv_sc.view(torch.float8_e4m3fn),
        kv=kv_e, kv_scale=kv_esc,
        kv_indptr_prefix=indptr_p, kv_indices_prefix=indices_p,
        kv_indptr_extend=indptr_e, kv_indices_extend=indices_e,
        attn_sink=sink, softmax_scale=512**-0.5, num_kv_splits=1,
    )
    deq_v41 = _qo_dequantize(out_v41, sc_v41)
    cs_v41 = cosine_sim(deq_v41, ref_inv)

    # Check Native FP8xFP4 DropIn-V41 (TDM 64-bit gather)
    out_c4 = torch.empty((n, 64, 512), dtype=torch.float8_e4m3fn, device=device)
    sc_c4 = torch.empty((n, 64, 16), dtype=torch.uint8, device=device)
    stream_ptr = cur_stream()
    lib.launch_c4_mla_dropin_v41(
        q_nope.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), pos.data_ptr(),
        ukv.data_ptr(), ukv_sc.data_ptr(), kv_e.data_ptr(), kv_esc.data_ptr(),
        indptr_p.data_ptr(), indices_p.data_ptr(), indptr_e.data_ptr(), indices_e.data_ptr(),
        sink.data_ptr(), 512**-0.5, n, total_rows, 1, 1,
        out_c4.data_ptr(), sc_c4.data_ptr(), None, None, stream_ptr,
    )
    torch.cuda.synchronize()
    deq_c4 = _qo_dequantize(out_c4, sc_c4)
    cs_c4 = cosine_sim(deq_c4, ref_inv)

    print(f"  mla_v41.co at 4.48 GB offset (row 17.5M):   cosine_sim={cs_v41:.6f}, nonzero_frac={float((deq_v41 != 0).float().mean()):.4f}")
    print(f"  Prototype TDM at 4.48 GB offset (row 17.5M): cosine_sim={cs_c4:.6f}, nonzero_frac={float((deq_c4 != 0).float().mean()):.4f}")

    del ukv, ukv_sc
    torch.cuda.empty_cache()
    return {"mla_v41_4gb_cos": cs_v41, "proto_tdm_4gb_cos": cs_c4}


def verify_accuracy(lib: ctypes.CDLL):
    print("\n=== [2] Numerical Verification (Cosine Sim & Max Abs Diff vs Exact FP32 Reference) ===")
    device = torch.device("cuda:0")
    stream_ptr = cur_stream()
    acc_res = {}

    # 2A. Exact v41_fp4 Drop-In verification (prefix NVFP4 + extend FP8, splits=1 and splits=4)
    data = _make_inputs_v41(16, 64, 2048, 128, topk=1024, window=128, prefix_fp4=True, seed=7)
    inputs = _prepare_v41_qo_inputs(data, seed=7)
    ref_attn = _ref_mla_sparse_prefill_qo(inputs, data["ref"], 512**-0.5)
    ref_inv = _qo_rotate(ref_attn, inputs["cos"], inputs["sin"], inputs["positions"], inverse=True)

    out_v41, sc_v41 = _asm_sparse_prefill_v41(**inputs, softmax_scale=512**-0.5, num_kv_splits=2)
    deq_v41 = _qo_dequantize(out_v41, sc_v41)
    acc_res["mla_v41_asm"] = {
        "cos_sim": cosine_sim(deq_v41, ref_inv),
        "max_abs_diff": float((deq_v41 - ref_inv).abs().max().item()),
        "mean_abs_diff": float((deq_v41 - ref_inv).abs().mean().item()),
    }

    for sp in (1, 4):
        out_d = torch.empty_like(out_v41)
        sc_d = torch.empty_like(sc_v41)
        po = torch.empty((16, sp, 64, 512), dtype=torch.float32, device=device) if sp > 1 else None
        pl = torch.empty((16, sp, 64, 2), dtype=torch.float32, device=device) if sp > 1 else None
        lib.launch_c4_mla_dropin_v41(
            inputs["q_nope"].data_ptr(), inputs["cos"].data_ptr(), inputs["sin"].data_ptr(),
            inputs["positions"].data_ptr(), inputs["unified_kv"].data_ptr(), inputs["unified_kv_scale"].data_ptr(),
            inputs["kv"].data_ptr(), inputs["kv_scale"].data_ptr(),
            inputs["kv_indptr_prefix"].data_ptr(), inputs["kv_indices_prefix"].data_ptr(),
            inputs["kv_indptr_extend"].data_ptr(), inputs["kv_indices_extend"].data_ptr(),
            inputs["attn_sink"].data_ptr(), 512**-0.5, 16,
            inputs["unified_kv"].shape[0], inputs["kv"].shape[0], sp,
            out_d.data_ptr(), sc_d.data_ptr(),
            po.data_ptr() if po is not None else None,
            pl.data_ptr() if pl is not None else None,
            stream_ptr,
        )
        torch.cuda.synchronize()
        deq_d = _qo_dequantize(out_d, sc_d)
        acc_res[f"dropin_v41_s{sp}"] = {
            "cos_sim": cosine_sim(deq_d, ref_inv),
            "max_abs_diff": float((deq_d - ref_inv).abs().max().item()),
            "mean_abs_diff": float((deq_d - ref_inv).abs().mean().item()),
        }

    # 2B. Native FP8xFP4 + ds_load_tr4_b64 + TDM Gather (D_QK=512, D_QK=576, and 32x16x128_f4)
    gen = torch.Generator(device=device).manual_seed(123)
    n_test = 16
    total_pages = 4096  # 256 pages of 16 tokens
    topk = 1024         # 64 pages of 16 tokens
    for d_qk in (512, 576):
        real_kv = torch.randn((total_pages, d_qk), generator=gen, device=device) * 0.5
        ukv_u8, ksc_u8, vblk_u8, deq_kv = make_paged16_dual_nvfp4(real_kv)
        q_in = (torch.randn((n_test, 64, d_qk), generator=gen, device=device) * 0.5).bfloat16()
        angle = torch.arange(256, device=device, dtype=torch.float32)[:, None] * torch.exp(
            -torch.arange(32, device=device, dtype=torch.float32)[None, :] / 8.0
        )
        cos_t, sin_t = angle.cos().bfloat16(), angle.sin().bfloat16()
        pos = torch.arange(n_test, device=device, dtype=torch.int64) * 3 + 5
        sink = (torch.randn((64,), generator=gen, device=device) * 0.25).float()

        # Sample sparse 16-token pages per query
        num_pg = total_pages // 16
        topk_pg = topk // 16
        idx_list = []
        for i in range(n_test):
            perm = torch.randperm(num_pg, generator=gen, device=device)[:topk_pg]
            tok_idx = (perm[:, None] * 16 + torch.arange(16, device=device)[None, :]).reshape(-1)
            idx_list.append(tok_idx.to(torch.int32))
        indices_p = torch.cat(idx_list, dim=0)
        indptr_p = torch.arange(0, (n_test + 1) * topk, topk, device=device, dtype=torch.int32)

        # Reference FP32
        q_rot = q_in.float().clone()
        rope_s = d_qk - 64
        pairs = q_rot[..., rope_s:].unflatten(-1, (32, 2))
        a, b = pairs[..., 0].clone(), pairs[..., 1].clone()
        c, s = cos_t[pos].float()[:, None, :], sin_t[pos].float()[:, None, :]
        pairs[..., 0], pairs[..., 1] = a * c - b * s, a * s + b * c

        ref_o = torch.zeros((n_test, 64, 512), dtype=torch.float32, device=device)
        sm_scale = d_qk**-0.5
        for i in range(n_test):
            kv_i = deq_kv[indices_p[i * topk : (i + 1) * topk].long()]
            sc_i = (q_rot[i] @ kv_i.T) * sm_scale
            pr = torch.softmax(torch.cat([sc_i, sink[:, None]], dim=-1), dim=-1)[:, :-1]
            ref_o[i] = pr @ kv_i[:, :512]
        ref_o_inv = _qo_rotate(ref_o, cos_t, sin_t, pos, inverse=True)

        for sp in (1, 2):
            out_n = torch.empty((n_test, 64, 512), dtype=torch.float8_e4m3fn, device=device)
            sc_n = torch.empty((n_test, 64, 16), dtype=torch.uint8, device=device)
            po = torch.empty((n_test, sp, 64, 512), dtype=torch.float32, device=device) if sp > 1 else None
            pl = torch.empty((n_test, sp, 64, 2), dtype=torch.float32, device=device) if sp > 1 else None
            lib.launch_c4_mla_native_fp8xfp4(
                q_in.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), pos.data_ptr(),
                ukv_u8.data_ptr(), ksc_u8.data_ptr(), None, None,
                indptr_p.data_ptr(), indices_p.data_ptr(), sink.data_ptr(),
                sm_scale, n_test, d_qk, total_pages, sp, 2,
                out_n.data_ptr(), sc_n.data_ptr(),
                po.data_ptr() if po is not None else None,
                pl.data_ptr() if pl is not None else None,
                stream_ptr,
            )
            torch.cuda.synchronize()
            deq_n = _qo_dequantize(out_n, sc_n)
            acc_res[f"native_fp8xfp4_d{d_qk}_s{sp}"] = {
                "cos_sim": cosine_sim(deq_n, ref_o_inv),
                "max_abs_diff": float((deq_n - ref_o_inv).abs().max().item()),
                "mean_abs_diff": float((deq_n - ref_o_inv).abs().mean().item()),
            }

        if d_qk == 512:
            out_32 = torch.empty((n_test, 64, 512), dtype=torch.float8_e4m3fn, device=device)
            sc_32 = torch.empty((n_test, 64, 16), dtype=torch.uint8, device=device)
            po = torch.empty((n_test, 2, 64, 512), dtype=torch.float32, device=device)
            pl = torch.empty((n_test, 2, 64, 2), dtype=torch.float32, device=device)
            lib.launch_c4_mla_native_32x16x128_f4(
                q_in.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), pos.data_ptr(),
                ukv_u8.data_ptr(), ksc_u8.data_ptr(), vblk_u8.data_ptr(),
                indptr_p.data_ptr(), indices_p.data_ptr(), sink.data_ptr(),
                sm_scale, n_test, total_pages, 2, 1,
                out_32.data_ptr(), sc_32.data_ptr(), po.data_ptr(), pl.data_ptr(), stream_ptr,
            )
            torch.cuda.synchronize()
            deq_32 = _qo_dequantize(out_32, sc_32)
            acc_res["native_32x16x128_f4_d512_s2"] = {
                "cos_sim": cosine_sim(deq_32, ref_o_inv),
                "max_abs_diff": float((deq_32 - ref_o_inv).abs().max().item()),
                "mean_abs_diff": float((deq_32 - ref_o_inv).abs().mean().item()),
            }

    for k, v in acc_res.items():
        print(f"  {k:34s}: cos_sim={v['cos_sim']:.6f} | max_diff={v['max_abs_diff']:.5f} | mean_diff={v['mean_abs_diff']:.5f}")
    return acc_res


def run_benchmarks(lib: ctypes.CDLL):
    print("\n=== [3] Head-to-Head MI455X Benchmark (n = 192, 240, 288, 336 x topk_kv = 512, 1024, 2048) ===")
    device = torch.device("cuda:0")
    total_pages = 32768
    gen = torch.Generator(device=device).manual_seed(999)

    real_kv_512 = torch.randn((total_pages, 512), generator=gen, device=device) * 0.5
    ukv_512, ksc_512, vblk_512, _ = make_paged16_dual_nvfp4(real_kv_512)
    del real_kv_512

    real_kv_576 = torch.randn((total_pages, 576), generator=gen, device=device) * 0.5
    ukv_576, ksc_576, vblk_576, _ = make_paged16_dual_nvfp4(real_kv_576)
    del real_kv_576

    kv_e = torch.zeros((64, 512), device=device, dtype=torch.float8_e4m3fn)
    kv_esc = torch.full((64, 16), 127, device=device, dtype=torch.uint8)
    angle = torch.arange(2048, device=device, dtype=torch.float32)[:, None] * torch.exp(
        -torch.arange(32, device=device, dtype=torch.float32)[None, :] / 8.0
    )
    cos_t, sin_t = angle.cos().bfloat16(), angle.sin().bfloat16()
    sink = torch.full((64,), -4.0, device=device, dtype=torch.float32)

    rows = []
    header = (
        f"{'N':>4s} | {'TopK':>4s} | {'mla_v41(auto)':>15s} | {'mla_v41(best)':>15s} | "
        f"{'DropIn(us)':>14s} | {'FP8xFP4-512':>15s} | {'32x16-F4':>14s} | {'FP8xFP4-576':>15s} | {'Speedup':>8s}"
    )
    print(header)
    print("-" * len(header))

    for topk in (512, 1024, 2048):
        for n in (192, 240, 288, 336):
            q_512 = (torch.randn((n, 64, 512), generator=gen, device=device) * 0.5).bfloat16()
            q_576 = (torch.randn((n, 64, 576), generator=gen, device=device) * 0.5).bfloat16()
            pos = torch.arange(n, device=device, dtype=torch.int64) % 2048

            num_pg = total_pages // 16
            topk_pg = topk // 16
            idx_list = []
            for _ in range(n):
                perm = torch.randperm(num_pg, generator=gen, device=device)[:topk_pg]
                tok_idx = (perm[:, None] * 16 + torch.arange(16, device=device)[None, :]).reshape(-1)
                idx_list.append(tok_idx.to(torch.int32))
            indices_p = torch.cat(idx_list, dim=0)
            indptr_p = torch.arange(0, (n + 1) * topk, topk, device=device, dtype=torch.int32)
            indptr_e = torch.zeros(n + 1, device=device, dtype=torch.int32)
            indices_e = torch.empty(0, device=device, dtype=torch.int32)

            out_buf = torch.empty((n, 64, 512), dtype=torch.float8_e4m3fn, device=device)
            sc_buf = torch.empty((n, 64, 16), dtype=torch.uint8, device=device)

            # 1) mla_v41 auto split
            auto_sp = _auto_v41_asm_splits(n, indices_p.numel(), prefix_nnz=indices_p.numel(), prefix_rows=total_pages)
            pr_v41_map = {sp: torch.empty((n, sp, 65, 512), dtype=torch.float32, device=device) for sp in (2, 4, 8, 16)}
            pl_v41_map = {sp: torch.empty((n, sp, 64), dtype=torch.float32, device=device) for sp in (2, 4, 8, 16)}

            def run_v41(sp):
                _asm_sparse_prefill_v41(
                    q_nope=q_512, cos=cos_t, sin=sin_t, positions=pos,
                    unified_kv=ukv_512.view(dtypes.fp4x2), unified_kv_scale=ksc_512.view(torch.float8_e4m3fn),
                    kv=kv_e, kv_scale=kv_esc,
                    kv_indptr_prefix=indptr_p, kv_indices_prefix=indices_p,
                    kv_indptr_extend=indptr_e, kv_indices_extend=indices_e,
                    attn_sink=sink, softmax_scale=512**-0.5, num_kv_splits=sp,
                    out=out_buf, out_scale=sc_buf,
                    partial_r=pr_v41_map[sp] if sp > 1 else None,
                    partial_lse=pl_v41_map[sp] if sp > 1 else None,
                )

            v41_auto_med, _ = bench_us(lambda: run_v41(auto_sp))
            best_v41_med, best_v41_sp = v41_auto_med, auto_sp
            for sp in (1, 2, 4, 8):
                if sp == auto_sp:
                    continue
                m, _ = bench_us(lambda s=sp: run_v41(s))
                if m < best_v41_med:
                    best_v41_med, best_v41_sp = m, sp

            # Scratch for split-KV
            po_c4 = torch.empty((n, 8, 64, 512), dtype=torch.float32, device=device)
            pl_c4 = torch.empty((n, 8, 64, 2), dtype=torch.float32, device=device)

            # 2) DropIn v41
            best_dropin, best_dropin_sp = 1e9, 1
            for sp in (1, 2, 4, 8):
                m, _ = bench_us(lambda s=sp: lib.launch_c4_mla_dropin_v41(
                    q_512.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), pos.data_ptr(),
                    ukv_512.data_ptr(), ksc_512.data_ptr(), kv_e.data_ptr(), kv_esc.data_ptr(),
                    indptr_p.data_ptr(), indices_p.data_ptr(), indptr_e.data_ptr(), indices_e.data_ptr(),
                    sink.data_ptr(), 512**-0.5, n, total_pages, 64, s,
                    out_buf.data_ptr(), sc_buf.data_ptr(),
                    po_c4.data_ptr() if s > 1 else None, pl_c4.data_ptr() if s > 1 else None, cur_stream()
                ))
                if m < best_dropin:
                    best_dropin, best_dropin_sp = m, sp

            # 3) Native FP8xFP4 (D=512, paged16_vscale=2 zero-extra-HBM)
            best_nat512_pg16, best_nat512_sp = 1e9, 1
            for sp in (1, 2, 4, 8):
                m_pg, _ = bench_us(lambda s=sp: lib.launch_c4_mla_native_fp8xfp4(
                    q_512.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), pos.data_ptr(),
                    ukv_512.data_ptr(), ksc_512.data_ptr(), None, None,
                    indptr_p.data_ptr(), indices_p.data_ptr(), sink.data_ptr(),
                    512**-0.5, n, 512, total_pages, s, 2,
                    out_buf.data_ptr(), sc_buf.data_ptr(),
                    po_c4.data_ptr() if s > 1 else None, pl_c4.data_ptr() if s > 1 else None, cur_stream()
                ))
                if m_pg < best_nat512_pg16:
                    best_nat512_pg16, best_nat512_sp = m_pg, sp
            best_nat512 = best_nat512_pg16

            # 4) Native 32x16x128_f4 (32x16x128 FP4xFP4 QK + ds_load_tr4 FP8xFP4 PV)
            best_32f4, best_32f4_sp = 1e9, 1
            for sp in (1, 2, 4, 8):
                m_32, _ = bench_us(lambda s=sp: lib.launch_c4_mla_native_32x16x128_f4(
                    q_512.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), pos.data_ptr(),
                    ukv_512.data_ptr(), ksc_512.data_ptr(), None,
                    indptr_p.data_ptr(), indices_p.data_ptr(), sink.data_ptr(),
                    512**-0.5, n, total_pages, s, 2,
                    out_buf.data_ptr(), sc_buf.data_ptr(),
                    po_c4.data_ptr() if s > 1 else None, pl_c4.data_ptr() if s > 1 else None, cur_stream()
                ))
                if m_32 < best_32f4:
                    best_32f4, best_32f4_sp = m_32, sp

            # 5) Native FP8xFP4 at D_QK=576, D_V=512
            best_nat576, best_nat576_sp = 1e9, 1
            for sp in (1, 2, 4, 8):
                m_576, _ = bench_us(lambda s=sp: lib.launch_c4_mla_native_fp8xfp4(
                    q_576.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), pos.data_ptr(),
                    ukv_576.data_ptr(), ksc_576.data_ptr(), None, None,
                    indptr_p.data_ptr(), indices_p.data_ptr(), sink.data_ptr(),
                    576**-0.5, n, 576, total_pages, s, 2,
                    out_buf.data_ptr(), sc_buf.data_ptr(),
                    po_c4.data_ptr() if s > 1 else None, pl_c4.data_ptr() if s > 1 else None, cur_stream()
                ))
                if m_576 < best_nat576:
                    best_nat576, best_nat576_sp = m_576, sp

            best_proto = min(best_nat512_pg16, best_32f4)
            sp_vs_auto = v41_auto_med / best_proto

            print(
                f"{n:4d} | {topk:4d} | {v41_auto_med:9.2f} (s{auto_sp}) | {best_v41_med:9.2f} (s{best_v41_sp}) | "
                f"{best_dropin:8.2f} (s{best_dropin_sp}) | {best_nat512_pg16:9.2f} (s{best_nat512_sp}) | "
                f"{best_32f4:8.2f} (s{best_32f4_sp}) | {best_nat576:9.2f} (s{best_nat576_sp}) | {sp_vs_auto:7.2f}x"
            )
            rows.append({
                "n": n,
                "topk_kv": topk,
                "mla_v41_auto_us": round(v41_auto_med, 2),
                "mla_v41_auto_splits": auto_sp,
                "mla_v41_best_us": round(best_v41_med, 2),
                "mla_v41_best_splits": best_v41_sp,
                "dropin_v41_us": round(best_dropin, 2),
                "dropin_splits": best_dropin_sp,
                "native_fp8xfp4_pg16_d512_us": round(best_nat512_pg16, 2),
                "native_fp8xfp4_toksc_d512_us": round(best_nat512, 2),
                "native_32x16x128_f4_d512_us": round(best_32f4, 2),
                "native_32x16x128_splits": best_32f4_sp,
                "native_fp8xfp4_d576_us": round(best_nat576, 2),
                "speedup_vs_v41_auto": round(sp_vs_auto, 3),
                "speedup_vs_v41_best": round(best_v41_med / best_proto, 3),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Benchmark gfx1250 Native FP8xFP4 Sparse MLA prototype.")
    parser.add_argument(
        "--so",
        type=Path,
        default=Path(os.environ.get("MLA_FP8XFP4_SO", str(SCRIPT_DIR / "libmla_fp8xfp4_gfx1250.so"))),
        help="Path to compiled libmla_fp8xfp4_gfx1250.so (auto-built if missing).",
    )
    parser.add_argument("--build", action="store_true", help="Force rebuild of libmla_fp8xfp4_gfx1250.so.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON results.")
    parser.add_argument("--skip-4gb", action="store_true", help="Skip the >4 GiB 64-bit KV offset check.")
    parser.add_argument("--skip-acc", action="store_true", help="Skip numerical verification.")
    parser.add_argument("--skip-bench", action="store_true", help="Skip HIP-Graph latency sweep.")
    args = parser.parse_args()

    lib = load_library(args.so, force_build=args.build)

    results = {}
    if not args.skip_4gb:
        results["addr_4gb"] = test_4gb_address_safety(lib)
    if not args.skip_acc:
        results["accuracy"] = verify_accuracy(lib)
    if not args.skip_bench:
        results["benchmarks"] = run_benchmarks(lib)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {args.out_json}")


if __name__ == "__main__":
    main()
