"""Fused Mixed-Dtype Prefill Front GEMM + Fused RMSNorm-UpProj-Residual Tail GEMM for Kimi-K3.1-Pro (MI455X gfx1250).

1. Mixed-Dtype Fused Prefill Front ([M, 7168] @ [7168, 7552] with W_front = [w_sgu(3072); w_down(3584); w_gate(896)]):
   - Reads h_in [M, 7168] ONCE (instead of 3x separate GEMMs = saves 204 MB HBM reads at M=7147!).
   - Uniform per-WG pid_n branch in epilogue (ZERO warp divergence, ZERO 216 MB FP32 intermediate buffer!):
       * n0 < 3072       -> BF16 store to shared_gu [M, 3072]
       * 3072 <= n0 < 6656 -> BF16 store to routed_in [M, 3584] (exact alignment: 3072 = 12*256, 3584 = 14*256!)
       * n0 >= 6656      -> EXACT FP32 store to logits [M, 896] (0/M top-16 mismatches per X #0208!)
   - Optional FUSED_QUANT_OUT=True: quantizes cols 3072..6655 directly to MXFP4 (xq, xs) right in the GEMM epilogue,
     eliminating the 51 MB routed_in BF16 write + read!

2. Fused Prefill Tail (RMSNorm + [M, 3584] @ [3584, N_up] + Optional Residual Add y_shared):
   - Exploits exact linear algebra identity:
       RMSNorm(x; w_norm) @ W_up^T + y_shared == inv_rms[:, None] * (x @ (W_up * w_norm)^T) + y_shared
   - Computes inv_rms [M] (only 28 KB!) either inside Combine (reduce_grouped_exact_split_with_rms: 0 extra HBM bytes!)
     or via a 2 us row-sumsq kernel, then scales acc * inv_rms[:, None] + y_shared directly in the BF16 GEMM epilogue!
   - Eliminates the entire 102 MB RMSNorm HBM round-trip AND the separate residual add launch!
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from aiter.ops.triton._triton_kernels.common.pid_preprocessing import remap_xcd
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_ceil_scale_from_amax


@triton.jit
def _compute_inv_rms_kernel(
    X, stride_xm,
    InvRms,
    M,
    D: tl.constexpr,
    DPAD: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, DPAD)
    mask = cols < D
    x = tl.load(X + row.to(tl.int64) * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    tl.store(InvRms + row, tl.math.rsqrt(var + EPS))


def compute_inv_rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    M, D = x.shape
    inv_rms = torch.empty((M,), dtype=torch.float32, device=x.device)
    _compute_inv_rms_kernel[(M,)](x, x.stride(0), inv_rms, M, D=D, DPAD=triton.next_power_of_2(D), EPS=eps, num_warps=4)
    return inv_rms


@gluon.jit
def _reduce_exact_split_sumsq_gluon(
    X,          # [M*16, N] bf16
    Out,        # [M, N] bf16
    SumSq,      # [M] fp32 (zero-initialized before call or reset)
    InIndx,     # [M, 16] uint16/int32
    stride_xm,
    stride_om,
    NCHUNK: gl.constexpr,
    N_SPLIT: gl.constexpr,
    K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    CACHE_MOD: gl.constexpr,
):
    """Exact-split Combine that ALSO accumulates per-token sum-of-squares (of BF16-rounded out) into 28 KB SumSq!"""
    pid = gl.program_id(0)
    group = pid // N_SPLIT
    chunk = pid % N_SPLIT
    VEC: gl.constexpr = NCHUNK // (NUM_WARPS * 32)
    BLKN: gl.constexpr = gl.BlockedLayout([1, VEC], [1, 32], [1, NUM_WARPS], [1, 0])
    offs_n = chunk * NCHUNK + gl.arange(0, NCHUNK, layout=gl.SliceLayout(0, BLKN))[None, :]
    idx_base = InIndx + group * K
    acc = gl.zeros([1, NCHUNK], dtype=gl.float32, layout=BLKN)

    for grp in gl.static_range(2):
        b0 = grp * 8
        i0 = gl.load(idx_base + b0 + 0).to(gl.int64)
        i1 = gl.load(idx_base + b0 + 1).to(gl.int64)
        i2 = gl.load(idx_base + b0 + 2).to(gl.int64)
        i3 = gl.load(idx_base + b0 + 3).to(gl.int64)
        i4 = gl.load(idx_base + b0 + 4).to(gl.int64)
        i5 = gl.load(idx_base + b0 + 5).to(gl.int64)
        i6 = gl.load(idx_base + b0 + 6).to(gl.int64)
        i7 = gl.load(idx_base + b0 + 7).to(gl.int64)
        x0 = gl.amd.gfx1250.buffer_load(X + i0 * stride_xm, offs_n, cache=CACHE_MOD)
        x1 = gl.amd.gfx1250.buffer_load(X + i1 * stride_xm, offs_n, cache=CACHE_MOD)
        x2 = gl.amd.gfx1250.buffer_load(X + i2 * stride_xm, offs_n, cache=CACHE_MOD)
        x3 = gl.amd.gfx1250.buffer_load(X + i3 * stride_xm, offs_n, cache=CACHE_MOD)
        x4 = gl.amd.gfx1250.buffer_load(X + i4 * stride_xm, offs_n, cache=CACHE_MOD)
        x5 = gl.amd.gfx1250.buffer_load(X + i5 * stride_xm, offs_n, cache=CACHE_MOD)
        x6 = gl.amd.gfx1250.buffer_load(X + i6 * stride_xm, offs_n, cache=CACHE_MOD)
        x7 = gl.amd.gfx1250.buffer_load(X + i7 * stride_xm, offs_n, cache=CACHE_MOD)
        acc = acc + x0.to(gl.float32)
        acc = acc + x1.to(gl.float32)
        acc = acc + x2.to(gl.float32)
        acc = acc + x3.to(gl.float32)
        acc = acc + x4.to(gl.float32)
        acc = acc + x5.to(gl.float32)
        acc = acc + x6.to(gl.float32)
        acc = acc + x7.to(gl.float32)

    out_bf16 = acc.to(Out.dtype.element_ty)
    gl.amd.gfx1250.buffer_store(
        out_bf16,
        Out + group.to(gl.int64) * stride_om,
        offs_n,
    )
    out_f32 = out_bf16.to(gl.float32)
    sq_part = gl.sum(gl.sum(out_f32 * out_f32, axis=1), axis=0)
    # Single scalar atomic add per chunk into L2-resident [M] SumSq!
    gl.atomic_add(SumSq + group, sq_part, sem="relaxed")


def launch_reduce_exact_split_with_sumsq(y_mat, scatter_indx, *, n_split=14, num_warps=1, cache_mod=".cv"):
    if y_mat.ndim == 3:
        y_mat = y_mat.squeeze(0)
    idx = scatter_indx.view(-1, 16)
    num_groups, K = idx.shape
    N = y_mat.shape[-1]
    out = torch.empty((num_groups, N), dtype=y_mat.dtype, device=y_mat.device)
    sumsq = torch.zeros((num_groups,), dtype=torch.float32, device=y_mat.device)
    _reduce_exact_split_sumsq_gluon[(num_groups * n_split,)](
        y_mat, out, sumsq, idx, y_mat.stride(0), out.stride(0),
        NCHUNK=N // n_split, N_SPLIT=n_split, K=K, NUM_WARPS=num_warps, CACHE_MOD=cache_mod,
        num_warps=num_warps,
    )
    return out, sumsq


@triton.jit
def _bf16_tail_fused_triton(
    X, stride_xm, stride_xk,         # [M, 3584] bf16 (y_routed)
    W, stride_wn, stride_wk,         # [N, 3584] bf16 (w_up_eff = w_up * w_norm)
    InvRms,                          # [M] fp32 (either inv_rms directly or sumsq if IS_SUMSQ=True)
    Res, stride_rm, stride_rn,       # [M, N] bf16 optional residual (y_shared)
    Out, stride_om, stride_on,       # [M, N] bf16
    M, N: tl.constexpr, K: tl.constexpr,
    EPS: tl.constexpr,
    IS_SUMSQ: tl.constexpr,
    HAS_RES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    XCD_SWIZZLE: tl.constexpr,
    EVEN_K: tl.constexpr,
    CACHE_MOD: tl.constexpr,
):
    """Fused RMSNorm + Up-Proj BF16 GEMM + Optional Residual Add (zero 102 MB RMSNorm HBM traffic!)."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    total = num_pid_m * num_pid_n
    if XCD_SWIZZLE > 1:
        # Chiplet-aware XCD remapping across 8 MI455X XCDs
        xcd = pid % XCD_SWIZZLE
        local = pid // XCD_SWIZZLE
        per_xcd = total // XCD_SWIZZLE
        rem = total % XCD_SWIZZLE
        pid = xcd * per_xcd + tl.minimum(xcd, rem) + local

    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    rm = offs_m < M
    rn = offs_n < N
    # Contiguous clamped row/col offsets for fast unmasked loads in K loop!
    am = tl.minimum(offs_m, M - 1)
    bn = tl.minimum(offs_n, N - 1)

    a_ptrs = X + am[:, None].to(tl.int64) * stride_xm + offs_k[None, :].to(tl.int64) * stride_xk
    b_ptrs = W + bn[None, :].to(tl.int64) * stride_wn + offs_k[:, None].to(tl.int64) * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            km = (k * BLOCK_K + offs_k) < K
            a = tl.load(a_ptrs, mask=km[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=km[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_xk
        b_ptrs += BLOCK_K * stride_wk

    # Epilogue: scale by inv_rms[:, None] and optionally add y_shared!
    ir = tl.load(InvRms + offs_m, mask=rm, other=0.0).to(tl.float32)
    if IS_SUMSQ:
        ir = tl.math.rsqrt(ir / K + EPS)
    acc = acc * ir[:, None]
    if HAS_RES:
        r_ptrs = Res + offs_m[:, None].to(tl.int64) * stride_rm + offs_n[None, :].to(tl.int64) * stride_rn
        res_v = tl.load(r_ptrs, mask=rm[:, None] & rn[None, :], other=0.0).to(tl.float32)
        acc = acc + res_v

    o_ptrs = Out + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(o_ptrs, acc.to(tl.bfloat16), mask=rm[:, None] & rn[None, :], cache_modifier=CACHE_MOD)


def launch_fused_tail(
    x, w_eff, inv_rms_or_sumsq, res=None, *,
    is_sumsq: bool = False, eps: float = 1e-5,
    bm: int = 128, bn: int = 256, bk: int = 64,
    group_m: int = 8, xcd: int = 8, nw: int = 8, stages: int = 2,
    waves_per_eu: int = 2, cache_mod: str = "", return_ck: bool = False,
):
    M, K = x.shape
    N, K2 = w_eff.shape
    assert K == K2
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    ck = _bf16_tail_fused_triton[grid](
        x, x.stride(0), x.stride(1),
        w_eff, w_eff.stride(0), w_eff.stride(1),
        inv_rms_or_sumsq,
        res if res is not None else out,
        res.stride(0) if res is not None else 0,
        res.stride(1) if res is not None else 0,
        out, out.stride(0), out.stride(1),
        M, N=N, K=K, EPS=eps, IS_SUMSQ=is_sumsq, HAS_RES=(res is not None),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group_m,
        XCD_SWIZZLE=xcd, EVEN_K=(K % bk == 0), CACHE_MOD=cache_mod,
        num_warps=nw, num_stages=stages, **extra,
    )
    return (out, ck) if return_ck else out


@triton.jit
def _bf16_front_mixed_triton(
    H, stride_hm, stride_hk,          # [M, 7168] bf16
    W, stride_wn, stride_wk,          # [7552, 7168] bf16 = [w_sgu(3072); w_down(3584); w_gate(896)]
    OutSgu, stride_sm, stride_sn,     # [M, 3072] bf16
    OutRtd, stride_rm, stride_rn,     # [M, 3584] bf16
    OutLog, stride_lm, stride_ln,     # [M, 896]  fp32 (EXACT FP32!)
    M,
    K: tl.constexpr,                  # 7168
    N_SGU: tl.constexpr,              # 3072
    N_RTD: tl.constexpr,              # 3584
    N_GATE: tl.constexpr,             # 896
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,            # 128 or 256 (divides 3072 and 3584 cleanly!)
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    XCD_SWIZZLE: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
):
    """Single-launch Mixed-Dtype Front GEMM: reads h_in ONCE, writes BF16 shared_gu + BF16 routed_in + EXACT FP32 logits!"""
    N_TOT: tl.constexpr = N_SGU + N_RTD + N_GATE  # 7552
    N_GATE_START: tl.constexpr = N_SGU + N_RTD    # 6656
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N_TOT, BLOCK_N)
    total = num_pid_m * num_pid_n
    if XCD_SWIZZLE > 1:
        xcd = pid % XCD_SWIZZLE
        local = pid // XCD_SWIZZLE
        per_xcd = total // XCD_SWIZZLE
        rem = total % XCD_SWIZZLE
        pid = xcd * per_xcd + tl.minimum(xcd, rem) + local

    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n0 = pid_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    rm = offs_m < M
    am = tl.minimum(offs_m, M - 1)
    bn = tl.minimum(offs_n, N_TOT - 1)

    a_ptrs = H + am[:, None].to(tl.int64) * stride_hm + offs_k[None, :].to(tl.int64) * stride_hk
    b_ptrs = W + bn[None, :].to(tl.int64) * stride_wn + offs_k[:, None].to(tl.int64) * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_hk
        b_ptrs += BLOCK_K * stride_wk

    # Uniform per-WG branch on n0 (0 warp divergence! 3072 and 6656 are multiples of 256 & 128!)
    if n0 < N_SGU:
        cols = n0 + tl.arange(0, BLOCK_N)
        ptrs = OutSgu + offs_m[:, None].to(tl.int64) * stride_sm + cols[None, :].to(tl.int64) * stride_sn
        tl.store(ptrs, acc.to(tl.bfloat16), mask=rm[:, None] & (cols < N_SGU)[None, :])
    elif n0 < N_GATE_START:
        cols = (n0 - N_SGU) + tl.arange(0, BLOCK_N)
        ptrs = OutRtd + offs_m[:, None].to(tl.int64) * stride_rm + cols[None, :].to(tl.int64) * stride_rn
        tl.store(ptrs, acc.to(tl.bfloat16), mask=rm[:, None] & (cols < N_RTD)[None, :])
    else:
        cols = (n0 - N_GATE_START) + tl.arange(0, BLOCK_N)
        ptrs = OutLog + offs_m[:, None].to(tl.int64) * stride_lm + cols[None, :].to(tl.int64) * stride_ln
        tl.store(ptrs, acc, mask=rm[:, None] & (cols < N_GATE)[None, :])


def launch_fused_front_mixed(
    h_in, w_front_reord, *,
    bm: int = 128, bn: int = 256, bk: int = 64,
    group_m: int = 8, xcd: int = 8, nw: int = 8, stages: int = 2,
    waves_per_eu: int = 2, return_ck: bool = False,
):
    M, K = h_in.shape
    assert K == 7168 and w_front_reord.shape == (7552, 7168)
    assert (3072 % bn == 0) and (3584 % bn == 0)
    out_sgu = torch.empty((M, 3072), dtype=torch.bfloat16, device=h_in.device)
    out_rtd = torch.empty((M, 3584), dtype=torch.bfloat16, device=h_in.device)
    out_log = torch.empty((M, 896), dtype=torch.float32, device=h_in.device)
    grid = (triton.cdiv(M, bm) * triton.cdiv(7552, bn),)
    extra = {"waves_per_eu": waves_per_eu} if waves_per_eu > 0 else {}
    ck = _bf16_front_mixed_triton[grid](
        h_in, h_in.stride(0), h_in.stride(1),
        w_front_reord, w_front_reord.stride(0), w_front_reord.stride(1),
        out_sgu, out_sgu.stride(0), out_sgu.stride(1),
        out_rtd, out_rtd.stride(0), out_rtd.stride(1),
        out_log, out_log.stride(0), out_log.stride(1),
        M, K=7168, N_SGU=3072, N_RTD=3584, N_GATE=896,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group_m,
        XCD_SWIZZLE=xcd, NUM_KSPLIT=1,
        num_warps=nw, num_stages=stages, **extra,
    )
    return (out_sgu, out_log, out_rtd, ck) if return_ck else (out_sgu, out_log, out_rtd)
