"""gfx1250 DSA indexer projections in one launch: q = q_a @ wq^T and kv = x @ wkv^T.

Each problem keeps the K reduction order of the a16w16 Gluon kernel its own tuned config
selects at that M (the plain K chain, or the K-slice split of the cluster / SLICED_K
kernels), so q and kv are bit-identical to two gemm_a16w16 calls.
"""

import functools

import torch
import triton

from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config


@functools.cache
def _reduction(M: int, N: int, K: int) -> tuple[int, int]:
    """(BLOCK_K, K slices) of gemm_a16w16's gluon config for an [M, K] x [N, K]^T call."""
    cfg, _ = get_gemm_config("GEMM-A16W16", M, N, K, backend="gluon", layout="TN")
    sliced = cfg.get("kernel_type") == "compute_bound_cluster" or (
        cfg.get("kernel_type") == "compute_bound" and cfg.get("SLICED_K", 0)
    )
    return cfg["BLOCK_K"], cfg["num_warps"] if sliced else 1


@functools.cache
def _launch(M: int, NQ: int, KQ: int, NKV: int, KKV: int) -> dict:
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.dsa_indexer_proj import (
        sliced_layouts,
    )

    nw = 4
    bk_q, ks_q = _reduction(M, NQ, KQ)
    bk_kv, ks_kv = _reduction(M, NKV, KKV)
    # tile rows and LDS ring bytes swept on MI455X (24 cold weight sets) at M = 8..288
    bm_q, bm_kv = (16 if M <= 48 else 32), 16
    lds_q = 98304 if M <= 192 else 49152
    lds_kv = 163840 if M <= 96 else 98304
    # a plain chain (ks = 1) is the same at any BLOCK_K: take 128 and spread warps over N
    bk_q, bk_kv = (128 if ks_q == 1 else bk_q), (512 if ks_kv == 1 else bk_kv)
    bn_q = max(32, 16 * nw // ks_q)
    # a plain kv chain (M <= 4) stays 16 wide: its replicated warps beat 64-wide tiles
    bn_kv = 8 if ks_kv >= nw and M <= 128 else 16
    # LDS rings: 96 KB for q, 160 KB for kv
    nb_q = max(2, min(4, KQ // bk_q, lds_q // ((bm_q + bn_q) * bk_q * 2)))
    nb_kv = max(
        2, min(8, KKV // bk_kv, lds_kv // ((bm_kv + bn_kv) * bk_kv * 2))
    )
    names = ("SH_A", "SH_B", "WMMA", "OP_A", "OP_B", "RED_SMEM", "RED_REG")
    lq = sliced_layouts(bm_q, bn_q, bk_q, ks_q, nw)
    lkv = sliced_layouts(bm_kv, bn_kv, bk_kv, ks_kv, nw)
    cfg = dict(
        BM_Q=bm_q,
        BN_Q=bn_q,
        BK_Q=bk_q,
        KS_Q=ks_q,
        NB_Q=nb_q,
        BM_KV=bm_kv,
        BN_KV=bn_kv,
        BK_KV=bk_kv,
        KS_KV=ks_kv,
        NB_KV=nb_kv,
        **{f"{n}_Q": v for n, v in zip(names, lq)},
        **{f"{n}_KV": v for n, v in zip(names, lkv)},
    )
    grid = triton.cdiv(M, bm_q) * triton.cdiv(NQ, bn_q) + triton.cdiv(
        M, bm_kv
    ) * triton.cdiv(NKV, bn_kv)
    return dict(cfg=cfg, grid=grid, num_warps=nw)


def dsa_indexer_proj(
    q_a: torch.Tensor,
    wq: torch.Tensor,
    x: torch.Tensor,
    wkv: torch.Tensor,
    q: torch.Tensor | None = None,
    kv: torch.Tensor | None = None,
    q_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    weights: torch.Tensor | None = None,
    weight_scale: float = 1.0,
    softmax_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    q_a: [M, KQ] bf16, unit column stride; wq: [NQ, KQ] bf16 contiguous
    x:   [M, KKV] bf16, unit column stride; wkv: [NKV, KKV] bf16 contiguous
    q / kv: optional [M, NQ] / [M, NKV] bf16 outputs with unit column stride

    q_fp4 / weights: optional ([M, NQ / 128, 64], [M, NQ / 128, 4]) uint8 and [M, 32] fp32
        outputs, given together: the MXFP4 q and head weights of the vLLM indexer prologue
        (wkv's last 32 columns scaled by weight_scale, bf16-rounded, then softmax_scale)

    Returns (q, kv), bit-identical to gemm_a16w16(q_a, wq) and gemm_a16w16(x, wkv).
    """
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.dsa_indexer_proj import (
        _dsa_indexer_proj_kernel,
    )

    M, KQ = q_a.shape
    NQ, NKV, KKV = wq.shape[0], wkv.shape[0], wkv.shape[1]
    if (
        x.shape[0] != M
        or wq.shape[1] != KQ
        or x.shape[1] != KKV
        or any(t.dtype != torch.bfloat16 for t in (q_a, wq, x, wkv))
        or q_a.stride(1) != 1
        or x.stride(1) != 1
        or not wq.is_contiguous()
        or not wkv.is_contiguous()
    ):
        raise ValueError("dsa_indexer_proj: bf16 row-major q_a, x and weights")
    if q is None:
        q = torch.empty((M, NQ), dtype=torch.bfloat16, device=q_a.device)
    if kv is None:
        kv = torch.empty((M, NKV), dtype=torch.bfloat16, device=q_a.device)
    fused = q_fp4 is not None
    if fused != (weights is not None):
        raise ValueError("dsa_indexer_proj: q_fp4 and weights go together")
    if fused and (
        NQ % 128
        or NKV < 32
        or not all(t.is_contiguous() for t in (*q_fp4, weights))
        or q_fp4[0].numel() != M * NQ // 2
        or q_fp4[1].numel() != M * NQ // 32
        or weights.shape != (M, 32)
        or weights.dtype != torch.float32
    ):
        raise ValueError("dsa_indexer_proj: contiguous q_fp4 / weights outputs")
    if M == 0:
        return q, kv
    plan = _launch(M, NQ, KQ, NKV, KKV)
    _dsa_indexer_proj_kernel[(plan["grid"],)](
        q_a,
        wq,
        q,
        x,
        wkv,
        kv,
        q_fp4[0] if fused else q,
        q_fp4[1] if fused else q,
        weights if fused else q,
        weight_scale,
        softmax_scale,
        M,
        q_a.stride(0),
        x.stride(0),
        q.stride(0),
        kv.stride(0),
        NQ=NQ,
        KQ=KQ,
        NKV=NKV,
        KKV=KKV,
        **plan["cfg"],
        FUSED=fused,
        num_warps=plan["num_warps"],
    )
    return q, kv
