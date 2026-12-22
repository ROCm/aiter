"""Phase 3 Wave 6: Wave-Balanced Interleaved SplitGrid + 64-bit SWAR ColScan + High-Occupancy Place&Map
+ Production Drop-in Dispatcher `routing_sigmoid_d3_hip`."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
import torch

from aiter.ops.triton.moe.moe_routing.routing import (
    ExptData,
    RoutingData,
    _compute_expt_data_internal,
)

_DIR = Path(__file__).resolve().parent
_HIP_SRC = _DIR / "hip_route_w6.hip"
_SO_PATH = _DIR / "libhip_route_w6.so"

_LIB = None
_ZERO_BIAS: dict[torch.device, torch.Tensor] = {}


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    need_build = (not _SO_PATH.exists()) or (_HIP_SRC.stat().st_mtime > _SO_PATH.stat().st_mtime)
    if need_build:
        cmd = [
            "hipcc", "-O3", "--offload-arch=gfx1250", "-fno-fast-math",
            "-shared", "-fPIC", str(_HIP_SRC), "-o", str(_SO_PATH),
        ]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(_SO_PATH))
    vp = ctypes.c_void_p
    ci = ctypes.c_int

    lib.launch_w6_topk_cnt.argtypes = [vp, ci, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_w6_topk_cnt.restype = None

    lib.launch_w6_splitgrid.argtypes = [vp, ci, vp, vp, ci, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    lib.launch_w6_splitgrid.restype = None

    lib.launch_w6_colscan.argtypes = [vp, vp, vp, ci, ci, vp]
    lib.launch_w6_colscan.restype = None

    lib.launch_w6_place_and_map.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.launch_w6_place_and_map.restype = None

    lib.launch_w6_direct_map_place_256.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.launch_w6_direct_map_place_256.restype = None

    _LIB = lib
    return lib


def _get_zero_bias(device: torch.device) -> torch.Tensor:
    z = _ZERO_BIAS.get(device)
    if z is None:
        z = torch.zeros((896,), dtype=torch.float32, device=device)
        _ZERO_BIAS[device] = z
    return z


def routing_sigmoid_hip_w6(
    logits: torch.Tensor,
    n_expts_act: int = 16,
    *,
    bias: torch.Tensor | None = None,
    block_m: int = 64,
    fold_tail: int = 0,
    block_m2: int | None = None,
    fold_tail2: int = 0,
    hidden: torch.Tensor | None = None,
    cb: int = 64,
    n_q_wgs: int = 0,         # 0 => match n_blk; >0 => explicit wave-balanced Quant WGs!
    interleave: bool = True,  # Interleave TopK and Quant WGs across XCDs/waves!
    direct_2k: bool = False,  # 2-kernel 256-thr direct path (fastest for M<=768!)
    colscan_wgs: int = 224,   # 224 or 112 (64-bit SWAR)
    p_cfg: int = 0,           # 0:128t/q2, 1:128t/q1, 2:64t/q2, 3:64t/q4
    nt_store: bool | None = None,  # None => auto (True iff n_gates > 65535!)
    low_id_ties: bool = True,
):
    """Wave 6 Wave-Balanced Interleaved SplitGrid + SWAR ColScan + High-Occupancy Place&Map."""
    assert logits.dim() == 2 and logits.shape[1] == 896 and logits.dtype == torch.float32 and logits.stride(1) == 1
    assert logits.stride(0) % 4 == 0
    assert n_expts_act == 16 and low_id_ties
    assert cb in (16, 32, 64, 128)
    n_tokens = logits.shape[0]
    if bias is not None:
        assert bias.shape == (896,) and bias.dtype == torch.float32 and bias.is_contiguous()
    if hidden is not None:
        assert hidden.dim() == 2 and hidden.shape == (n_tokens, 3584)
        assert hidden.dtype == torch.bfloat16 and hidden.stride(1) == 1 and hidden.stride(0) % 8 == 0

    use_map2 = (block_m2 is not None and block_m2 > 0)
    lib = _load_lib()
    k = 16
    n_expts_tot = 896
    n_gates = n_tokens * k
    n_blk = (n_tokens + cb - 1) // cb
    device = logits.device
    sp = torch.cuda.current_stream(device).cuda_stream
    bias_use = bias if bias is not None else _get_zero_bias(device)

    irw = torch.empty((n_tokens, k, 2), dtype=torch.int32, device=device)
    topk_ids = irw.view(torch.int16).view(n_tokens, k, 4)[:, :, 0]
    cnt_buf = torch.empty((n_blk, 1024), dtype=torch.uint8, device=device)
    hist = torch.empty((n_expts_tot,), dtype=torch.int32, device=device)

    idx_dtype = torch.uint16 if n_gates <= (65535 if n_tokens > 16 else 65536) else torch.int32
    is_u16 = 1 if idx_dtype == torch.uint16 else 0
    if nt_store is None:
        nt_store = (is_u16 == 0)

    combined_indx = torch.empty((n_gates * 2,), dtype=idx_dtype, device=device)
    gather_indx = combined_indx[:n_gates]
    scatter_indx = combined_indx[n_gates:]
    gate_scal = torch.empty((n_gates,), dtype=torch.float32, device=device)

    token_offs_raw, token_offs_pad, block_pid_map, _, _, block_m_log2 = (
        _compute_expt_data_internal(n_expts_tot, n_gates, block_m, device)
    )
    if use_map2:
        _, token_offs_pad2, block_pid_map2, _, _, block_m2_log2 = (
            _compute_expt_data_internal(n_expts_tot, n_gates, block_m2, device)
        )
        has_map2 = 1
        max_n_tiles2 = block_pid_map2.shape[0]
        p_offs_pad2 = token_offs_pad2.data_ptr()
        p_pid_map2 = block_pid_map2.data_ptr()
    else:
        token_offs_pad2 = None
        block_pid_map2 = None
        block_m2_log2 = 7
        has_map2 = 0
        max_n_tiles2 = 0
        p_offs_pad2 = 0
        p_pid_map2 = 0

    tree = 0 if n_tokens <= 256 else 1

    if hidden is not None:
        hidden_q = torch.empty((n_tokens, 1792), dtype=torch.uint8, device=device)
        hidden_s = torch.empty((n_tokens, 112), dtype=torch.uint8, device=device)
        lib.launch_w6_splitgrid(
            logits.data_ptr(), logits.stride(0), bias_use.data_ptr(),
            hidden.data_ptr(), hidden.stride(0),
            irw.data_ptr(), cnt_buf.data_ptr(),
            hidden_q.data_ptr(), hidden_s.data_ptr(),
            n_tokens, cb, tree, n_q_wgs, 1 if interleave else 0, sp,
        )
    else:
        hidden_q = None
        hidden_s = None
        lib.launch_w6_topk_cnt(
            logits.data_ptr(), logits.stride(0), bias_use.data_ptr(),
            irw.data_ptr(), cnt_buf.data_ptr(), n_tokens, cb, tree, sp,
        )

    if direct_2k:
        lib.launch_w6_direct_map_place_256(
            cnt_buf.data_ptr(), irw.data_ptr(), hist.data_ptr(), token_offs_raw.data_ptr(),
            token_offs_pad.data_ptr(), block_pid_map.data_ptr(),
            p_offs_pad2, p_pid_map2,
            gather_indx.data_ptr(), scatter_indx.data_ptr(), gate_scal.data_ptr(),
            n_gates, n_blk, cb, is_u16, has_map2,
            block_m_log2, fold_tail, block_pid_map.shape[0],
            block_m2_log2, fold_tail2, max_n_tiles2, sp,
        )
    else:
        base_buf = torch.empty((n_blk, 1024), dtype=torch.uint16, device=device)
        lib.launch_w6_colscan(
            cnt_buf.data_ptr(), base_buf.data_ptr(), hist.data_ptr(),
            n_blk, colscan_wgs, sp,
        )
        lib.launch_w6_place_and_map(
            hist.data_ptr(), irw.data_ptr(), base_buf.data_ptr(),
            token_offs_raw.data_ptr(), token_offs_pad.data_ptr(), block_pid_map.data_ptr(),
            p_offs_pad2, p_pid_map2,
            gather_indx.data_ptr(), scatter_indx.data_ptr(), gate_scal.data_ptr(),
            n_gates, cb, is_u16, has_map2, p_cfg, 1 if nt_store else 0,
            block_m_log2, fold_tail, block_pid_map.shape[0],
            block_m2_log2, fold_tail2, max_n_tiles2, sp,
        )

    ed = ExptData(hist, token_offs_raw, token_offs_pad, block_pid_map)
    rd = RoutingData(
        block_m=block_m, gate_scal=gate_scal, expt_hist=hist,
        n_expts_tot=n_expts_tot, n_expts_act=k, expt_data=ed, topk_ids=topk_ids,
    )
    if use_map2:
        ed2 = ExptData(hist, token_offs_raw, token_offs_pad2, block_pid_map2)
        rd2 = RoutingData(
            block_m=block_m2, gate_scal=gate_scal, expt_hist=hist,
            n_expts_tot=n_expts_tot, n_expts_act=k, expt_data=ed2, topk_ids=topk_ids,
        )
        return (rd, gather_indx, scatter_indx, hidden_q, hidden_s, rd2) if hidden is not None else (rd, gather_indx, scatter_indx, rd2)
    return (rd, gather_indx, scatter_indx, hidden_q, hidden_s) if hidden is not None else (rd, gather_indx, scatter_indx)


def routing_sigmoid_d3_hip(
    logits: torch.Tensor,
    n_expts_act: int = 16,
    *,
    bias: torch.Tensor | None = None,
    block_m: int = 64,
    fold_tail: int = 0,
    block_m2: int | None = None,
    fold_tail2: int = 0,
    hidden: torch.Tensor | None = None,
    low_id_ties: bool = True,
    **_unused_kwargs,
):
    """Production drop-in Route+Sort+MXFP4-Quant dispatcher (100% CUDA-graph safe, 0-bit E2E exact!).

    Drop-in compatible with `rsv2.routing_sigmoid_d3_v2`:
      - Supports both 1-map (`block_m2=None` or `block_m2=0`, returns 5-tuple `(rd, gi, si, xq, xs)`)
        and 2-map (`block_m2 > 0`, returns 6-tuple `(rd, gi, si, xq, xs, rd2)`).
      - M <= 256: delegates to single-kernel `k4.routing_gluon.routing_sigmoid` (13.1-14.4 us).
      - 256 < M <= 768: SplitGrid (CB=32, nq=0) + 224-WG SWAR ColScan + 64t/q2 Place&Map (nt0, 19.45 us @ M512).
      - 768 < M <= 4096: SplitGrid (CB=32, nq=0) + 224-WG SWAR ColScan + 128t/q1 Place&Map (nt0, 19.4 us @ M1707, 23.3 us @ M3500).
      - 4096 < M <= 10240: SplitGrid (CB=64, nq=0) + 224-WG SWAR ColScan + 128t/q1 Place&Map (nt1, 30.5 us @ M7147, 31.3 us @ M7770, 31.7 us @ M8192).
      - M > 10240: SplitGrid (CB=128, nq=0) + 224-WG SWAR ColScan + 128t/q2 Place&Map (nt1, ~47.5 us @ M16384).
    """
    n_tokens = logits.shape[0]
    use_map2 = (block_m2 is not None and block_m2 > 0)
    if n_tokens <= 256:
        from k4 import routing_gluon as rg
        cfg_rt = dict(decode=2, num_warps=4, R=4, sort_warps=16, nc64=True) if n_tokens <= 128 else None
        return rg.routing_sigmoid(
            logits, n_expts_act, bias=bias, block_m=block_m, fold_tail=fold_tail,
            block_m2=(block_m2 if use_map2 else None), fold_tail2=fold_tail2,
            hidden=hidden, quant_format="fp4", config=cfg_rt, low_id_ties=low_id_ties,
        )
    if n_tokens <= 768:
        return routing_sigmoid_hip_w6(
            logits, n_expts_act, bias=bias, block_m=block_m, fold_tail=fold_tail,
            block_m2=(block_m2 if use_map2 else None), fold_tail2=fold_tail2,
            hidden=hidden, cb=32, n_q_wgs=0, interleave=False, direct_2k=False,
            colscan_wgs=224, p_cfg=2, nt_store=False, low_id_ties=low_id_ties,
        )
    if n_tokens <= 4096:
        return routing_sigmoid_hip_w6(
            logits, n_expts_act, bias=bias, block_m=block_m, fold_tail=fold_tail,
            block_m2=(block_m2 if use_map2 else None), fold_tail2=fold_tail2,
            hidden=hidden, cb=32, n_q_wgs=0, interleave=False, direct_2k=False,
            colscan_wgs=224, p_cfg=1, nt_store=False, low_id_ties=low_id_ties,
        )
    if n_tokens <= 10240:
        return routing_sigmoid_hip_w6(
            logits, n_expts_act, bias=bias, block_m=block_m, fold_tail=fold_tail,
            block_m2=(block_m2 if use_map2 else None), fold_tail2=fold_tail2,
            hidden=hidden, cb=64, n_q_wgs=0, interleave=False, direct_2k=False,
            colscan_wgs=224, p_cfg=1, nt_store=True, low_id_ties=low_id_ties,
        )
    return routing_sigmoid_hip_w6(
        logits, n_expts_act, bias=bias, block_m=block_m, fold_tail=fold_tail,
        block_m2=(block_m2 if use_map2 else None), fold_tail2=fold_tail2,
        hidden=hidden, cb=128, n_q_wgs=0, interleave=False, direct_2k=False,
        colscan_wgs=224, p_cfg=0, nt_store=True, low_id_ties=low_id_ties,
    )


def make_w6_stage_fns(logits, bias, hidden, cb=64, block_m=64, fold_tail=0, block_m2=128, fold_tail2=0):
    """Isolated per-stage callables for Wave 6 micro-attribution."""
    lib = _load_lib()
    n_tokens = logits.shape[0]
    n_gates = n_tokens * 16
    n_blk = (n_tokens + cb - 1) // cb
    dev = logits.device
    bias_use = bias if bias is not None else _get_zero_bias(dev)
    idx_dtype = torch.uint16 if n_gates <= (65535 if n_tokens > 16 else 65536) else torch.int32
    is_u16 = 1 if idx_dtype == torch.uint16 else 0
    nts = 0 if is_u16 else 1
    tree = 0 if n_tokens <= 256 else 1

    irw = torch.empty((n_tokens, 16, 2), dtype=torch.int32, device=dev)
    cnt_buf = torch.empty((n_blk, 1024), dtype=torch.uint8, device=dev)
    base_buf = torch.empty((n_blk, 1024), dtype=torch.uint16, device=dev)
    hist = torch.empty((896,), dtype=torch.int32, device=dev)
    comb = torch.empty((n_gates * 2,), dtype=idx_dtype, device=dev)
    gi, si = comb[:n_gates], comb[n_gates:]
    gs = torch.empty((n_gates,), dtype=torch.float32, device=dev)
    hq = torch.empty((n_tokens, 1792), dtype=torch.uint8, device=dev)
    hs = torch.empty((n_tokens, 112), dtype=torch.uint8, device=dev)
    offs_raw, offs_pad1, pid_map1, _, _, bm1_log2 = _compute_expt_data_internal(896, n_gates, block_m, dev)
    if block_m2 is not None and block_m2 > 0:
        _, offs_pad2, pid_map2, _, _, bm2_log2 = _compute_expt_data_internal(896, n_gates, block_m2, dev)
        has_map2, max_t2, p_op2, p_pm2 = 1, pid_map2.shape[0], offs_pad2.data_ptr(), pid_map2.data_ptr()
    else:
        has_map2, bm2_log2, max_t2, p_op2, p_pm2 = 0, 7, 0, 0, 0

    sp0 = torch.cuda.current_stream(dev).cuda_stream
    lib.launch_w6_topk_cnt(
        logits.data_ptr(), logits.stride(0), bias_use.data_ptr(),
        irw.data_ptr(), cnt_buf.data_ptr(), n_tokens, cb, tree, sp0,
    )
    lib.launch_w6_colscan(cnt_buf.data_ptr(), base_buf.data_ptr(), hist.data_ptr(), n_blk, 224, sp0)
    torch.cuda.synchronize()

    def s1(nq, il):
        def fn():
            sp = torch.cuda.current_stream(dev).cuda_stream
            lib.launch_w6_splitgrid(
                logits.data_ptr(), logits.stride(0), bias_use.data_ptr(),
                hidden.data_ptr(), hidden.stride(0),
                irw.data_ptr(), cnt_buf.data_ptr(), hq.data_ptr(), hs.data_ptr(),
                n_tokens, cb, tree, nq, il, sp,
            )
        return fn

    def s3(pcfg, m2_f):
        def fn():
            sp = torch.cuda.current_stream(dev).cuda_stream
            lib.launch_w6_place_and_map(
                hist.data_ptr(), irw.data_ptr(), base_buf.data_ptr(),
                offs_raw.data_ptr(), offs_pad1.data_ptr(), pid_map1.data_ptr(),
                p_op2 if m2_f else 0, p_pm2 if m2_f else 0,
                gi.data_ptr(), si.data_ptr(), gs.data_ptr(),
                n_gates, cb, is_u16, m2_f, pcfg, nts,
                bm1_log2, fold_tail, pid_map1.shape[0], bm2_log2, fold_tail2, max_t2, sp,
            )
        return fn

    return {
        f"s1_nq0_cb{cb}": s1(0, 0),
        f"s1_nq32_il_cb{cb}": s1(32, 1),
        f"s1_nq64_il_cb{cb}": s1(64, 1),
        f"s1_nq128_il_cb{cb}": s1(128, 1),
        f"s3_128q2_cb{cb}": s3(0, has_map2),
        f"s3_128q1_cb{cb}": s3(1, has_map2),
        f"s3_64q2_cb{cb}": s3(2, has_map2),
        f"s3_64q4_cb{cb}": s3(3, has_map2),
    }
