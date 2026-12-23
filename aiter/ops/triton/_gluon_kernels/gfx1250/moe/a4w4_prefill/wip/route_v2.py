"""Single-launch (and 2-launch fallback) Route + Sort + MXFP4-Quant wrapper (`route_v2`).

Drop-in interface matching `routing_sigmoid_d3_hip(...)` in `p3_route/route_hip_best.py`.
CPU-safe to import; allocates persistent zeroed state buffer once per device (CUDAGraph replay safe).
"""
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
_HIP_SRC = _DIR / "route_v2.hip"
_SO_PATH = _DIR / "libroute_v2.so"

_LIB: ctypes.CDLL | None = None
_ZERO_BIAS: dict[torch.device, torch.Tensor] = {}
_STATE_BUF: dict[torch.device, torch.Tensor] = {}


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

    lib.route_v2_state_u32_size.argtypes = []
    lib.route_v2_state_u32_size.restype = ci

    lib.route_v2_err_u32_offset.argtypes = []
    lib.route_v2_err_u32_offset.restype = ci

    lib.launch_route_v2_one.argtypes = [
        vp, ci, vp, vp, ci, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci,
        ci, ci, ci, ci, ci,
        ci, ci, ci, ci, ci, ci, vp,
    ]
    lib.launch_route_v2_one.restype = None

    lib.launch_route_v2_two.argtypes = [
        vp, ci, vp, vp, ci, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci,
        ci, ci, ci, ci,
        ci, ci, ci, ci, ci, ci, vp,
    ]
    lib.launch_route_v2_two.restype = None

    _LIB = lib
    return lib


def _get_zero_bias(device: torch.device) -> torch.Tensor:
    z = _ZERO_BIAS.get(device)
    if z is None:
        z = torch.zeros((896,), dtype=torch.float32, device=device)
        _ZERO_BIAS[device] = z
    return z


def get_state_buf(device: torch.device) -> torch.Tensor:
    """Return persistent per-device state buffer (allocated & zeroed once; self-reset by last WG)."""
    buf = _STATE_BUF.get(device)
    if buf is None:
        lib = _load_lib()
        n_u32 = lib.route_v2_state_u32_size()
        buf = torch.zeros((n_u32,), dtype=torch.int32, device=device)
        _STATE_BUF[device] = buf
    return buf


def check_watchdog_err(device: torch.device) -> int:
    """Read watchdog error flag (host sync; use only in tests/diagnostics, never inside CUDAGraph)."""
    lib = _load_lib()
    buf = get_state_buf(device)
    off = lib.route_v2_err_u32_offset()
    return int(buf[off].item())


def reset_state_buf(device: torch.device) -> None:
    """Explicitly zero persistent state buffer (only needed for recovery after a watchdog timeout)."""
    get_state_buf(device).zero_()


def routing_sigmoid_v2(
    logits: torch.Tensor,
    n_expts_act: int = 16,
    *,
    bias: torch.Tensor | None = None,
    block_m: int = 128,
    fold_tail: int = 0,
    block_m2: int | None = None,
    fold_tail2: int = 0,
    hidden: torch.Tensor | None = None,
    low_id_ties: bool = True,
    # Tunable v2 knobs:
    mode: str = "one",          # "one" (1-launch persistent) or "two" (2-launch fallback)
    n_wg: int = 256,            # 256 or 512 (512 forces block_threads=256 in mode="one")
    block_threads: int = 512,   # 256 or 512
    epl: int = 8,               # 4 or 8 experts per 128-B cache line
    nt_quant: bool = False,     # NT store on hidden_q / hidden_s (False keeps L2 hot for W13)
    nt_scatter: bool | None = None,  # None => auto (True iff n_gates > 65535)
    strict_fence: bool = False, # True adds RELEASE/ACQUIRE global_wb/inv (diagnostic switch)
    small_fallback: bool = True,# Delegate M <= 256 to locked decode router (routing_gluon)
    **_unused_kwargs,
):
    """Drop-in replacement for `routing_sigmoid_d3_hip` using 1-launch (or 2-launch) atomic routing."""
    assert logits.dim() == 2 and logits.shape[1] == 896 and logits.dtype == torch.float32 and logits.stride(1) == 1
    assert logits.stride(0) % 4 == 0
    assert n_expts_act == 16 and low_id_ties
    n_tokens = logits.shape[0]
    use_map2 = (block_m2 is not None and block_m2 > 0)

    if small_fallback and n_tokens <= 256:
        from .. import routing_gluon as rg
        cfg_rt = dict(decode=2, num_warps=4, R=4, sort_warps=16, nc64=True) if n_tokens <= 128 else None
        return rg.routing_sigmoid(
            logits, n_expts_act, bias=bias, block_m=block_m, fold_tail=fold_tail,
            block_m2=(block_m2 if use_map2 else None), fold_tail2=fold_tail2,
            hidden=hidden, quant_format="fp4", config=cfg_rt, low_id_ties=low_id_ties,
        )

    assert n_wg in (256, 512), f"n_wg must be 256 or 512, got {n_wg}"
    assert n_tokens <= 64 * n_wg, f"T={n_tokens} exceeds max {64 * n_wg} for n_wg={n_wg}"
    assert epl in (1, 2, 4, 8, 16, 32), f"epl must be power of 2 in 1..32, got {epl}"
    assert mode in ("one", "two"), f"mode must be 'one' or 'two', got {mode}"

    if bias is not None:
        assert bias.shape == (896,) and bias.dtype == torch.float32 and bias.is_contiguous()
    if hidden is not None:
        assert hidden.dim() == 2 and hidden.shape == (n_tokens, 3584)
        assert hidden.dtype == torch.bfloat16 and hidden.stride(1) == 1 and hidden.stride(0) % 8 == 0

    lib = _load_lib()
    k = 16
    n_expts_tot = 896
    n_gates = n_tokens * k
    device = logits.device
    sp = torch.cuda.current_stream(device).cuda_stream
    bias_use = bias if bias is not None else _get_zero_bias(device)
    state_buf = get_state_buf(device)

    topk_ids = torch.empty((n_tokens, k), dtype=torch.int16, device=device)
    hist = torch.empty((n_expts_tot,), dtype=torch.int32, device=device)

    idx_dtype = torch.uint16 if n_gates <= (65535 if n_tokens > 16 else 65536) else torch.int32
    is_u16 = 1 if idx_dtype == torch.uint16 else 0
    if nt_scatter is None:
        nt_scatter = (is_u16 == 0)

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

    if hidden is not None:
        hidden_q = torch.empty((n_tokens, 1792), dtype=torch.uint8, device=device)
        hidden_s = torch.empty((n_tokens, 112), dtype=torch.uint8, device=device)
        p_h, sh = hidden.data_ptr(), hidden.stride(0)
        p_hq, p_hs = hidden_q.data_ptr(), hidden_s.data_ptr()
    else:
        hidden_q = None
        hidden_s = None
        p_h, sh, p_hq, p_hs = 0, 0, 0, 0

    if mode == "one":
        lib.launch_route_v2_one(
            logits.data_ptr(), logits.stride(0), bias_use.data_ptr(),
            p_h, sh, state_buf.data_ptr(),
            p_hq, p_hs, topk_ids.data_ptr(),
            hist.data_ptr(), token_offs_raw.data_ptr(),
            token_offs_pad.data_ptr(), block_pid_map.data_ptr(),
            p_offs_pad2, p_pid_map2,
            gather_indx.data_ptr(), scatter_indx.data_ptr(), gate_scal.data_ptr(),
            n_tokens, n_wg, block_threads, epl,
            is_u16, has_map2, 1 if nt_quant else 0, 1 if nt_scatter else 0,
            1 if strict_fence else 0,
            block_m_log2, fold_tail, block_pid_map.shape[0],
            block_m2_log2, fold_tail2, max_n_tiles2, sp,
        )
    else:
        irw_pos = torch.empty((n_gates, 2), dtype=torch.int32, device=device)
        lib.launch_route_v2_two(
            logits.data_ptr(), logits.stride(0), bias_use.data_ptr(),
            p_h, sh, state_buf.data_ptr(), irw_pos.data_ptr(),
            p_hq, p_hs, topk_ids.data_ptr(),
            hist.data_ptr(), token_offs_raw.data_ptr(),
            token_offs_pad.data_ptr(), block_pid_map.data_ptr(),
            p_offs_pad2, p_pid_map2,
            gather_indx.data_ptr(), scatter_indx.data_ptr(), gate_scal.data_ptr(),
            n_tokens, n_wg, block_threads, epl,
            is_u16, has_map2, 1 if nt_quant else 0, 1 if nt_scatter else 0,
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


# Alias matching locked router entry name
routing_sigmoid_d3_hip = routing_sigmoid_v2

__all__ = [
    "routing_sigmoid_v2",
    "routing_sigmoid_d3_hip",
    "get_state_buf",
    "check_watchdog_err",
    "reset_state_buf",
]
