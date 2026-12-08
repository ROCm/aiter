"""Single-launch Gluon routing for gfx1250 (sigmoid scores, optional noaux_tc bias, flat top-k).

Drop-in for ``routing(logits, k, score_mode="sigmoid", bias=..., renorm=..., routed_scaling_factor=...,
use_grouped_topk=..., num_expert_group=1, topk_group=1)``: same RoutingData / gather / scatter, bit for bit.
Launch configs: configs/gfx1250/gluon/moe/routing/DEFAULT.json, keyed by the largest token count each entry serves.
"""

import functools
import json
import os

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.moe.routing_gluon import (
    routing_sigmoid_gluon,
)
from aiter.ops.triton.moe.moe_routing.routing import (
    ExptData,
    RoutingData,
    _compute_expt_data_internal,
)

_CFG_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "configs",
    "gfx1250",
    "gluon",
    "moe",
    "routing",
    "DEFAULT.json",
)
_MAX_POLLS = 1 << 20  # bound on every cross-program spin (~1 s)
_SCRATCH = {}
_LAUNCH = {}
_MAX_PROGS = 256  # <= one workgroup per CU: always co-resident


def _cdiv(a, b):
    return -(-a // b)


def _npow2(x):
    return 1 << (x - 1).bit_length()


def _spec(a):
    """What Triton specializes a runtime argument on (dtype / 16-byte alignment / 32-bit range, int == 1)."""
    if isinstance(a, torch.Tensor):
        return (a.dtype, a.data_ptr() % 16 == 0, a.untyped_storage().size() < 2**31)
    return (type(a), a == 1, a % 16 == 0, -(2**31) <= a < 2**31)


@functools.cache
def _configs():
    with open(_CFG_PATH) as f:
        cfg = json.load(f)
    return sorted((int(k), v) for k, v in cfg.items())


def _pick_config(n_tokens):
    table = _configs()
    for t_max, v in table:
        if n_tokens <= t_max:
            return v
    return table[-1][1]


def _scratch(device, n_prog, ep):
    """Per-device scratch, zero-initialised once; each launch's readers clear what they consume, so it is zero again
    after every launch (no host reset, CUDA-graph safe). Single stream: concurrent launches would share it.
    """
    key = (device, ep)
    buf = _SCRATCH.get(key)
    if buf is None or buf[0].shape[0] < n_prog:
        cap = max(n_prog, 256)
        buf = (
            torch.zeros((cap, ep), dtype=torch.int32, device=device),
            torch.zeros((cap, ep), dtype=torch.int32, device=device),
            torch.zeros(4, dtype=torch.int32, device=device),
            torch.zeros(cap, dtype=torch.int64, device=device),
        )
        _SCRATCH[key] = buf
    return buf


def routing_error_flags(device=None):
    """Error bits of the launches so far (1: counts, 2: slice look-back, 4: gate bases timed out); 0 when healthy. Syncs.
    A timed-out launch may leave stale scratch: drop it with ``_SCRATCH.clear()`` before the next call.
    """
    device = device or torch.device("cuda", torch.cuda.current_device())
    return [int(b[2][3].item()) for k, b in _SCRATCH.items() if k[0] == device]


def routing_sigmoid(
    logits: torch.Tensor,
    n_expts_act: int,
    *,
    bias: torch.Tensor | None = None,
    renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    block_m: int | None = None,
    config: dict | None = None,
    tree: int | None = None,
    low_id_ties: bool = False,
    hidden: torch.Tensor | None = None,
):
    """Sigmoid(+bias) flat top-k + expert sort + ExptData in one launch. Returns (RoutingData, gather, scatter).
    On equal scores the higher expert id wins (as routing()); low_id_ties=True keeps the lower id (torch.topk,
    biased_grouped_topk). With hidden [T, D] bf16 the same launch also returns its MXFP8 rows (fp8 e4m3 values,
    uint8 e8m0 scales; downcast_to_mxfp8_rows(hidden, fp8, pow2_scale=True) bit for bit).
    """
    assert logits.dim() == 2 and logits.stride(1) == 1
    assert logits.dtype in (torch.float32, torch.bfloat16)
    assert n_expts_act == 16 and renorm, "only k=16 with renorm is implemented"
    n_tokens, n_expts_tot = logits.shape
    assert n_tokens >= 1 and n_expts_tot <= 1024
    if bias is not None:
        assert bias.shape == (n_expts_tot,) and bias.dtype == torch.float32
    device = logits.device
    k = n_expts_act
    n_gates = n_tokens * k
    if block_m is None:
        tokens_per_expt = max(1, n_gates // n_expts_tot)
        block_m = max(16, min(_npow2(tokens_per_expt), 128))
    cfg = config or _pick_config(n_tokens)
    num_warps = cfg["num_warps"]
    rows_tile = cfg["R"]
    rows_per_prog = max(cfg["min_rows"], _cdiv(n_tokens, cfg["max_progs"]))
    # extra row-less programs only split the expert scan (phase B) into smaller slices
    n_prog = min(
        max(_cdiv(n_tokens, rows_per_prog), cfg.get("min_progs", 1)), _MAX_PROGS
    )
    rpp_pad = max(rows_tile, _npow2(rows_per_prog))
    ep = _npow2(n_expts_tot)
    gp = _npow2(n_prog)
    epb = _npow2(_cdiv(ep, n_prog))
    lb_t1 = min(32, epb)
    lb_w0 = min(num_warps, max(1, gp // (32 // lb_t1)))

    blk_cnt, base, sync, flag = _scratch(device, n_prog, ep)
    topk_ids = torch.empty((n_tokens, k), dtype=torch.int16, device=device)
    hist = torch.empty((n_expts_tot,), dtype=torch.int32, device=device)
    # same buffers / dtypes / views as sort_tokens
    idx_dtype = (
        torch.uint16 if n_gates <= (65535 if n_tokens > 16 else 65536) else torch.int32
    )
    combined_indx = torch.empty(n_gates * 2, dtype=idx_dtype, device=device)
    gather_indx = combined_indx[:n_gates]
    scatter_indx = combined_indx[n_gates:]
    gate_scal = torch.empty(n_gates, dtype=logits.dtype, device=device)
    token_offs_raw, token_offs_pad, block_pid_map, _, _, block_m_log2 = (
        _compute_expt_data_internal(n_expts_tot, n_gates, block_m, device)
    )
    kidx = gather_indx.view(torch.int16) if idx_dtype == torch.uint16 else gather_indx
    kscat = (
        scatter_indx.view(torch.int16) if idx_dtype == torch.uint16 else scatter_indx
    )

    args = (
        logits,
        logits.stride(0),
        bias if bias is not None else logits,
        topk_ids,
        hist,
        token_offs_raw,
        token_offs_pad,
        block_pid_map,
        kidx,
        kscat,
        gate_scal,
        blk_cnt,
        base,
        flag,
        sync,
        n_tokens,
        rows_per_prog,
        block_pid_map.shape[0],
        _MAX_POLLS,
    )
    meta = {
        "E": n_expts_tot,
        "EP": ep,
        "K": k,
        "HAS_BIAS": bias is not None,
        "ROUND_W": bias is not None and logits.dtype != torch.float32,
        "TREE": (
            tree
            if tree is not None
            else (
                0
                if n_tokens <= 256
                else (
                    1
                    if bias is not None
                    else (2 if logits.dtype == torch.float32 else 3)
                )
            )
        ),
        "ROUTED_SCALING": float(routed_scaling_factor),
        "BLOCK_M_LOG2": block_m_log2,
        "R": rows_tile,
        "RPP_PAD": rpp_pad,
        "GP": gp,
        "EPB": epb,
        "NUM_WARPS": num_warps,
        "LB_T0": 32 // lb_t1,
        "LB_T1": lb_t1,
        "LB_W0": lb_w0,
        "CAP": 64,
        "LOW_ID_TIES": low_id_ties,
    }
    if hidden is not None:
        assert hidden.dim() == 2 and hidden.shape[0] == n_tokens
        assert hidden.dtype == torch.bfloat16 and hidden.stride(1) == 1
        assert hidden.shape[1] % 32 == 0
        hidden_q = torch.empty(hidden.shape, dtype=torch.float8_e4m3fn, device=device)
        hidden_s = torch.empty(
            (n_tokens, hidden.shape[1] // 32), dtype=torch.uint8, device=device
        )
        qargs = (hidden, hidden.stride(0), hidden_q, hidden_s, hidden.shape[1], True)
    else:
        qargs = (logits, 0, logits, logits, 0, False)
    # cached launch: skips Triton's per-call argument binding; the key holds everything the binder specializes on
    key = (device, tuple(meta.values()), qargs[4:]) + tuple(
        _spec(a) for a in args + qargs[:4]
    )
    ck = _LAUNCH.get(key)
    if ck is None:
        ck = routing_sigmoid_gluon[(n_prog,)](
            *args,
            **meta,
            Hidden=qargs[0],
            stride_h=qargs[1],
            HiddenQ=qargs[2],
            HiddenS=qargs[3],
            QD=qargs[4],
            QUANT_X=qargs[5],
            num_warps=num_warps,
        )
        _LAUNCH[key] = ck
    else:
        stream = torch.cuda.current_stream(device).cuda_stream
        allargs = args + tuple(meta.values()) + qargs
        ck.run(
            n_prog,
            1,
            1,
            stream,
            ck.function,
            ck.packed_metadata,
            ck.launch_metadata((n_prog, 1, 1), stream, *allargs),
            triton.knobs.runtime.launch_enter_hook,
            triton.knobs.runtime.launch_exit_hook,
            *allargs,
        )
    expt_data = ExptData(hist, token_offs_raw, token_offs_pad, block_pid_map)
    routing_data = RoutingData(
        block_m=block_m,
        gate_scal=gate_scal,
        expt_hist=hist,
        n_expts_tot=n_expts_tot,
        n_expts_act=k,
        expt_data=expt_data,
        topk_ids=topk_ids,
    )
    if hidden is not None:
        return routing_data, gather_indx, scatter_indx, hidden_q, hidden_s
    return routing_data, gather_indx, scatter_indx
