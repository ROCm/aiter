"""Routed A4W4 MoE layer on gfx1250 with the FlyDSL router, GEMM1 (W13 + SiTU) and GEMM2 (W2).

Choice by rows M (every output value equal to forward_routed_a4w4 of the a4w4_prefill package):
  M <= 768: FlyDSL router (16 workgroups up to 128 rows), then the a4w4_prefill GEMMs of that M;
  768 < M <= 8192: FlyDSL router with fused job lists, FlyDSL GEMM1 and GEMM2, a4w4_prefill combine
    (dyn_tail: GEMM1 takes the jobs of its last rounds from a counter, exact SiTU only);
  M > 8192, bf16 router logits or fewer than 256 compute units: forward_routed_a4w4 itself.
No host syncs: safe to capture in a CUDA graph and replay with new inputs.
A router watchdog timeout (wrong outputs of that call) is recorded per device: moe_a4w4_router_errors() reads it, and a later
eager call raises.
The FlyDSL kernels prefetch their whole code into the instruction cache at their start. Above 768 rows the router writes one
8-byte [gather, gate] record per sorted row for the FlyDSL GEMMs. Up to 256 rows each stream keeps one routing block, zeroed at
its first use outside a graph capture (the router clears its counters at the end of every call and rewrites every entry the
later kernels read, zeros after a watchdog stop); above 256 rows every call has its own zeroed block.
"""

import functools
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.ops.triton._gluon_kernels.gfx1250.moe.a4w4_prefill import (
    kernels_halfk_lowreg as khl,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.a4w4_prefill import (
    kernels_persist_w2_v2 as kpw2,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.a4w4_prefill import (
    kernels_v2 as kv2,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.a4w4_prefill import (
    reduce_v2 as rv2,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.a4w4_prefill import (
    variant_model as k4,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.a4w4_prefill.moe_a4w4_fast import (
    forward_routed_a4w4,
)
from aiter.ops.triton.moe.moe_routing.routing import (
    ExptData,
    RoutingData,
    _compute_expt_data_internal,
)

from .kernels import moe_a4w4_gemm1_gfx1250 as gemm1
from .kernels import moe_a4w4_gemm2_gfx1250 as gemm2
from .kernels import moe_a4w4_router_gfx1250 as router
from .kernels.tensor_shim import current_raw_stream

# Shapes the kernels are built for: experts, hidden size, 2 x intermediate size, top-k
E, D, N13, TOPK = 896, 3584, 1536, 16
# GEMM workgroups and job-list consumers: one per compute unit
N_WG = 256
# from here on the FlyDSL GEMMs are faster, measured in a whole layer (norm, front GEMMs, this op, shared down, latent up)
FLY_MIN_M, FLY_MAX_M = 769, 32 * N_WG
# GEMM1's dynamic tail from this many rows
DYN_MIN_M = 2049
# Router with few workgroups that publish tagged counts (see router.body()): (largest M, waves of
# a workgroup, workgroups). Measured against 8 waves in 16 workgroups, above 128 rows in N_WG.
ROUTE_TAGS = os.environ.get("VLLM_K31_ROUTER_TAGS", "0") == "1"
# Expert GEMMs of the decode rows (up to 256): gate/up with K stages of 512 inputs in
# place of 256, and up to ONCE_MAX_M rows the weights of both GEMMs are loaded with the
# "read once" cache hint. Same values, no change of waits.
EXPERT_STAGES = os.environ.get("VLLM_K31_EXPERT_STAGES", "0") == "1"
ONCE_MAX_M = 160


def _expert_plan(M):
    # tile mode of gate/up and cache hint of the weight loads for M decode rows
    if not EXPERT_STAGES:
        return 0, ""
    return 4 if 4 < M <= 16 else 5, ".cs" if M <= ONCE_MAX_M else ""


ROUTE_GRIDS = ((40, 16, 8), (208, 16, 16))
# Values the kernels implement
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0
# GEMM1 rounds whose jobs come from a counter with dyn_tail=True
DYN_TAIL = 2
# the same for GEMM2: below and from DYN_MIN_M rows (5 rounds cost 1 us at 800 to 1,000 rows, 2 rounds give half the gain at 7,770)
DYN_TAIL2 = (2, 5)

_compiled = {}
_state = {}
# Launch arguments of captured launches stay alive while their graph can replay
_keep = []


class _Ptr(int):
    """The address of a buffer among the launch arguments."""


def _run(dev, key, build, args, capturing):
    handle = _compiled.get((dev, key))
    if handle is None:
        # flyc.compile with device arguments compiles and launches once. Only this call
        # needs typed pointers, the compiled launcher takes addresses.
        typed = [
            flyc.from_c_void_p(fx.Uint8, a) if isinstance(a, _Ptr) else a for a in args
        ]
        _compiled[(dev, key)] = flyc.compile(build(), *typed)
    else:
        handle(*args)
    if capturing:
        _keep.append(args)


def _device_state(dev):
    st = _state.get(dev)
    if st is None:
        props = torch.cuda.get_device_properties(dev)
        if not props.gcnArchName.startswith("gfx1250"):
            raise RuntimeError(
                f"moe_a4w4_forward needs gfx1250, got {props.gcnArchName}"
            )
        st = {"fly": props.multi_processor_count >= N_WG}
        # router watchdog timeouts of any call on this device (the outputs of that call are wrong), read lazily
        st["err"] = torch.zeros(1, dtype=torch.int32, device=dev)
        st["err_host"] = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        st["err_stream"] = torch.cuda.Stream(dev)
        st["err_evt"], st["err_done"] = torch.cuda.Event(), torch.cuda.Event()
        st["err_calls"], st["err_pending"], st["err_failed"] = 0, False, False
        # up to 256 rows: the routing block of each stream (kept for the life of the process: graphs may replay into it)
        st["zo"] = {}
        _state[dev] = st
    return st


def moe_a4w4_router_errors(device=None, reset=True):
    """Number of router watchdog timeouts (0 or 1) since the last reset on this device, with a host sync.
    A timeout means a call's outputs are wrong; moe_a4w4_forward also raises at a later eager call.
    """
    dev = torch.device(
        "cuda",
        torch.cuda.current_device() if device is None else torch.device(device).index,
    )
    st = _device_state(dev)
    n = int(st["err"].item())
    if reset:
        st["err"].zero_()
        st["err_failed"] = False
    return n


def _watch_router(st, dev, capturing):
    # eager calls only, no host sync: every 32nd call copies the error word to the host behind the router on a side
    # stream, and a later call raises once that copy shows a timeout
    if capturing:
        return
    if st["err_pending"] and st["err_evt"].query():
        st["err_pending"] = False
        st["err_failed"] |= bool(st["err_host"][0])
    if st["err_failed"]:
        raise RuntimeError(
            "moe_a4w4_forward: the router's grid-wide wait timed out in an earlier call, whose outputs are wrong; "
            "see moe_a4w4_router_errors()"
        )
    st["err_calls"] += 1
    if not st["err_pending"] and st["err_calls"] % 32 == 1:
        st["err_done"].record(torch.cuda.current_stream(dev))
        st["err_stream"].wait_event(st["err_done"])
        with torch.cuda.stream(st["err_stream"]):
            st["err_host"].copy_(st["err"], non_blocking=True)
        st["err_evt"].record(st["err_stream"])
        st["err_pending"] = True


def _route_grid(M):
    """(waves of a workgroup, workgroups, workgroups of a cluster, tagged counts) of the router."""
    if ROUTE_TAGS:
        for most, waves, n_wg in ROUTE_GRIDS:
            if M <= most:
                return waves, n_wg, n_wg, True
    n_wg = 16 if M <= 128 else N_WG
    return 8 if M <= 8 * n_wg else 16 if M <= 16 * n_wg else 32, n_wg, 16, False


def _ptr(t):
    return _Ptr(t.data_ptr())


def _dense(t):
    # the kernels need unit inner stride, 16-byte aligned base and row pitch
    pitch = t.stride(0) * t.element_size() if t.dim() == 2 else 0
    if t.stride(-1) == 1 and t.data_ptr() % 16 == 0 and pitch % 16 == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


# Weight layouts that _check_weights accepted
_layouts = set()


def _check_weights(w):
    layout = tuple([(k, t.dtype, t.shape, t.stride()) for k, t in w.items()])
    if layout in _layouts:
        return
    want = {
        "w13": (E, D // 2 * 16, N13 // 16),
        "w2": (E, N13 // 4 * 16, D // 16),
        "w13_scale": (E, D, N13 // 32),
        "w2_scale": (E, N13 // 2, D // 32),
    }
    for k, shape in want.items():
        t = w[k]
        if t.dtype != torch.uint8 or tuple(t.shape) != shape:
            raise ValueError(
                f"weights[{k!r}] must be the uint8 view of shape {shape} that the "
                f"a4w4/a8w4 chains use, got {t.dtype} {tuple(t.shape)}"
            )
        if not t.transpose(-1, -2).is_contiguous():
            raise ValueError(
                f"weights[{k!r}] must be a transposed view of contiguous storage"
            )
    _layouts.add(layout)


@functools.lru_cache(maxsize=4096)
def _sizes(M, bm, fly):
    """Tiles, job counts and the regions of the zeroed int32 block of a call, all in elements."""
    n = M * TOPK
    # sizes as _compute_expt_data_internal; job lists hold every list for n rows
    _, _, pid0, _, blk, bm_log2 = _compute_expt_data_internal(E, n, bm, "meta")
    tiles = n // 192 + E + 1
    c13, c2 = ((6 * tiles + 256 + 255) // 256) * 256, ((7 * tiles + 255) // 256) * 256
    nt, no, nj = pid0.shape[0], -(-(E + 1) // blk) * blk, (c13 + c2) * 4 if fly else 0
    # regions start 256-byte aligned
    ntp, ep, sw = (
        -(-nt // 64) * 64,
        -(-E // 64) * 64,
        -(-router.state_words(E) // 64) * 64,
    )
    m0 = sw + ep + 64
    # the FlyDSL GEMMs read [gather, gate] records (2 n words), the older GEMMs gather and scatter as one 2 n buffer
    ng = 3 * n if fly else 2 * n
    p0 = m0 + 2 * no
    g0 = p0 + ntp + ep
    return bm_log2, c13, c2, nt, no, ntp, ep, sw, m0, p0, g0, ng, g0 + ng + nj


def _expert_rows(y, scat, tokens):
    if y.ndim == 3 and y.shape[0] == 1:
        y = y.squeeze(0)
    if y.ndim != 2 or y.shape[1] != D or y.shape[0] < tokens * TOPK:
        raise ValueError("unexpected W2 output shape")
    return y, scat.view(tokens, TOPK)


def moe_a4w4_forward(
    hidden_states,
    router_logits,
    weights,
    *,
    top_k=16,
    e_score_correction_bias=None,
    routed_scaling_factor=1.0,
    situ_beta=4.0,
    situ_linear_beta=25.0,
    pow2_scale=True,
    exact_situ=True,
    dyn_tail=True,
    combine=True,
):
    """Routed MoE layer on gfx1250: sigmoid(+bias) top-16 routing with renorm (ties keep the
    lower expert id), MXFP4 activations, SiTU GEMM1, GEMM2 and the weighted sum over top_k.
    hidden_states [M, 3584] bf16, router_logits [M, 896] fp32 or bf16, bias [896] or None,
    weights: the dict of moe_a8w4_forward (w13, w13_scale, w2, w2_scale views).
    exact_situ=True: GEMM1's SiTU in the operation order of forward_routed_a4w4 (equal output);
    False: a v_tanh_f32 SiTU, faster above 2048 rows, not bit-identical.
    dyn_tail=True (with exact_situ=True, above 2048 rows): GEMM1 runs the jobs of its last DYN_TAIL rounds in the order
    workgroups finish (a global counter) instead of the static list: same output values, faster on skewed routing.
    Supported: top_k=16, routed_scaling_factor=1.0, situ_beta=4.0, situ_linear_beta=25.0,
    pow2_scale=True (MXFP4 scales are powers of two). Returns [M, 3584] bf16.
    combine=False, below FLY_MIN_M rows: returns the weighted outputs of the experts, [M * 16, 3584] bf16, and
    their rows by token, [M, 16] int32, for a kernel that adds them up itself, as ExpertReduceNorm.
    """
    M = hidden_states.shape[0]
    if top_k != TOPK:
        raise ValueError(f"moe_a4w4_forward supports top_k={TOPK}, got {top_k}")
    if float(routed_scaling_factor) != 1.0:
        raise ValueError(
            f"moe_a4w4_forward supports routed_scaling_factor=1.0, got {routed_scaling_factor}"
        )
    if float(situ_beta) != SITU_BETA or float(situ_linear_beta) != SITU_LINEAR_BETA:
        raise ValueError(
            f"moe_a4w4_forward supports situ_beta={SITU_BETA} and situ_linear_beta="
            f"{SITU_LINEAR_BETA}, got {situ_beta} and {situ_linear_beta}"
        )
    if not pow2_scale:
        raise ValueError(
            "moe_a4w4_forward has power-of-two MXFP4 scales only (pow2_scale=True)"
        )
    if (
        hidden_states.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or hidden_states.shape[1] != D
    ):
        raise ValueError(
            f"hidden_states must be [M, {D}] bf16, got {hidden_states.dtype} {tuple(hidden_states.shape)}"
        )
    if tuple(router_logits.shape) != (M, E) or router_logits.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise ValueError(
            f"router_logits must be [M, {E}] fp32 or bf16, got {router_logits.dtype} {tuple(router_logits.shape)}"
        )
    _check_weights(weights)
    if e_score_correction_bias is not None and tuple(e_score_correction_bias.shape) != (
        E,
    ):
        raise ValueError(f"e_score_correction_bias must have shape ({E},)")
    if M == 0:
        return hidden_states.new_empty((0, D))
    dev = hidden_states.device
    others = [router_logits, *weights.values()]
    if e_score_correction_bias is not None:
        others.append(e_score_correction_bias)
    if any(t.device != dev for t in others):
        raise ValueError(
            "moe_a4w4_forward: all tensors must be on the device of hidden_states"
        )
    st = _device_state(dev)
    x, lg = _dense(hidden_states), _dense(router_logits)
    bias = None if e_score_correction_bias is None else _dense(e_score_correction_bias)
    if not combine and (M >= FLY_MIN_M or lg.dtype != torch.float32 or not st["fly"]):
        raise ValueError(f"no separate expert outputs for {M} rows, {lg.dtype} logits")
    if M > FLY_MAX_M or lg.dtype != torch.float32 or not st["fly"]:
        return forward_routed_a4w4(x, lg, bias, weights)
    n = M * TOPK
    bm = 16 if M <= 256 else 32 if M <= 768 else 64 if M <= 3600 else 128
    fly = M >= FLY_MIN_M
    nw, n_wg, cs, tags = _route_grid(M)
    tree = M <= 256

    e = lambda shape, dt: torch.empty(shape, dtype=dt, device=dev)
    hq, hs = e((M, D // 2), torch.uint8), e((M, D // 32), torch.uint8)
    ids = e((M, TOPK), torch.int16)
    gate = e((n + 31) // 32 * 32, torch.float32)[:n]
    bm_log2, c13, c2, nt, no, ntp, ep, sw, m0, p0, g0, ng, size = _sizes(M, bm, fly)
    # one zeroed block per call: router state, zero bias, debug words and everything later kernels index with
    # (a router watchdog stop leaves no undefined entry; calls on different streams share nothing)
    pz = tree
    zk = current_raw_stream(dev)
    capturing = torch.cuda.is_current_stream_capturing()
    meta = st["zo"].get(zk) if pz else None
    if meta is None or meta.numel() < size:
        if pz and zk not in st["zo"] and not capturing:
            # sized for the largest M of this path (256 rows: bm 16, n 4096)
            _, _, pmx, _, bmx, _ = _compute_expt_data_internal(
                E, 256 * TOPK, 16, "meta"
            )
            big = (
                m0
                + 2 * (-(-(E + 1) // bmx) * bmx)
                + (-(-pmx.shape[0] // 64) * 64)
                + ep
                + 2 * 256 * TOPK
            )
            st["zo"][zk] = torch.zeros(max(big, size), dtype=torch.int32, device=dev)
            meta = st["zo"][zk]
        else:
            meta = torch.zeros(size, dtype=torch.int32, device=dev)
    base = meta.data_ptr()

    def at(i):
        return _Ptr(base + 4 * i)

    # GEMM1 of the a4w4_prefill package reads gather and scatter as one 2 n buffer
    scat = meta[g0 + ng - n : g0 + ng]
    b = None if bias is None else _dense(bias.float())
    s = fx.Stream(zk)
    args = [
        _ptr(lg), _ptr(x), at(sw) if b is None else _ptr(b), at(0), _ptr(hq), _ptr(hs), _ptr(ids),
        at(p0 + ntp), at(m0), at(m0 + no), at(p0), at(g0), at(g0 + ng - n),
        _ptr(gate), M, n_wg, lg.stride(0) * 4, x.stride(0) * 2, bm_log2, nt,
    ]  # fmt: skip
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    if not fly:
        _run(
            di,
            ("router", nw, cs, False, tree, pz, tags),
            lambda: router.build(
                nw,
                cs=cs,
                jobs=False,
                decode_tree=tree,
                persist=pz,
                tags=n_wg if tags else 0,
            ),
            (*args, _ptr(st["err"]), s),
            capturing,
        )
        _watch_router(st, dev, capturing)
        offs, offs_pad = meta[m0 : m0 + E + 1], meta[m0 + no : m0 + no + E + 1]
        pid_map, hist = meta[p0 : p0 + nt], meta[p0 + ntp : p0 + ntp + E]
        gath = meta[g0 : g0 + ng - n]
        rd = RoutingData(
            block_m=bm, gate_scal=gate, expt_hist=hist, n_expts_tot=E, n_expts_act=TOPK,
            expt_data=ExptData(hist, offs, offs_pad, pid_map), topk_ids=ids,
        )  # fmt: skip
        w13, s13, w2, s2 = (
            weights["w13"],
            weights["w13_scale"],
            weights["w2"],
            weights["w2_scale"],
        )
        # the GEMMs and combine of forward_routed_a4w4 for this M
        if M <= 256:
            tile, once = _expert_plan(M)
            mq, ms = k4.w13(
                (hq, hs), weights, (rd, gath, scat), mode=5, tile_mode=tile, xcd_swizzle=8,
                w_cache=once,
            )  # fmt: skip
            y = kv2.launch_w2_v2(
                mq, ms, w2, s2, (rd, gath, scat), block_n=128, block_k=256, num_buffers=2, n_iters=1,
                x_resident=False, num_warps=2, xcd_swizzle=8, use_decode=True, do_reduce=False,
                w_cache=once,
            )  # fmt: skip
            if not combine:
                # launch_w2_v2 returns [1, rows, hidden]. Match reduce_v2.
                return _expert_rows(y, scat, M)
            return rv2.launch_reduce_exact_split(
                y, scat, n_split=7, num_warps=4, cache_mod=".cv"
            )
        rf = (rd, gath, scat, pid_map.shape[0])
        mq, ms = khl.launch_halfk_lowreg(
            hq, hs, w13, s13, rf, is_w13=True, fold_tail=0, bn=256, bk=256, nw=4, xcd=16, l2_pf=2,
            cast_u16_gather=M > 768, early_refill=True, contig_gather=True,
            **({"fuse_w_tdm": True} if M <= 768 else {}),
        )  # fmt: skip
        y = kpw2.launch_w2_persist_v2(
            mq, ms, w2, s2, rf, bn=256, nw=4, n_tiles_per_wg=2, xcd=16, no_store_wait=3,
            store_cache=".cs", w_l2_pf=0, do_reduce=False,
        )  # fmt: skip
        if not combine:
            return _expert_rows(y, scat, M)
        nwarp = 1 if M >= 512 else 2
        return rv2.launch_reduce_exact_split(
            y, scat, n_split=14, num_warps=nwarp, cache_mod=".cv"
        )

    # FlyDSL GEMMs on the router's job lists: n_wg workgroups, a list entry is 4 int32
    j13, j2 = at(g0 + ng), at(g0 + ng + 4 * c13)
    yq, ys, o = (
        e((n, N13 // 4), torch.uint8),
        e((n, N13 // 64), torch.uint8),
        e((n, D), torch.int16),
    )
    d13 = DYN_TAIL if dyn_tail and exact_situ and M >= DYN_MIN_M else 0
    d2 = DYN_TAIL2[M >= DYN_MIN_M]
    # the job-list router has 16 or 32 waves per workgroup
    nw = max(nw, 16)
    _run(
        di,
        ("router", nw, True, False, d13 > 0),
        lambda: router.build(nw, jobs=True, count13=d13 > 0),
        (*args, j13, j2, c13, c2, _ptr(st["err"]), s),
        capturing,
    )
    _watch_router(st, dev, capturing)
    _run(
        di, ("gemm1", exact_situ, d13), lambda: gemm1.build(exact=exact_situ, dyn_tail=d13),
        (_ptr(hq), _ptr(hs), _ptr(weights["w13"]), _ptr(weights["w13_scale"]), at(g0), j13,
         _ptr(yq), _ptr(ys), c13, M, N_WG, hq.stride(0), hs.stride(0), at(sw + ep), s), capturing,
    )  # fmt: skip
    _run(
        di, ("gemm2", d2), lambda: gemm2.build(dyn_tail=d2),
        (_ptr(yq), _ptr(ys), _ptr(weights["w2"]), _ptr(weights["w2_scale"]), at(g0), j2,
         _ptr(o), c2, N_WG, at(sw + ep), s), capturing,
    )  # fmt: skip
    return rv2.launch_reduce_exact_split(
        o.view(torch.bfloat16), scat, n_split=14, num_warps=1, cache_mod=".cv"
    )
