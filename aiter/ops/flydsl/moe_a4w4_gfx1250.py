"""Routed A4W4 MoE layer on gfx1250 with the FlyDSL router, GEMM1 (W13 + SiTU) and GEMM2 (W2).

Choice by rows M (every output value equal to forward_routed_a4w4 of the a4w4_prefill package):
  M <= 2048: FlyDSL router (16 workgroups up to 128 rows), then the a4w4_prefill GEMMs of that M;
  2048 < M <= 8192: FlyDSL router with fused job lists, FlyDSL GEMM1 and GEMM2, a4w4_prefill combine;
  M > 8192, bf16 router logits or fewer than 256 compute units: forward_routed_a4w4 itself.
No host syncs: safe to capture in a CUDA graph and replay with new inputs.
Every call has its own zeroed router state and metadata block: no state is shared between calls or streams.
"""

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

# Shapes the kernels are built for: experts, hidden size, 2 x intermediate size, top-k
E, D, N13, TOPK = 896, 3584, 1536, 16
# GEMM workgroups and job-list consumers: one per compute unit
N_WG = 256
FLY_MIN_M, FLY_MAX_M = 2049, 32 * N_WG
# Values the kernels implement
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0

_compiled = {}
_state = {}
# Launch arguments of captured launches stay alive while their graph can replay
_keep = []


def _run(dev, key, build, args):
    handle = _compiled.get((dev, key))
    if handle is None:
        # flyc.compile with device arguments compiles and launches once
        _compiled[(dev, key)] = flyc.compile(build(), *args)
    else:
        handle(*args)
    if torch.cuda.is_current_stream_capturing():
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
        _state[dev] = st
    return st


def _ptr(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def _dense(t):
    # the kernels need unit inner stride, 16-byte aligned base and row pitch
    pitch = t.stride(0) * t.element_size() if t.dim() == 2 else 0
    if t.stride(-1) == 1 and t.data_ptr() % 16 == 0 and pitch % 16 == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _check_weights(w):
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
):
    """Routed MoE layer on gfx1250: sigmoid(+bias) top-16 routing with renorm (ties keep the
    lower expert id), MXFP4 activations, SiTU GEMM1, GEMM2 and the weighted sum over top_k.
    hidden_states [M, 3584] bf16, router_logits [M, 896] fp32 or bf16, bias [896] or None,
    weights: the dict of moe_a8w4_forward (w13, w13_scale, w2, w2_scale views).
    exact_situ=True: GEMM1's SiTU in the operation order of forward_routed_a4w4 (equal output);
    False: a v_tanh_f32 SiTU, faster above 2048 rows, not bit-identical.
    Supported: top_k=16, routed_scaling_factor=1.0, situ_beta=4.0, situ_linear_beta=25.0,
    pow2_scale=True (MXFP4 scales are powers of two). Returns [M, 3584] bf16."""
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
    if M > FLY_MAX_M or lg.dtype != torch.float32 or not st["fly"]:
        return forward_routed_a4w4(x, lg, bias, weights)
    n = M * TOPK
    bm = 16 if M <= 256 else 32 if M <= 768 else 64 if M <= 3600 else 128
    fly = M >= FLY_MIN_M
    n_wg = 16 if M <= 128 else N_WG
    nw = 8 if M <= 8 * n_wg else 16 if M <= 16 * n_wg else 32
    tree = M <= 256

    e = lambda shape, dt: torch.empty(shape, dtype=dt, device=dev)
    hq, hs = e((M, D // 2), torch.uint8), e((M, D // 32), torch.uint8)
    ids = e((M, TOPK), torch.int16)
    gate = e((n + 31) // 32 * 32, torch.float32)[:n]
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
    # one zeroed block per call: router state, zero bias, debug words and everything later kernels index with
    # (a router watchdog stop leaves no undefined entry; calls on different streams share nothing)
    m0 = sw + ep + 64
    meta = torch.zeros(
        m0 + 2 * no + ntp + ep + 2 * n + nj, dtype=torch.int32, device=dev
    )
    state, dbg = meta[:sw], meta[sw + ep : sw + ep + 32]
    b = meta[sw : sw + E].view(torch.float32) if bias is None else bias.float()
    b = _dense(b)
    offs, offs_pad = meta[m0 : m0 + E + 1], meta[m0 + no : m0 + no + E + 1]
    p0 = m0 + 2 * no
    pid_map, hist = meta[p0 : p0 + nt], meta[p0 + ntp : p0 + ntp + E]
    # GEMM1 of the a4w4_prefill package reads gather and scatter as one 2 n buffer
    g0 = p0 + ntp + ep
    gath, scat = meta[g0 : g0 + n], meta[g0 + n : g0 + 2 * n]
    s = fx.Stream(torch.cuda.current_stream(dev).cuda_stream)
    args = [
        _ptr(lg), _ptr(x), _ptr(b), _ptr(state), _ptr(hq), _ptr(hs), _ptr(ids),
        _ptr(hist), _ptr(offs), _ptr(offs_pad), _ptr(pid_map), _ptr(gath), _ptr(scat),
        _ptr(gate), M, n_wg, lg.stride(0) * 4, x.stride(0) * 2, bm_log2, pid_map.shape[0],
    ]  # fmt: skip
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    if not fly:
        _run(
            di,
            ("router", nw, False, tree),
            lambda: router.build(nw, jobs=False, decode_tree=tree),
            (*args, s),
        )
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
            mq, ms = k4.w13((hq, hs), weights, (rd, gath, scat), mode=5, xcd_swizzle=8)
            y = kv2.launch_w2_v2(
                mq, ms, w2, s2, (rd, gath, scat), block_n=128, block_k=256, num_buffers=2, n_iters=1,
                x_resident=False, num_warps=2, xcd_swizzle=8, use_decode=True, do_reduce=False,
            )  # fmt: skip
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
        nwarp = 1 if M >= 512 else 2
        return rv2.launch_reduce_exact_split(
            y, scat, n_split=14, num_warps=nwarp, cache_mod=".cv"
        )

    # FlyDSL GEMMs on the router's job lists: n_wg workgroups, a list entry is 4 int32
    j0 = g0 + 2 * n
    j13, j2 = meta[j0 : j0 + 4 * c13].view(c13, 4), meta[j0 + 4 * c13 : j0 + nj].view(
        c2, 4
    )
    yq, ys, o = (
        e((n, N13 // 4), torch.uint8),
        e((n, N13 // 64), torch.uint8),
        e((n, D), torch.int16),
    )
    _run(
        di,
        ("router", nw, True, False),
        lambda: router.build(nw, jobs=True),
        (*args, _ptr(j13), _ptr(j2), c13, c2, s),
    )
    _run(
        di, ("gemm1", exact_situ), lambda: gemm1.build(exact=exact_situ),
        (_ptr(hq), _ptr(hs), _ptr(weights["w13"]), _ptr(weights["w13_scale"]), _ptr(gath), _ptr(j13),
         _ptr(yq), _ptr(ys), c13, M, N_WG, hq.stride(0), hs.stride(0), _ptr(dbg), s),
    )  # fmt: skip
    _run(
        di, ("gemm2",), lambda: gemm2.build(),
        (_ptr(yq), _ptr(ys), _ptr(weights["w2"]), _ptr(weights["w2_scale"]), _ptr(gate), _ptr(j2),
         _ptr(o), c2, N_WG, _ptr(dbg), s),
    )  # fmt: skip
    return rv2.launch_reduce_exact_split(
        o.view(torch.bfloat16), scat, n_split=14, num_warps=1, cache_mod=".cv"
    )
