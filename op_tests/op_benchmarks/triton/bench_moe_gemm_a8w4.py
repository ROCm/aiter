# adapted from triton_kernels package
# original code https://github.com/triton-lang/triton/blob/main/python/triton_kernels/bench/bench_mlp.py
"""Benchmark the fp8 x mxfp4 MoE MLP (two moe_gemm_a8w4 calls).

Each batch size is measured with `RotatingBufferBench` (CUDA graph replay)
and reported as up to three rows, keyed by the `layer` column:

  moe1   the gathered up projection alone   (N = dim2 / TP, K = dim1, + swiglu)
  moe2   the scattered down projection alone (N = dim1, K = dim2 / TP / 2)
  total  both back to back, i.e. the whole MLP

`total` is not `moe1 + moe2`: an isolated projection replays the same kernel
over and over, so its weights stay cache-resident in a way the real layer does
not. Compare like with like.

--layers picks which of those are measured, e.g. `--layers moe1 moe2` to skip
the back-to-back run, or `--layers moe1` for one projection on its own. The
setup is unchanged either way (moe2 needs moe1's output, so layer 1 always runs
once outside the timed region), so a row means the same thing whichever subset
it came from.

--act-dtype picks how the activations reach the kernel; the weights are mxfp4
either way, which is the w4 half of a8w4:

  fp8   e4m3 with one static scale per tensor, which the kernel multiplies back
        into the accumulator. Layer 1 quantizes its own output in the epilogue
        (Quant_static_scale), so the hand-off to layer 2 costs no separate
        quant kernel -- and so `moe1` here includes that quantization.
  mx8   mxfp8, i.e. e4m3 plus one ue8m0 scale per 32 values along K. Layer 1
        writes bf16 and layer 2's input is quantized separately.

Both static scales are calibrated from the data they quantize (max / 448),
outside the timed region; the layer-2 one needs layer 1's output magnitude, so
it costs one extra untimed bf16 call at setup.

For padded layers, as in vLLM, --unpadded-shape gives the model sizes. FLOPs and
weight bytes count only these. For gpt-oss-120b:
`--shape 3072 6144 --unpadded-shape 2880 5760 --experts 128 4
--activation swiglu --bias --gammas`.

--routed-experts pins how many experts receive tokens -- not to be confused
with the second value of --experts, which is top-k per token. The per-token
expert sets are built so exactly that many are hit whatever the batch size,
which holds the expert weight bytes fixed across a sweep. `batch * top-k`
routed rows cannot reach more experts than there are rows, so a tiny batch
pins fewer; the routed_experts column always reports what routing really used.

Everything except the GEMMs -- gating, routing, and the activation quantization
that feeds each layer -- is built once outside the timed region, so the numbers
cover the two projections and nothing else.

--ep simulates one rank of an expert-parallel layer: --experts TOTAL is the
global count, this process holds TOTAL/EP experts, and tokens are routed over
all TOTAL. moe2 then does not reduce its rows. It delivers them to a combine
window through `EpCombineScatter`, as the EP combine does. The window here is
a local buffer with the row layout of the symmetric window (EP regions of
`ceil(batch / EP) * TOPK` rows). --ep-scatter selects how the rows get there:
`fused` stores them from the GEMM epilogue, and `standalone` runs the separate
`_scatter_grouped` kernel after the GEMM.

moe_gemm_a8w4 defaults to the gluon kernels on gfx1250 and the triton kernel
everywhere else; --backend pins one instead (gluon needs gfx1250). Under gluon
the variant follows routing's block_m *and* the projection's K -- persistent
decode for block_m == 16 with K <= 768, plain decode for the rest of
block_m == 16, prefill otherwise -- so the two projections can land on different
kernels and the `kernel` column is per layer. --preshuffle enables the
gluon-only gfx1250 WMMA weight preshuffle.
"""

import argparse
import csv
import functools
import inspect
from itertools import chain
from pathlib import Path

import torch

from aiter.ops.shuffle import shuffle_weight_gfx1250
from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
from aiter.ops.triton.moe.moe_routing.routing import (
    _USE_HERD,
    EpScatterGeometry,
    routing,
)
from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp, downcast_to_static_fp8
from aiter.ops.triton.moe.reduce import EpCombineScatter
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.shuffle import shuffle_scale_moe
from op_tests.op_benchmarks.triton.bench_moe_gemm_a4w4 import ep_routing
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)

# measurable layers, in report order; see the module docstring
LAYERS = ("moe1", "moe2", "total")
# activation formats --act-dtype accepts; the weights are always mxfp4
ACT_DTYPES = ("fp8", "mx8")
# how moe2 delivers its rows under --ep; see the module docstring
EP_SCATTER_MODES = ("fused", "standalone")


def compute_roofline(
    *args, bench_fn, intensity_proxy_name, intensity_proxy_values, out_path, **kwargs
):
    # validate input args
    if not isinstance(intensity_proxy_name, str):
        raise TypeError(
            "intensity_proxy must be a string naming a parameter in target_fn"
        )
    # determine position of intensity_proxy in target_fn signature
    sig = inspect.signature(bench_fn)
    params = list(sig.parameters.values())
    if intensity_proxy_name not in sig.parameters:
        raise ValueError(
            f"Parameter '{intensity_proxy_name}' not found in {bench_fn.__name__} signature"
        )
    pos_index = [p.name for p in params].index(intensity_proxy_name)

    # wrapper to inject intensity proxy into target_fn and call it
    def inject_proxy_and_call(val, args, kwargs):
        args_list = list(args)
        args_list.insert(pos_index, val)
        return bench_fn(*args_list, **kwargs)

    # collect performance data
    perfs = []
    print("=========================================")
    print(f"{out_path}...")
    print("=========================================")

    for val in intensity_proxy_values:
        perf = inject_proxy_and_call(val, args, kwargs)
        perfs.append((val, perf))

        # one line per value, one "<layer> <us> <TFLOP/s> <TB/s> [<kernel>]"
        # group per measurement -- the same numbers the CSV carries per row.
        # The kernel sits in the group because moe1 and moe2 can dispatch to
        # different variants of the same op (see the module docstring).
        groups = " | ".join(
            f"{name} {lp['latency_ms'] * 1e3:.2f}us "
            f"{lp['flops'] / lp['latency_ms'] * 1e-9:#.4g} TF/s "
            f"{lp['bytes'] / lp['latency_ms'] * 1e-9:#.4g} TB/s "
            f"[{lp['kernel']}]"
            for name, lp in perf["layers"].items()
        )
        print(
            f"{intensity_proxy_name}: {val:5d} | {groups} | "
            f"block_m={perf['block_m']} routed_experts={perf['routed_experts']}"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # long format: one row per (value, layer), so a sweep stays easy to group
    fieldnames = [
        intensity_proxy_name,  # e.g. "batch"
        "layer",
        "latency_us",
        "tflops",
        "tbps",
        "flops",
        "bytes",
        "kernel",
        "block_m",
        "routed_experts",
    ]

    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for val, perf in perfs:
            for name, lp in perf["layers"].items():
                w.writerow(
                    {
                        intensity_proxy_name: val,
                        "layer": name,
                        "latency_us": lp["latency_ms"] * 1e3,
                        "tflops": lp["flops"] / lp["latency_ms"] * 1e-9,
                        "tbps": lp["bytes"] / lp["latency_ms"] * 1e-9,
                        "flops": lp["flops"],
                        "bytes": lp["bytes"],
                        "kernel": lp["kernel"],
                        "block_m": perf["block_m"],
                        "routed_experts": perf["routed_experts"],
                    }
                )


def check_and_shuffle_scales(scale, N, K):
    """Arch-agnostic: shuffle_scale_moe picks the gfx950/gfx1250 layout and
    returns its SWIZZLE_MX_SCALE label (None, unshuffled, on other archs)."""
    if N % 32 == 0 and K % (32 * 8) == 0:
        return shuffle_scale_moe(
            scale,
            arch=get_arch(),
            preshuffle_factor=32,
            scale_kwidth=8,
            return_layout=True,
        )
    else:
        return scale, None


def preshuffle_weight(w):
    """gfx1250 WMMA weight preshuffle.

    `w` is the mxfp4 weight [E, K // 2, N]; the result is the TDM view
    [E, (K // 2) * 16, N // 16] the gluon kernel reads with PRESHUFFLED=True.
    shuffle_weight_gfx1250() asserts K // 2 % 32 and N % 16.
    """
    return shuffle_weight_gfx1250(w)


def fp8_dtype():
    """e4m3, in the flavour this arch's kernels take."""
    return torch.float8_e4m3fn if get_arch() != "gfx942" else torch.float8_e4m3fnuz


def static_scale_of(x):
    """Per-tensor fp8 scale, as in test_moe_gemm_a8w4.py: `x / scale` fits e4m3
    and the kernel multiplies `scale` back into the accumulator."""
    return x.abs().max().float() / 448.0


def quantize(x, dtype):
    """bf16 / mxfp8 / mxfp4 tensors.

    Static-scale fp8 activations do not come through here: they need
    downcast_to_static_fp8() plus the scale the kernel multiplies back into the
    accumulator, so the setup below quantizes them inline.
    """
    if dtype == "bf16":
        x = x.to(torch.bfloat16).transpose(-1, -2).contiguous().transpose(-1, -2)
        return x, None
    elif dtype == "mx8":
        x, scale = downcast_to_mxfp(x, fp8_dtype(), axis=1)
        return x, scale
    else:
        assert dtype == "mx4", f"{dtype=}"
        x, scale = downcast_to_mxfp(x.to(torch.bfloat16), torch.uint8, axis=1)
        return x, scale


def pin_routed_experts(logits, n_routed, n_expts_act):
    """Route to exactly `n_routed` experts -- a pin, not a cap.

    Masking the logits down to a random pool of `n_routed` experts only bounds
    the routed count from above: nothing makes top-k cover the pool, so a small
    batch lands on fewer and the count drifts with the batch size. Choose each
    token's expert set directly instead.

    Every row is rewritten to hold exactly `n_expts_act` finite logits -- the
    token's chosen experts, at their original values, so the gate softmax is
    over real scores -- and -inf everywhere else, the same sentinel `_topk`
    uses for its own out-of-range lanes. Top-k then has no choice but to return
    that set. Each pool expert is claimed by at least one token and the leftover
    slots are filled uniformly at random from the pool, which is the same
    distribution top-k over random logits was already drawing. A histogram with
    zeros in it is the normal case, so hist / block_pid_map stay consistent.

    `batch * n_expts_act` routed rows cannot reach more experts than there are
    rows, so the pool shrinks to fit a tiny batch; the returned count is what
    was actually pinned.
    """
    n_tokens, n_expts_tot = logits.shape
    dev = logits.device
    n_pinned = min(n_routed, n_tokens * n_expts_act)
    pool = torch.randperm(n_expts_tot, device=dev)[:n_pinned]

    slot = torch.arange(n_pinned, device=dev)
    score = torch.rand((n_tokens, n_pinned), dtype=torch.float32, device=dev)
    score[slot % n_tokens, slot] += 1.0
    keep = pool[score.topk(n_expts_act, dim=-1).indices]

    masked = torch.full_like(logits, float("-inf"))
    masked.scatter_(1, keep, logits.gather(1, keep))
    return masked, n_pinned


def backend_name(backend=None):
    """Backend moe_gemm_a8w4 runs, resolving None the way the op does."""
    if backend is not None:
        return backend
    return "gluon" if get_arch() == "gfx1250" else "triton"


def kernel_variant(block_m, K, backend=None):
    """Compiled kernel moe_gemm_a8w4 dispatches to for a K-deep projection.

    Within gluon, get_kernel_config_gluon() turns on the persistent decode
    variant for shallow K, so moe1 and moe2 can differ.
    """
    if backend_name(backend) != "gluon":
        return "_moe_gemm_a8w4"
    if block_m != 16:
        return "_moe_gemm_a8w4_prefill"
    return "_moe_gemm_a8w4_decode_persistent" if K <= 768 else "_moe_gemm_a8w4_decode"


_POOL_FIELDS = [
    "x1",
    "w1",
    "x1_scales",
    "w1_scales",
    "x1_static_scale",
    "quant_static_scale1",
    "b1",
    "rdata",
    "gather_indx",
    "swizzle_mx_scale1",
    "x2",
    "w2",
    "x2_scales",
    "w2_scales",
    "x2_static_scale",
    "b2",
    "scatter_indx",
    "gate_valid",
    "ep_scatter",
    "swizzle_mx_scale2",
    "y1_bytes",
]


def _generate_pool_inputs(
    batch,
    dim1,
    dim2,
    n_expts_tot,
    n_expts_act,
    x_dtype,
    w_dtype,
    TP,
    preshuffle,
    bias,
    backend,
    routed_experts,
    static_fp8,
    out_dtype1,
    alpha,
    limit,
    swiglu_add_residual,
    ep,
    ep_scatter_mode,
    unpadded_shape,
):
    """One full weight-init draw: weights, routing, and the layer-1 swiglu
    output layer 2 reads. Regenerated per pool entry, so replaying through the
    pool rotates through distinct weight/routing draws instead of keeping one
    draw's tensors cache-resident -- the role `num_weight_inits` used to play
    via a Python averaging loop.
    """
    rank = 0
    dev = f"cuda:{rank}"
    # under --ep this rank holds one shard of the experts
    n_expts_local = n_expts_tot // ep

    # -- init data --
    # weights
    wg = torch.randn((dim1, n_expts_tot), dtype=torch.float32, device=dev)
    w1 = torch.randn((n_expts_local, dim1, dim2 // TP), dtype=torch.float32, device=dev)
    w2 = torch.randn(
        (n_expts_local, dim2 // TP // 2, dim1), dtype=torch.float32, device=dev
    )
    # biases
    bg = torch.randn((n_expts_tot,), dtype=torch.float32, device=dev)
    if bias:
        b1 = torch.randn((n_expts_local, dim2 // TP), dtype=torch.float32, device=dev)
        b2 = torch.randn((n_expts_local, dim1), dtype=torch.float32, device=dev)
    else:
        b1 = b2 = None

    # A padded layer has zeros past the sizes of the model.
    udim1, udim2 = unpadded_shape or (dim1, dim2)
    w1[:, udim1:] = 0
    w1[:, :, udim2 // TP :] = 0
    w2[:, udim2 // TP // 2 :] = 0
    w2[:, :, udim1:] = 0
    if bias:
        b1[:, udim2 // TP :] = 0
        b2[:, udim1:] = 0

    # -- numerics --
    wg, _ = quantize(wg, "bf16")
    w1, w1_scales = quantize(w1, w_dtype)
    w2, w2_scales = quantize(w2, w_dtype)
    w1_scales, swizzle_mx_scale1 = check_and_shuffle_scales(w1_scales, dim2 // TP, dim1)
    w2_scales, swizzle_mx_scale2 = check_and_shuffle_scales(
        w2_scales, dim1, dim2 // TP // 2
    )
    if preshuffle:
        w1 = preshuffle_weight(w1)
        w2 = preshuffle_weight(w2)

    # -- routing + layer-1 activations --
    x = torch.randn((batch, dim1), dtype=torch.bfloat16, device=dev)
    x[:, udim1:] = 0
    # A kernel module load with the weight setup still in flight can wait
    # without end on gfx1250, so finish that work first.
    torch.cuda.synchronize(dev)
    logits = gemm_a16w16(x, wg.T, bg)
    if routed_experts is not None:
        logits, _ = pin_routed_experts(logits, routed_experts, n_expts_act)
    gate_valid = None
    ep_scatter = None
    if ep == 1:
        rdata, gather_indx, scatter_indx = routing(logits, n_expts_act)
    else:
        # The window has one region of peer_rows rows for each rank, as the
        # symmetric combine window does.
        max_tokens_per_rank = -(-batch // ep)
        peer_rows = max_tokens_per_rank * n_expts_act
        geometry = EpScatterGeometry(
            src_token_map=torch.arange(batch, dtype=torch.int32, device=dev),
            max_tokens_per_rank=max_tokens_per_rank,
            peer_rows=peer_rows,
        )
        rdata, gather_indx, scatter_indx, gate_valid, dst_row = ep_routing(
            logits, n_expts_act, n_expts_local, rank=rank, ep_scatter_geometry=geometry
        )
        window = torch.zeros((ep * peer_rows, dim1), dtype=torch.bfloat16, device=dev)
        ep_scatter = EpCombineScatter(
            out=window, dst_row=dst_row, fused=ep_scatter_mode == "fused"
        )

    if static_fp8:
        x1_scales = None
        x1_static_scale = static_scale_of(x)
        x1 = downcast_to_static_fp8(x, x1_static_scale)
    else:
        x1_static_scale = None
        x1, x1_scales = quantize(x, x_dtype)

    def gemm1(out_dtype, quant_static_scale):
        return moe_gemm_a8w4(
            x1,
            w1,
            x1_scales,
            w1_scales,
            x1_static_scale,
            quant_static_scale,
            b1,
            routing_data=rdata,
            gather_indx=gather_indx,
            swizzle_mx_scale=swizzle_mx_scale1,
            out_dtype=out_dtype,
            apply_swiglu=True,
            alpha=alpha,
            limit=limit,
            swiglu_add_residual=swiglu_add_residual,
            preshuffled=preshuffle,
            backend=backend,
        )

    if static_fp8:
        # Layer 1 quantizes its own swiglu output in the epilogue, so layer 2
        # reads fp8 with no quant kernel in between -- but the scale has to be
        # known up front. Calibrate it from one untimed bf16 call so the
        # hand-off lands in e4m3 range instead of saturating.
        y1_bf16 = gemm1(torch.bfloat16, None)
        x2_static_scale = static_scale_of(y1_bf16)
        del y1_bf16
        quant_static_scale1 = x2_static_scale
    else:
        x2_static_scale = None
        quant_static_scale1 = None

    # layer 2 reads layer 1's swiglu output; get it (and, for mxfp8, its
    # scales) once here, outside the timed region. This doubles as the
    # compile warmup.
    y1 = gemm1(out_dtype1, quant_static_scale1)
    y1_bytes = y1.numel() * y1.element_size()
    if static_fp8:
        # already e4m3, quantized by layer 1 with x2_static_scale
        x2, x2_scales = y1, None
    else:
        x2, x2_scales = quantize(y1, x_dtype)
        del y1

    return (
        x1,
        w1,
        x1_scales,
        w1_scales,
        x1_static_scale,
        quant_static_scale1,
        b1,
        rdata,
        gather_indx,
        swizzle_mx_scale1,
        x2,
        w2,
        x2_scales,
        w2_scales,
        x2_static_scale,
        b2,
        scatter_indx,
        gate_valid,
        ep_scatter,
        swizzle_mx_scale2,
        y1_bytes,
    )


def _layer1_fn(
    out_dtype1,
    alpha,
    limit,
    swiglu_add_residual,
    preshuffle,
    backend,
    unpadded_N,
    unpadded_K,
):
    def _fn(
        x1,
        w1,
        x1_scales,
        w1_scales,
        x1_static_scale,
        quant_static_scale1,
        b1,
        rdata,
        gather_indx,
        swizzle_mx_scale1,
        **_,
    ):
        return moe_gemm_a8w4(
            x1,
            w1,
            x1_scales,
            w1_scales,
            x1_static_scale,
            quant_static_scale1,
            b1,
            routing_data=rdata,
            gather_indx=gather_indx,
            swizzle_mx_scale=swizzle_mx_scale1,
            out_dtype=out_dtype1,
            apply_swiglu=True,
            alpha=alpha,
            limit=limit,
            swiglu_add_residual=swiglu_add_residual,
            preshuffled=preshuffle,
            backend=backend,
            unpadded_N=unpadded_N,
            unpadded_K=unpadded_K,
        )

    return _fn


def _layer2_fn(preshuffle, backend, unpadded_N, unpadded_K, gammas):
    def _fn(
        x2,
        w2,
        x2_scales,
        w2_scales,
        x2_static_scale,
        b2,
        rdata,
        scatter_indx,
        gate_valid,
        ep_scatter,
        swizzle_mx_scale2,
        **_,
    ):
        return moe_gemm_a8w4(
            x2,
            w2,
            x2_scales,
            w2_scales,
            x2_static_scale,
            None,
            b2,
            routing_data=rdata,
            scatter_indx=scatter_indx,
            swizzle_mx_scale=swizzle_mx_scale2,
            preshuffled=preshuffle,
            backend=backend,
            # under --ep the other ranks own most gate slots
            gate_valid=gate_valid,
            ep_scatter=ep_scatter,
            gammas=rdata.gate_scal if gammas else None,
            unpadded_N=unpadded_N,
            unpadded_K=unpadded_K,
        )

    return _fn


def _both_fn(layer1_fn, layer2_fn):
    def _fn(**kwargs):
        layer1_fn(**kwargs)
        layer2_fn(**kwargs)

    return _fn


def bench_mlp(
    bencher,
    batch,
    dim1,
    dim2,
    n_expts_tot,
    n_expts_act,
    x_dtype,
    w_dtype,
    TP,
    preshuffle,
    bias,
    activation,
    backend,
    routed_experts,
    layers=LAYERS,
    num_weight_inits=1,
    ep=1,
    ep_scatter_mode="fused",
    unpadded_shape=None,
    gammas=False,
):
    assert dim2 % TP == 0, f"{dim2=}, {TP=}, dim2 must be divisible by TP"
    assert ep >= 1, f"--ep must be positive, got {ep}"
    assert (
        n_expts_tot % ep == 0
    ), f"--experts TOTAL ({n_expts_tot}) must be a multiple of --ep ({ep})"
    assert ep_scatter_mode in EP_SCATTER_MODES, f"unknown {ep_scatter_mode=}"
    assert (
        ep == 1 or routed_experts is None
    ), "--routed-experts pins the global expert set; it is not supported with --ep"
    n_expts_local = n_expts_tot // ep
    # Same routing in each run, so that runs of two revisions compare.
    torch.manual_seed(0)
    assert x_dtype in ACT_DTYPES, f"{x_dtype=} must be one of {ACT_DTYPES}"
    assert w_dtype == "mx4", f"a8w4 weights are mxfp4 (E2M1), got {w_dtype}"
    if preshuffle:
        assert (
            get_arch() == "gfx1250"
        ), f"--preshuffle needs the gfx1250 gluon kernel, got {get_arch()}"
        assert (
            backend_name(backend) == "gluon"
        ), "--preshuffle needs the gluon kernel, which --backend triton excludes"
    if routed_experts is not None:
        # every token needs n_expts_act distinct experts, so the pool can't be smaller
        assert n_expts_act <= routed_experts <= n_expts_tot, (
            f"--routed-experts must be between top-k ({n_expts_act}) and the total "
            f"expert count ({n_expts_tot}), got {routed_experts}"
        )
        # HERD routes top-(k+1) then drops the least batch-popular expert, which
        # shrinks the routed set out from under the pin.
        assert not _USE_HERD, (
            "--routed-experts pins the routed expert set, which HERD routing "
            "undoes; unset AITER_TRITON_USE_HERD"
        )
    if unpadded_shape is not None:
        udim1, udim2 = unpadded_shape
        assert (
            udim1 <= dim1 and udim2 <= dim2
        ), f"--unpadded-shape {unpadded_shape} exceeds --shape ({dim1}, {dim2})"
        assert udim2 % (2 * TP) == 0, f"{udim2=} must be divisible by 2 * {TP=}"
    assert layers, "at least one layer must be selected"
    assert set(layers) <= set(LAYERS), f"unknown layer(s) in {layers=}"

    if activation == "silu":
        alpha, limit, swiglu_add_residual = 1.0, None, False
    else:
        alpha, limit, swiglu_add_residual = 1.7, 7.0, True

    static_fp8 = x_dtype == "fp8"
    out_dtype1 = fp8_dtype() if static_fp8 else torch.bfloat16

    _p_gen = functools.partial(
        _generate_pool_inputs,
        batch,
        dim1,
        dim2,
        n_expts_tot,
        n_expts_act,
        x_dtype,
        w_dtype,
        TP,
        preshuffle,
        bias,
        backend,
        routed_experts,
        static_fp8,
        out_dtype1,
        alpha,
        limit,
        swiglu_add_residual,
        ep,
        ep_scatter_mode,
        unpadded_shape,
    )

    rot_bufs = bencher.build_pool(
        [_p_gen],
        [_POOL_FIELDS],
    )

    # (N, K) of each projection without padding; None keeps the op's defaults
    n1 = k1 = n2 = k2 = None
    if unpadded_shape is not None:
        n1, k1 = udim2 // TP, udim1
        n2, k2 = udim1, udim2 // TP // 2
    layer1_fn = _layer1_fn(
        out_dtype1, alpha, limit, swiglu_add_residual, preshuffle, backend, n1, k1
    )
    layer2_fn = _layer2_fn(preshuffle, backend, n2, k2, gammas)
    both_fn = _both_fn(layer1_fn, layer2_fn)

    # -- analytic FLOPs / bytes, matching the proton metadata the kernel itself
    # reports: 2*M*N*K per GEMM, and activations + routed-expert weights +
    # matmul output for traffic. mx scales (~1/16 of the weight bytes, and of
    # the activation bytes under --act-dtype mx8) and the moe2 scatter
    # reduction are not counted; the reduction's runtime is inside
    # moe_gemm_a8w4 and so is inside the measurement. Taken from entry 0: the
    # shapes are identical across entries even though the routed count can
    # drift slightly with the random draw.
    sample = rot_bufs[0]
    # Rows this rank computes: batch * n_expts_act at --ep 1. Under --ep the
    # slots of the other ranks get no tile.
    n_tokens = int(sample["rdata"].expt_data.hist.sum())
    routed = int((sample["rdata"].expt_data.hist > 0).sum())  # experts w/ >= 1 token

    def w_bytes(w):
        return (w.numel() * w.element_size() // n_expts_local) * routed

    def w_scale_bytes(w):
        return (w.numel() * w.element_size() * 2 // 32 // n_expts_local) * routed

    x1, w1, x2, w2 = sample["x1"], sample["w1"], sample["x2"], sample["w2"]
    # count the sizes of the model, not the padding that the op may compute
    n, k = dim2 // TP, dim1
    if unpadded_shape is not None:
        n, k = n1, k1
    w_used = (n * k) / ((dim2 // TP) * dim1)  # share of each weight it reads
    moe1_flops = 2 * n_tokens * n * k
    moe1_bytes = (
        x1.numel() * x1.element_size()
        + w_bytes(w1) * w_used
        + w_scale_bytes(w1)
        + sample["y1_bytes"]
    )
    if not static_fp8:
        moe1_bytes += x1.numel() // 32
    if bias:
        b1 = sample["b1"]
        moe1_bytes += (b1.numel() * b1.element_size() // n_expts_local) * routed
    moe2_flops = 2 * n_tokens * k * (n // 2)
    # y2 is the scatter-compressed [batch, dim1] result; the GEMM writes the
    # uncompressed [n_tokens, dim1] rows the reduction then combines. Computed
    # once here (outside the timed region) purely for its dtype/element size.
    y2 = layer2_fn(**sample)
    moe2_bytes = (
        x2.numel() * x2.element_size()
        + w_bytes(w2) * w_used
        + w_scale_bytes(w2)
        + n_tokens * dim1 * y2.element_size()
    )
    if not static_fp8:
        moe2_bytes += x2.numel() // 32
    if bias:
        b2 = sample["b2"]
        moe2_bytes += (b2.numel() * b2.element_size() // n_expts_local) * routed

    # the two projections have the same block_m but different K, so they can
    # land on different gluon variants
    kernel1 = kernel_variant(sample["rdata"].block_m, dim1, backend)
    kernel2 = kernel_variant(sample["rdata"].block_m, dim2 // TP // 2, backend)
    kernels = {
        "moe1": kernel1,
        "moe2": kernel2,
        "total": kernel1 if kernel1 == kernel2 else f"{kernel1}+{kernel2}",
    }

    # -- benchmark: each projection on its own, then the pair back to back,
    # keeping only what `layers` asked for (in LAYERS order, not argv order).
    # `total` is NOT moe1 + moe2 -- an isolated projection replays one kernel
    # over and over, so its weights stay hotter than they are in the real layer.
    to_bench = {
        "moe1": (layer1_fn, moe1_flops, moe1_bytes),
        "moe2": (layer2_fn, moe2_flops, moe2_bytes),
        "total": (both_fn, moe1_flops + moe2_flops, moe1_bytes + moe2_bytes),
    }
    measured = {
        name: {
            "latency_ms": bencher.bench(f),
            "flops": flops,
            "bytes": byts,
            "kernel": kernels[name],
        }
        for name, (f, flops, byts) in to_bench.items()
        if name in layers
    }

    return {
        "layers": measured,
        "block_m": sample["rdata"].block_m,
        "routed_experts": routed,
    }


def roofline_mlp(
    bencher,
    batch_sizes,
    dim1,
    dim2,
    n_expts_tot,
    n_expts_act,
    x_dtype,
    w_dtype,
    TP,
    preshuffle,
    bias,
    activation,
    backend,
    routed_experts,
    layers=LAYERS,
    num_weight_inits=1,
    ep=1,
    ep_scatter_mode="fused",
    unpadded_shape=None,
    gammas=False,
    name="",
):
    # Put all outputs under logs/<name>/ and write a CSV file (not a directory-as-stem).
    out_dir = Path("logs") / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Every knob that changes what is measured goes in the filename, so sweeps
    # over different shapes/dtypes land side by side instead of overwriting.
    stem = (
        f"{x_dtype}x-{w_dtype}w-TP{TP}-dim1={dim1}-dim2={dim2}"
        f"-E={n_expts_tot}-topk={n_expts_act}"
    )
    if unpadded_shape is not None:
        stem += f"-unpadded={unpadded_shape[0]}x{unpadded_shape[1]}"
    if gammas:
        stem += "-gammas"
    if routed_experts is not None:
        stem += f"-routed={routed_experts}"
    if ep > 1:
        stem += f"-ep={ep}-{ep_scatter_mode}"
    stem += f"-{backend_name(backend)}"
    if preshuffle:
        stem += "-preshuffled"
    if tuple(layers) != LAYERS:
        # a partial run holds a subset of the rows, so give it its own file
        stem += "-layers=" + "+".join(layers)
    out_csv = out_dir / f"{stem}.csv"

    compute_roofline(
        bencher,
        dim1,
        dim2,
        n_expts_tot,
        n_expts_act,
        x_dtype,
        w_dtype,
        TP,
        preshuffle,
        bias,
        activation,
        backend,
        routed_experts,  # fixed args
        layers,
        num_weight_inits,
        ep,
        ep_scatter_mode,
        unpadded_shape,
        gammas,
        bench_fn=bench_mlp,  # function to benchmark
        intensity_proxy_name="batch",  # intensity proxy name
        intensity_proxy_values=batch_sizes,  # intensity proxy values to sweep
        out_path=out_csv,  # output path
    )


def parse_args(args: list[str] | None = None):
    parser = get_parser(kernel_name="MoE")

    parser.add_argument(
        "--M",
        type=int,
        nargs="+",
        default=[1],
        help="MoE batch sizes M (one or more integers). "
        "If not set, a predermined list of values will be used.",
    )
    parser.add_argument(
        "--shape",
        type=int,
        nargs=2,
        default=(4096, 14336),
        metavar=("DIM1", "DIM2"),
        help="The two MLP feature dimensions. DIM1 is the model (hidden) dim, "
        "i.e. the width of a token vector going into and coming out of the "
        "layer. DIM2 is the gated up-projection width -- twice the FFN "
        "intermediate size, since swiglu halves it. Together they fix both "
        "GEMMs: moe1 is N=DIM2/TP, K=DIM1, and moe2 is N=DIM1, K=DIM2/TP/2.",
    )
    parser.add_argument(
        "--unpadded-shape",
        type=int,
        nargs=2,
        default=None,
        metavar=("DIM1", "DIM2"),
        help="The sizes of the model when --shape is padded. The op gets them "
        "as unpadded_N and unpadded_K.",
    )
    parser.add_argument(
        "--gammas",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Multiply each moe2 row by its router weight (default: False).",
    )
    parser.add_argument(
        "--experts",
        type=int,
        nargs=2,
        default=(8, 2),
        metavar=("TOTAL", "TOPK"),
        help="TOTAL is how many experts the layer holds; TOPK is how many of "
        "them each token is routed to. TOTAL sets the weight tensors' expert "
        "dim, TOPK multiplies the row count each GEMM sees (batch * TOPK "
        "routed rows). Use --routed-experts to pin how many of the TOTAL "
        "actually receive tokens.",
    )
    parser.add_argument(
        "--act-dtype",
        choices=list(ACT_DTYPES),
        default="fp8",
        help="Activation format: fp8 (e4m3 with one static scale per tensor, "
        "layer 1 emitting layer 2's input directly) or mx8 (mxfp8, one ue8m0 "
        "scale per 32 values along K). Weights are mxfp4 either way. "
        "Default: fp8.",
    )
    parser.add_argument(
        "--preshuffle",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Preshuffle the mxfp4 weights for the gfx1250 gluon kernel (default: False).",
    )
    parser.add_argument(
        "--bias",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add bias to result of MOE gemm (default: False).",
    )
    parser.add_argument(
        "--activation",
        choices=["silu", "swiglu"],
        default="silu",
        help="Activation function applied to MOE layer 1 (default: silu).",
    )
    parser.add_argument(
        "--routed-experts",
        type=int,
        default=None,
        help="Pin the number of experts that receive tokens, fixing the "
        "routed_experts column (and so the weight bytes read) across the batch "
        "sweep. Not to be confused with the second value of --experts, which is "
        "top-k per token. batch * top-k routed rows cannot reach more experts "
        "than there are rows, so a batch that small pins fewer. Default: unset, "
        "i.e. random routing over all experts.",
    )
    parser.add_argument(
        "--ep",
        type=int,
        default=1,
        help="Expert-parallel world size to simulate. --experts TOTAL is then "
        "the global count and this process benches one rank with TOTAL/EP "
        "experts. Tokens are routed over all TOTAL, and moe2 delivers its "
        "un-reduced rows to a local combine window. Default 1 (no sharding).",
    )
    parser.add_argument(
        "--ep-scatter",
        choices=list(EP_SCATTER_MODES),
        default="fused",
        help="With --ep > 1, how moe2 delivers its rows: fused (from the GEMM "
        "epilogue) or standalone (the separate scatter kernel). Default: fused.",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        choices=LAYERS,
        default=list(LAYERS),
        help="Which layers to measure: moe1 (up projection), moe2 (down "
        "projection), total (both back to back). E.g. '--layers moe1 moe2' to "
        "skip the back-to-back run, or '--layers moe1' for one projection "
        "alone. Default: all three.",
    )
    parser.add_argument(
        "--num-weight-inits",
        type=int,
        default=1,
        help="Number of different weight initializations to run for more stable results (default: 1). "
        "Use higher values (e.g., 10) for more stable benchmarks.",
    )
    args = parser.parse_args(args=args)
    return args


def main(args: list[str] | None = None) -> None:
    parsed_args = parse_args(args=args)

    dim1, dim2 = parsed_args.shape
    total_experts, active_experts = parsed_args.experts
    if parsed_args.M is None:
        batch_ranges_moe = [
            (1, 2, 1),
            (2, 5, 2),
            (8, 18, 8),
            (32, 65, 32),
            (128, 257, 128),
            (1024, 1200, 200),
            (4096, 8200, 4096),
        ]
        batch_sizes_moe = list(chain(*[range(*r) for r in batch_ranges_moe]))
    else:
        batch_sizes_moe = parsed_args.M
    quantized_dtypes = [parsed_args.act_dtype, "mx4"]
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(parsed_args), **get_do_bench_graph_kwargs(parsed_args)}
    )

    roofline_mlp(
        bencher,
        batch_sizes_moe,
        dim1,
        dim2,
        total_experts,
        active_experts,
        quantized_dtypes[0],
        quantized_dtypes[1],
        TP=1,
        preshuffle=parsed_args.preshuffle,
        bias=parsed_args.bias,
        activation=parsed_args.activation,
        backend=parsed_args.backend,
        routed_experts=parsed_args.routed_experts,
        # dedupe, keeping the canonical report order rather than argv order
        layers=tuple(n for n in LAYERS if n in parsed_args.layers),
        num_weight_inits=parsed_args.num_weight_inits,
        ep=parsed_args.ep,
        ep_scatter_mode=parsed_args.ep_scatter,
        unpadded_shape=parsed_args.unpadded_shape,
        gammas=parsed_args.gammas,
        name="moe_gemm_a8w4",
    )


if __name__ == "__main__":
    main()
