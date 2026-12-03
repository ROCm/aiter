# adapted from triton_kernels package
# original code https://github.com/triton-lang/triton/blob/main/python/triton_kernels/triton_kernels/matmul_ogs.py

import itertools

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import (
    _moe_gemm_a8w4_decode as _moe_gemm_a8w4_decode_gluon,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import (
    _moe_gemm_a8w4_decode_persistent as _moe_gemm_a8w4_decode_persistent_gluon,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import (
    _moe_gemm_a8w4_prefill as _moe_gemm_a8w4_prefill_gluon,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import (
    _moe_gemm_a8w4_prefill_omar as _moe_gemm_a8w4_prefill_omar_gluon,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import (
    _moe_gemm_a8w4_prefill_omar_persistent as _moe_gemm_a8w4_prefill_persistent_gluon,
)
from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import (
    get_moe_a8w4_layouts,
)
from aiter.ops.triton._triton_kernels.moe.moe_op_gemm_a8w4 import (
    _moe_gemm_a8w4 as _moe_gemm_a8w4_triton,
)
from aiter.ops.triton.moe.moe_routing.routing import RoutingData
from aiter.ops.triton.moe.reduce import (
    EpCombineScatter,
    reduce_grouped,
    scatter_grouped,
    validate_reduce_out,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.device_info import get_num_sms, get_num_xcds
from aiter.ops.triton.utils.gemm_config_utils import pick_gemm_num_stages
from aiter.ops.triton.utils.moe_config_utils import get_moe_dispatch


def can_overflow_int32(tensor: torch.Tensor):
    max_int32 = (1 << 31) - 1
    offset = 0
    for i in range(tensor.ndim):
        offset += (tensor.shape[i] - 1) * tensor.stride(i)
    return offset > max_int32


def should_upcast_indices(*args):
    return any(tensor is not None and can_overflow_int32(tensor) for tensor in args)


def allocate_output(
    M,
    N,
    out_dtype,
    reduction_n_matmul,
    reduction_n_reduction,
    routing_data,
    gather_indx,
    scatter_indx,
    block_m,
    split_k,
    device,
    y_out=None,
    skip_final=False,
    skip_matmul=False,
):
    # if the activations are gathered, then M is number of gather indices
    if gather_indx is not None:
        M = gather_indx.shape[0]
    # final output
    if routing_data.n_expts_act == 1 or scatter_indx is None:
        y_rows = M
    else:
        y_rows = (
            scatter_indx.shape[0] // routing_data.n_expts_act
        )  # compressed number of rows
    matmul_shape = (split_k, M, N // reduction_n_matmul)
    final_shape = (y_rows, N // reduction_n_matmul // reduction_n_reduction)
    if skip_matmul:
        # The epilogue scatters straight into a caller-owned window, so nothing
        # ever reads this buffer -- and at (M x hidden) bf16 it is tens of MB per
        # layer, allocated and dirtied for nothing.
        matmul_output = None
    else:
        matmul_output = torch.empty(matmul_shape, device=device, dtype=out_dtype)
    if skip_final:
        # The rows are delivered elsewhere (expert-parallel scatter), so a
        # reduced output would only be allocated to be thrown away -- and at
        # (tokens x hidden) bf16 that is tens of MB per layer.
        assert y_out is None, "y_out names a reduced output; skip_final has none"
        final_output = None
    elif scatter_indx is not None or split_k > 1:
        final_output = validate_reduce_out(y_out, final_shape, out_dtype, device)
    else:
        # No reduction runs: reduce_grouped early-returns the matmul buffer
        # itself (indx is None and split_k == 1), so a caller-provided buffer
        # would be silently dropped. Say so instead of writing nowhere.
        assert y_out is None, (
            "y_out was provided but this call has no grouped reduction "
            "(scatter_indx is None and split_k == 1), so nothing would write "
            "into it -- the result comes straight out of the matmul buffer."
        )
        final_output = None
    return matmul_output, final_output


def get_kernel_config_triton(m, n, k, routing_data, swizzle_mx_scale=None):
    block_m = routing_data.block_m
    group_m = 4
    num_xcds = get_num_xcds()
    xcd_swizzle = num_xcds
    w_cache_modifier = ".cg" if block_m <= 32 else None
    arch = get_arch()
    split_k = 1

    # Tuned dispatch: per-(block_m, N, K) winners from a sweep tuner.
    # Entries carry BLOCK_SIZE_N, BLOCK_SIZE_K, num_warps, num_stages, … but
    # omit BLOCK_SIZE_M because block_m is the dispatch key, not a tunable
    # (routing decides block_m for the layer).
    tuned = get_moe_dispatch("A8W4", arch, "triton").get(f"bm{block_m}_n{n}_k{k}")
    if tuned is not None:
        return {
            "block_m": block_m,
            "block_n": tuned["BLOCK_SIZE_N"],
            "block_k": tuned["BLOCK_SIZE_K"],
            "num_warps": tuned["num_warps"],
            "num_stages": tuned["num_stages"],
            "group_m": group_m,
            "xcd_swizzle": xcd_swizzle,
            "w_cache_modifier": w_cache_modifier,
            "split_k": split_k,
            "waves_per_eu": tuned.get("waves_per_eu", 0),
            "matrix_instr_nonkdim": tuned.get("matrix_instr_nonkdim", 16),
            "kpack": tuned.get("kpack", 1),
        }

    # Fallback for shapes not in the tuned dispatch JSON.
    # Look for a tuned entry with the same (N, K) but any block_m — the tile
    # geometry and num_stages from that entry are a better starting point than
    # a generic default, and avoid regressing to num_stages=1 on gfx950.
    # Under CDNA4 swizzle, skip BLOCK_K<256 entries since unswizzle can't compile them.
    dispatch = get_moe_dispatch("A8W4", arch, "triton")
    proxy = next(
        (
            v
            for bm in (16, 32, 64, 128)
            if (v := dispatch.get(f"bm{bm}_n{n}_k{k}")) is not None
            and (swizzle_mx_scale != "CDNA4_SCALE" or v.get("BLOCK_SIZE_K", 0) >= 256)
        ),
        None,
    )
    if proxy is not None:
        return {
            "block_m": block_m,
            "block_n": proxy["BLOCK_SIZE_N"],
            "block_k": proxy["BLOCK_SIZE_K"],
            "num_warps": proxy["num_warps"],
            "num_stages": proxy["num_stages"],
            "group_m": group_m,
            "xcd_swizzle": xcd_swizzle,
            "w_cache_modifier": w_cache_modifier,
            "split_k": split_k,
            "waves_per_eu": proxy.get("waves_per_eu", 0),
            "matrix_instr_nonkdim": proxy.get("matrix_instr_nonkdim", 16),
            "kpack": proxy.get("kpack", 1),
        }

    # Last-resort: original shape-based heuristic, gated to gfx942 which has no
    # tuned JSON. Other arches fall back to a conservative safe default.
    block_k = 256
    num_stages = 2

    if arch == "gfx942":
        if block_m == 16:
            block_n = 128
            num_warps = 4
            grid_m = routing_data.n_blocks(m, block_m)
            grid_n = triton.cdiv(n, block_n)
            grid = grid_m * grid_n * split_k
            while block_n >= 64 and grid < 256:
                block_n = block_n // 2
                grid_m = routing_data.n_blocks(m, block_m)
                grid_n = triton.cdiv(n, block_n)
                grid = grid_m * grid_n * split_k
        elif block_m == 32:
            if n <= 1024:
                block_n = 128
                num_warps = 4
            else:
                block_n = 256
                num_warps = 8
        else:
            block_n = 128
            num_warps = 4 if block_m == 128 else 8
    elif arch == "gfx950":
        if block_m == 16:
            block_n = 128
            num_warps = 4

            grid_m = routing_data.n_blocks(m, block_m)
            grid_n = triton.cdiv(n, block_n)
            grid = grid_m * grid_n * split_k
            # Floor at 64 (was 32): out_mx_quant=True with apply_swiglu requires
            # OUT_BLOCK_N = BLOCK_N // 2 >= 32. Loop boundary changed to keep
            # block_n >= 64 for both MX and non-MX paths.
            while block_n >= 128 and grid < get_num_sms():
                block_n = block_n // 2
                grid_m = routing_data.n_blocks(m, block_m)
                grid_n = triton.cdiv(n, block_n)
                grid = grid_m * grid_n * split_k

        elif block_m == 32:
            if n <= 1024:
                block_n = 128
                num_warps = 4
            elif n <= 4096:
                block_n = 256
                num_warps = 4
            else:
                block_n = 512
                num_warps = 4

        elif block_m == 64:
            # V4-Flash prefill-tuned (rocprof brute force v2): for block_m=64,
            # (bn=128, nw=4, ns=1) gives 2-4x speedup over the previous bn=512/nw=8
            # default on all four V4-Flash prefill shapes.
            block_n = 128
            num_warps = 4
            num_stages = 1

        else:
            # Cap by N: BN=512 wasted compute on small-N shapes (e.g. N=256
            # → 50% pad, grid_n=1). Tuned shapes bypass this via JSON.
            block_n = min(triton.next_power_of_2(n), 256)
            # routing caps block_m at 128; nw=4 wins ~2x at block_m=128 on gpt-oss
            # shapes (MI355X) but regresses ~7% at block_m=64, so 64 stays at 8.
            num_warps = 4 if block_m == 128 else 8

        # bits_a=8 (fp8), bits_b=4 (mxfp4). Picks ns=2 when the tile fits in LDS,
        # else falls back to ns=1. The previous hardcoded ns=1 silently regressed
        # gpt-oss W4A8 MoE shapes by 30-40% vs the JSON-tuned ns=2 winners; the
        # block_m==64 branch keeps its rocprof-tuned ns=1 override.
        if block_m != 64:
            num_stages = pick_gemm_num_stages(
                arch, block_m, block_n, block_k, 8, 4, use_async_padding=True
            )
    else:
        block_n = 128
        num_warps = 4

    return {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "group_m": group_m,
        "xcd_swizzle": xcd_swizzle,
        "w_cache_modifier": w_cache_modifier,
        "split_k": split_k,
        "waves_per_eu": 0,
        "matrix_instr_nonkdim": 16,
        "kpack": 1,
    }


def m2bucket(m):
    if m <= 8:
        return "tiny"
    if m <= 32:
        return "small"
    if m <= 128:
        return "medium"
    if m <= 256:
        return "medium2"
    if m <= 512:
        return "large"
    return "xlarge"


def get_gluon_a8w4_ctas_per_cga(m):
    num_ctas = 1
    if num_ctas == 1 or get_arch() not in ("gfx1250", "gfx1250-strict"):
        return [1, 1]
    # Decode: shard the cluster along N only.
    if m < 1024:
        return [1, 1]
    # Prefill: shard along both M and N.
    if num_ctas == 4:
        return [2, 2]
    if num_ctas == 8:
        return [2, 4]
    if num_ctas == 16:
        return [4, 4]
    return [1, num_ctas]


def _omar_tail_split(routing_data, block_m, tail_block_m):
    """Split the row-block list in two: blocks with more than block_m / 2 rows, and
    the other blocks cut again into blocks of tail_block_m rows. Cached on the
    routing data (the routing step should write these lists itself)."""
    cached = getattr(routing_data, "_omar_tail_split", None)
    if cached is not None and cached[0] == (block_m, tail_block_m):
        return cached[1], cached[2]
    pid_map = routing_data.expt_data.block_pid_map
    hist = routing_data.expt_data.hist
    pid_map = pid_map[pid_map >= 0]
    expt = pid_map & 0xFFFF
    blk = pid_map >> 16
    rows = (hist[expt.long()] - blk * block_m).clamp(max=block_m)
    is_tail = rows <= block_m // 2
    main_map = pid_map[~is_tail].contiguous()
    n_small = (rows[is_tail] + tail_block_m - 1) // tail_block_m
    t_expt = torch.repeat_interleave(expt[is_tail], n_small)
    t_blk = torch.repeat_interleave(blk[is_tail] * (block_m // tail_block_m), n_small)
    first = torch.repeat_interleave(torch.cumsum(n_small, 0) - n_small, n_small)
    t_blk = t_blk + torch.arange(t_blk.shape[0], device=t_blk.device) - first
    tail_map = ((t_blk << 16) | t_expt).to(torch.int32).contiguous()
    routing_data._omar_tail_split = ((block_m, tail_block_m), main_map, tail_map)
    return main_map, tail_map


# LDS of a compute unit on gfx1250, and the share left after layout padding and the
# small buffers (scales, indices).
_OMAR_LDS_BYTES = 327680
_OMAR_LDS_USABLE = 0.92


def _omar_auto_options(
    config,
    n_rows,
    K,
    n_expts,
    has_gather,
    has_x_scales,
    mx_situ,
    plain,
    N=0,
    resident_ok=False,
    out_bytes=2,
    n_blocks=0,
):
    """Options of the "omar" prefill kernel for one launch.

    The row-group K loop with the chunked epilogue serves 128-row tiles of the gathered
    MXFP8 + SiTU GEMM (GEMM1). It folds an expert's short last tile into the tile before
    it when the mean row count per expert is close above a multiple of the tile, which is
    where short last tiles are common. Other launches keep the split-K options only.
    """
    opts = {
        "split_k_pipeline": False,
        "direct_store": False,
        "x_scale_resident": 0,
        "unified_k_loop": False,
        "gather_idx_lds": False,
        "xg": 0,
        "loop_epilogue": False,
        "fold_tail": 0,
        "persist_n": False,
        "x_res": False,
        "y_split": False,
        "fold_res": 0,
        "lpt_order": False,
        "fuse_w_scales": False,
        "fold_tdm_x": False,
    }
    block_m, block_k = config["block_m"], config["block_k"]
    split_ok = (
        block_k % 256 == 0 and config["num_ctas"] == 1 and config["num_warps"] >= 2
    )
    if not split_ok:
        return opts
    opts["split_k_pipeline"] = True
    opts["direct_store"] = mx_situ and plain
    if has_x_scales and K % block_k == 0:
        opts["x_scale_resident"] = 1
    # Short K, several N tiles, rows read in place (GEMM2): one workgroup per row block
    # walks the N tiles with x resident in LDS, so x is read once and the next tile's
    # weights load during the epilogue. The output tile goes out in two halves when a
    # full-size store buffer does not fit next to x and the weight buffers.
    block_n = config["block_n"]
    k_tiles = K // block_k if block_k else 0
    if (
        resident_ok
        and not has_gather
        and not mx_situ
        and opts["x_scale_resident"] == 1
        and 2 <= k_tiles <= 4
        and N > block_n
        and config["num_buffers"] == 2
        and config["xcd_swizzle"] == 1
        # One workgroup per row block instead of one per (row block, N tile): with few
        # row blocks per compute unit that leaves compute units idle. n_blocks is an
        # upper bound, so also ask for enough rows to populate most experts
        # (measured: 606 blocks 12% slower, 817 blocks 2.5% faster, 888 blocks 7% faster).
        and n_blocks >= 3 * get_num_sms()
        and n_rows >= 2 * n_expts
    ):
        budget = _OMAR_LDS_BYTES * _OMAR_LDS_USABLE
        fixed = (
            k_tiles * block_m * block_k + config["num_buffers"] * block_n * block_k // 2
        )
        y_tile = block_m * block_n * out_bytes
        if fixed + y_tile <= budget or (
            block_m % 2 == 0 and fixed + y_tile // 2 <= budget
        ):
            # Both w halves and the w scales of a K tile in one fused TDM op.
            opts.update(
                unified_k_loop=True,
                persist_n=True,
                x_res=True,
                y_split=fixed + y_tile > budget,
                fuse_w_scales=config["num_warps"] >= 4,
            )
            # Experts a few rows past a multiple of block_m: fold those rows into the block before them.
            mean_rows = n_rows / max(n_expts, 1)
            spread = mean_rows**0.5
            over = mean_rows % block_m
            fold = 16
            pad_k = block_k + 16
            lds_fold = (
                k_tiles * (block_m + fold) * pad_k
                + config["num_buffers"]
                * (block_n * block_k // 2 + block_n * block_k // 32 + 256)
                + block_m // 2 * (block_n + 8) * out_bytes
                + k_tiles * (block_m + fold) * (block_k // 32) * 17 // 16
            )
            if (
                opts["y_split"]
                and block_m == 128
                and lds_fold <= _OMAR_LDS_BYTES
                and mean_rows > block_m - 2 * spread
                and (over < fold + spread or over > block_m - 2 * spread)
            ):
                opts.update(
                    xg=4,
                    fold_res=fold,
                    lpt_order=True,
                    fold_tdm_x=opts["fuse_w_scales"],
                )
            return opts
    row_groups = (
        block_m >= 128
        and block_m % 64 == 0
        and has_gather
        and mx_situ
        and plain
        and opts["x_scale_resident"] == 1
    )
    if not row_groups:
        return opts
    opts.update(unified_k_loop=True, gather_idx_lds=True, xg=4, loop_epilogue=True)
    # Rows per expert are spread about sqrt(mean) around the mean. A fold of block_m / 4
    # rows pays off when many experts land a few rows above a multiple of block_m.
    mean_rows = n_rows / max(n_expts, 1)
    spread = mean_rows**0.5
    over = mean_rows % block_m
    fold = block_m // 4
    if mean_rows > block_m - 2 * spread and (
        over < fold + spread or over > block_m - 2 * spread
    ):
        opts["fold_tail"] = fold
    return opts


def _omar_fold_map(routing_data, block_m, fold_tail):
    """Row-block list without the blocks that the block before them folds in: an
    expert's last block when it holds at most fold_tail rows and is not its first.
    Cached on the routing data (the routing step should write this list itself)."""
    cache = getattr(routing_data, "_omar_fold_maps", None)
    if cache is None:
        cache = {}
        routing_data._omar_fold_maps = cache
    if (block_m, fold_tail) in cache:
        return cache[(block_m, fold_tail)]
    pid_map = routing_data.expt_data.block_pid_map
    hist = routing_data.expt_data.hist
    pid_map = pid_map[pid_map >= 0]
    blk = pid_map >> 16
    rows = hist[(pid_map & 0xFFFF).long()] - blk * block_m
    folded = (blk > 0) & (rows <= fold_tail)
    fold_map = pid_map[~folded].contiguous()
    cache[(block_m, fold_tail)] = fold_map
    return fold_map


def _omar_end_split_map(
    routing_data, block_m, fold_res, lpt_order, grid_n, n_cu, parts
):
    """Row-block list (fold list, longest first if asked) whose last (n mod n_cu) blocks walk their
    N tiles as parts separate pieces, after the whole blocks: (pid_map, first | end << 8). Cached.
    """
    key = (block_m, fold_res, lpt_order, grid_n, n_cu, parts)
    cache = getattr(routing_data, "_omar_end_split_maps", None)
    if cache is None:
        cache = {}
        routing_data._omar_end_split_maps = cache
    if key in cache:
        return cache[key]
    blocks = _omar_fold_map(routing_data, block_m, fold_res)
    if lpt_order:
        blocks = _omar_lpt_map(routing_data, blocks, block_m, fold_res)
    s = blocks.shape[0] % n_cu
    whole, last = blocks[: blocks.shape[0] - s], blocks[blocks.shape[0] - s :]
    bounds = [grid_n * i // parts for i in range(parts + 1)]
    pid_map = torch.cat([whole] + [last] * parts).contiguous()
    ranges = torch.cat(
        [torch.full_like(whole, grid_n << 8)]
        + [
            torch.full_like(last, bounds[i] | (bounds[i + 1] << 8))
            for i in range(parts)
        ]
    ).contiguous()
    cache[key] = (pid_map, ranges)
    return pid_map, ranges


def _omar_lpt_map(routing_data, pid_map, block_m, fold):
    """pid_map reordered longest first: blocks that fold rows, full blocks, blocks of at most
    block_m / 2 rows (stable within each class). Cached on the routing data."""
    cached = getattr(routing_data, "_omar_lpt_map", None)
    if cached is not None and cached[0] == (block_m, fold, pid_map.data_ptr()):
        return cached[1]
    hist = routing_data.expt_data.hist
    rows = hist[(pid_map & 0xFFFF).long()] - (pid_map >> 16) * block_m
    cls = torch.where(rows > block_m, 0, torch.where(rows > block_m // 2, 1, 2))
    lpt = pid_map[torch.sort(cls, stable=True).indices].contiguous()
    routing_data._omar_lpt_map = ((block_m, fold, pid_map.data_ptr()), lpt)
    return lpt


def get_kernel_config_gluon(m, n, k, routing_data, out_mx_quant=False):
    ctas_per_cga = get_gluon_a8w4_ctas_per_cga(m)
    num_ctas = ctas_per_cga[0] * ctas_per_cga[1]
    block_m = routing_data.block_m
    num_xcds = 1
    w_cache_modifier = ".cg" if block_m <= 32 else None
    split_k = 1

    bucket = m2bucket(m)
    tuned = get_moe_dispatch("A8W4", get_arch(), "gluon")
    key = f"bm{block_m}_n{n}_k{k}_{bucket}"
    if key not in tuned:
        key = f"bm{block_m}_any"
    cfg = tuned[key]
    block_n, block_k, num_buffers, num_warps, persistent_iters = (
        cfg["block_n"],
        cfg["block_k"],
        cfg["num_buffers"],
        cfg["num_warps"],
        cfg["persistent_iters"],
    )

    num_buffers = min(num_buffers, triton.cdiv(k, block_k))
    block_m *= ctas_per_cga[0]
    block_n *= ctas_per_cga[1]

    ret = {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "num_warps": num_warps,
        "num_buffers": num_buffers,
        "xcd_swizzle": num_xcds,
        "split_k": split_k,
        "w_cache_modifier": w_cache_modifier,
        "waves_per_eu": 0,
        "persistent_iters": persistent_iters,
        "num_ctas": num_ctas,
        "ctas_per_cga": ctas_per_cga,
    }
    return ret


# -----------------------------------------------------------------------------
# Triton Implementation
# -----------------------------------------------------------------------------


def moe_gemm_a8w4(
    x,
    w,
    x_scales,
    w_scales,
    x_static_scale=None,
    quant_static_scale=None,
    bias=None,
    routing_data: RoutingData | None = None,
    gather_indx=None,
    scatter_indx=None,
    gammas=None,
    swizzle_mx_scale=None,
    out_dtype=torch.bfloat16,
    apply_swiglu=False,
    alpha=1.0,
    limit=1.0,
    swiglu_add_residual=True,
    preshuffled=False,
    unpadded_N=None,
    unpadded_K=None,
    # Idea 1: emit (fp8 e4m3, ue8m0 per-1×32 scale) directly from the GEMM
    # write-back. When out_mx_quant=True, returns (y_fp8, y_scale_ue8m0).
    # Requires SPLIT_K==1 and no scatter_indx (GEMM1-style).
    out_mx_quant: bool = False,
    # External residual to fold into reduce_grouped writeback (saves the
    # standalone routed+shared elementwise add).
    residual=None,
    backend=None,
    # Per-gate validity, same layout as scatter_indx. Default None == every gate
    # slot is live, which holds whenever routing() produced the indices. Pass a
    # mask when only some of a token's n_expts_act slots are computed here --
    # expert parallelism, where the other slots belong to another rank and are
    # never written, so the reduce must not sum them.
    gate_valid=None,
    # Destination for the grouped reduction's result, instead of a freshly
    # allocated buffer. May be a slice of a taller tensor -- the reduce writes
    # through `out`'s strides -- which lets a caller whose consumer wants more
    # rows than this GEMM produces skip a full-width copy. Requires a grouped
    # reduction to actually run, i.e. scatter_indx is not None or split_k > 1.
    y_out=None,
    # Expert-parallel combine: deliver the un-reduced rows to a combine staging
    # window instead of reducing them here (see EpCombineScatter). The peers'
    # rows for a token are missing at this point, so there is nothing to reduce;
    # whoever owns the staging window sums them once every rank has delivered.
    # Mutually exclusive with y_out, which names a reduced output.
    ep_scatter: EpCombineScatter | None = None,
    # SiTU epilogue on interleaved (gate, up) pairs, instead of SwiGLU.
    # Prefill gluon kernel only.
    apply_situ: bool = False,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    # Load the activation scales with a TDM gather, also when the scale width
    # allows the async-copy path.
    x_scale_tdm: bool = False,
    # Prefill kernel variant: "default" or "omar" (experimental copy). The
    # "omar" variant reads up to block_m - 1 entries past the end of
    # gather_indx, so the caller keeps them readable (routing() does).
    prefill_variant: str = "default",
    # "omar" only. Pick the "omar" options from the tile and the row count (see
    # _omar_auto_options); options passed explicitly are then ignored.
    omar_auto: bool = False,
    # "omar" persist_n + x_res only: fold an expert's last 1..fold_res rows into the block before them.
    fold_res: int = 0,
    # "omar" fold_res only: launch the row blocks longest first (folding, full, then short blocks).
    lpt_order: bool = False,
    # "omar" fold_res + fuse_w_scales only: folded x rows by TDM instead of registers.
    fold_tdm_x: bool = False,
    # "omar" only. Gather with 16-bit token ids; None picks it when the token
    # count fits (num_tokens <= 65535).
    gather_idx16: bool | None = None,
    # "omar" only. Load the x scales of the whole K range into LDS once per
    # tile: 0 off, 1 before tile 0's loads, 2 after them.
    x_scale_resident: int = 0,
    # "omar" only. Load w and its scales with one fused TDM op per K tile.
    fuse_w_scales: bool = False,
    # "omar" only. Pipeline the LDS -> register loads in K halves.
    split_k_pipeline: bool = False,
    # "omar" only. MXFP8 output quantized per thread and stored straight to global.
    direct_store: bool = False,
    # "omar" only. Prefill kernel persistent along N: one workgroup per row block
    # walks its N tiles, overlapping the next tile's first loads with the current
    # tile's epilogue (split-K pipeline, direct stores, TDM x scales).
    persistent: bool = False,
    # "omar" only. SiTU with one reciprocal (3 exp2 + 1 rcp); not bit-identical.
    fast_situ: bool = False,
    # "omar" only, with split_k_pipeline. ds_load tile i+1 while tile i computes
    # (a whole K tile of latency hiding instead of half). 1: register sets are
    # copied each tile. 2: the K loop is unrolled by 2 so the sets swap roles.
    split_prefetch2: int = 0,
    # "omar" only, with split_k_pipeline. Static LDS slots and one barrier per K tile.
    split_one_barrier: bool = False,
    # "omar" only. Row blocks that hold at most block_m / 2 rows (the tail of an
    # expert) run in a second launch with this smaller block_m. 0 = off.
    tail_block_m: int = 0,
    # "omar" only, with split_k_pipeline and 2 buffers. Issue the weight TDM loads
    # of the first tiles before the gather indices are loaded.
    w_first: bool = False,
    # "omar" only. Fill the x tiles with async global-to-LDS copies of the gathered
    # rows instead of a TDM gather. Needs K to be a multiple of block_k.
    x_async_copy: bool = False,
    # "omar" only. A row block whose expert has 1..fold_tail rows after it also
    # computes those rows, and that last block is not launched. 0 = off.
    fold_tail: int = 0,
    # "omar" only, with split_k_pipeline. The last K tiles run inside the main loop
    # instead of in unrolled copies of its body (smaller kernel).
    unified_k_loop: bool = False,
    # "omar" only. Keep the gather row indices in LDS instead of in registers.
    gather_idx_lds: bool = False,
    # "omar" only, SiTU + MXFP8 direct store. The epilogue runs as a loop over
    # 16-row chunks staged in LDS (smaller kernel).
    loop_epilogue: bool = False,
    # "omar" only, with split_k_pipeline. Load x from global memory straight into
    # registers instead of through a TDM gather and LDS.
    x_direct: bool = False,
    # "omar" only, with unified_k_loop. One workgroup per row block walks all its N
    # tiles and requests the next N tile's first K tiles before each epilogue.
    persist_n: bool = False,
    # "omar" only, with persist_n and no gather. x of the whole K range stays in LDS
    # (needs a short K: next_power_of_2(K / block_k) x tiles must fit).
    x_res: bool = False,
    # "omar" only, with persist_n: store the output tile in two half-size TDM stores.
    y_split: bool = False,
    # "omar" only, with unified_k_loop and x_scale_resident=1. K loop that loads x in
    # 4 row groups, each just before its WMMAs. 0 = off, 4 = on.
    xg: int = 0,
    # "omar" only. K-loop scheduling hint: the LDS loads of a K half go out before
    # the WMMAs of the half before it.
    pin_loads: bool = False,
    # "omar" only, with x_scale_resident=1. Request the first x tiles before the
    # resident x-scale setup.
    x_early: bool = False,
    # Tile overrides for the tail launch: block_n, block_k, num_buffers, num_warps.
    tail_config: dict | None = None,
):
    """
    Y[:, :] = 0.
    for e in num_experts:
        Y[idxs_y_m(e), :] += matmul(X[idxs_x_m(e), :], W[e, :, :])
    """
    if backend is None:
        backend = "gluon" if get_arch() in ("gfx1250", "gfx1250-strict") else "triton"
    assert backend in ("triton", "gluon"), f"Invalid backend: {backend}"
    if backend == "gluon":
        assert get_arch() in (
            "gfx1250",
            "gfx1250-strict",
        ), f"Gluon backend requires gfx1250, got {get_arch()}"
    use_gluon = backend == "gluon"
    if preshuffled:
        assert (
            use_gluon
        ), "preshuffled weights are only supported by the gluon (gfx1250) kernel"
    assert w.stride(-2) == 1, "`w` must be column-major when it has data-type mxfp"
    x_has_mx = x_scales is not None
    if x_has_mx:
        assert x.stride(-1) == 1, "'x' must be row-major when it has data-type mxfp"
    if x_has_mx:
        stride_x_mx_m = x_scales.stride(0)
        stride_x_mx_k = x_scales.stride(1)
    else:
        stride_x_mx_m = 0
        stride_x_mx_k = 0
    # determine shapes
    num_tokens = x.shape[-2]
    M = num_tokens if gather_indx is None else gather_indx.shape[0]
    K, N = x.shape[-1], w.shape[-1]
    if preshuffled:
        # preshuffle layout is (E, K_packed*16, N//16); w.shape[-1] = N//16
        N = w.shape[-1] * 16
    # Output buffer must be sized to the PADDED N: the kernel writes full
    # block_n columns per tile (grid_n * block_n cols total), which can exceed
    # unpadded_N when block_n doesn't divide it evenly → OOB on the y buffer.
    padded_N = N
    block_m = routing_data.block_m
    if unpadded_N and block_m == 16:
        N = unpadded_N
    if unpadded_K and block_m == 16:
        K = unpadded_K
    if use_gluon:
        w = w.transpose(1, 2)
        w_scales = w_scales.transpose(1, 2)
    # compute optimization flags
    if use_gluon:
        config = get_kernel_config_gluon(M, N, K, routing_data, out_mx_quant)
        if (
            prefill_variant == "omar"
            and omar_auto
            and gather_indx is None
            and not out_mx_quant
            and not apply_situ
            and config["block_m"] <= 64
            and config["block_n"] > 256
            and N > 256
        ):
            # The resident path (see _omar_auto_options) of a tile of at most 64 rows
            # runs faster with 256-wide N tiles: x is not re-read per N tile there, and
            # shorter weight tiles keep the TDM busy (measured, T=2048: 147 -> 137 us).
            # Only when that path will be taken; the stock kernel keeps its tuned tile.
            trial = dict(config, block_n=256)
            if _omar_auto_options(
                trial,
                M,
                K,
                routing_data.n_expts_tot,
                has_gather=False,
                has_x_scales=x_scales is not None,
                mx_situ=False,
                plain=False,
                N=N,
                resident_ok=(
                    bias is None
                    and x_static_scale is None
                    and quant_static_scale is None
                    and ep_scatter is None
                ),
                out_bytes=out_dtype.itemsize,
                n_blocks=routing_data.n_blocks(M, trial["block_m"]),
            )["persist_n"]:
                config = trial
    else:
        config = get_kernel_config_triton(M, N, K, routing_data, swizzle_mx_scale)
    # CDNA4 swizzle requires BLOCK_K % 256 == 0; some tuned small-K entries
    # pick BK<256 for utilization. Clamp only when swizzle is requested so
    # StridedLayout callers keep their tuned BK<256.
    if swizzle_mx_scale == "CDNA4_SCALE" and config["block_k"] < 256:
        config["block_k"] = 256
    # Fall back to TDM if the scale width is below the gfx1250 direct-to-LDS
    # floor (32 bits = 4 uint8 scales) or K is uneven
    X_SCALE_TDM = False
    if use_gluon and x_has_mx:
        mx_scale_block_k = config["block_k"] // 32
        ASYNC_COPY_MIN_SCALE_WIDTH = 8
        X_SCALE_TDM = (
            x_scale_tdm
            or mx_scale_block_k < ASYNC_COPY_MIN_SCALE_WIDTH
            or K % config["block_k"] != 0
        )
    assert not (apply_swiglu and apply_situ), "apply_swiglu and apply_situ exclude"
    if apply_situ:
        assert (
            use_gluon and config["persistent_iters"] <= 1 and block_m != 16
        ), "apply_situ needs the gluon prefill kernel"
        assert config["split_k"] == 1, "apply_situ requires split_k == 1"
    if apply_swiglu and config["split_k"] > 1:
        apply_swiglu_matmul = False
        reduction_n_matmul = 1
        apply_swiglu_reduction = True
        reduction_n_reduction = 2
    elif apply_swiglu or apply_situ:
        apply_swiglu_matmul = apply_swiglu
        reduction_n_matmul = 2
        apply_swiglu_reduction = False
        reduction_n_reduction = 1
    else:
        apply_swiglu_matmul = False
        reduction_n_matmul = 1
        apply_swiglu_reduction = False
        reduction_n_reduction = 1
    # allocate output memory. With out_mx_quant=True, the kernel writes fp8 e4m3
    # into y; otherwise the requested out_dtype (bf16).
    if out_mx_quant:
        assert config["split_k"] == 1, "out_mx_quant requires split_k == 1"
        assert scatter_indx is None, (
            "out_mx_quant currently only supported for GEMM1-style (no scatter); "
            "scatter+combine would need fp8-aware reduce_grouped"
        )
        out_dtype = torch.float8_e4m3fn
    else:
        out_dtype = out_dtype  # noqa: PLW0127
    if ep_scatter is not None:
        assert scatter_indx is not None, (
            "ep_scatter needs the scatter indices' row order: dst_row is indexed "
            "by sorted row, which only exists once the gates are sorted"
        )
        assert not out_mx_quant, "ep_scatter delivers bf16 rows, not MXFP8"
        assert (
            not apply_swiglu
        ), "ep_scatter is a GEMM2-side delivery; the activation belongs to GEMM1"
        # `residual` is folded in by reduce_grouped, which does not run here --
        # so accepting both would drop the residual silently. It cannot simply
        # move into the scatter either: the residual is per TOKEN, and the rows
        # leaving here are per (token, expert), so adding it to each would count
        # it once per expert. It belongs after the combine.
        assert residual is None, (
            "ep_scatter cannot apply `residual`: it is per-token, but this path "
            "emits per-(token, expert) rows and never reduces them. Fold the "
            "residual into the combine's output instead."
        )
    # Fold the EP scatter into the GEMM epilogue when the kernel we are about to
    # launch has one. Only the two non-persistent gluon kernels do: the persistent
    # decode kernel writes back inside its N-tile loop through a rolling
    # descriptor, and the triton kernel has no gfx1250 epilogue at all. Both fall
    # through to the standalone `_scatter_grouped`, which writes the same bytes.
    fused_ep_scatter = (
        ep_scatter is not None
        and ep_scatter.fused
        and use_gluon
        and config["persistent_iters"] <= 1
        # split-k partials must be summed before a row can be delivered, and the
        # epilogue sees only its own partial.
        and config["split_k"] == 1
    )
    y, y_final = allocate_output(
        M,
        padded_N,
        out_dtype,
        reduction_n_matmul,
        reduction_n_reduction,
        routing_data,
        gather_indx,
        scatter_indx,
        config["block_m"],
        config["split_k"],
        x.device,
        y_out=y_out,
        skip_final=ep_scatter is not None,
        # The epilogue writes straight into the staging window, so the
        # (M x hidden) matmul buffer is never read. Skip allocating it.
        skip_matmul=fused_ep_scatter,
    )
    if fused_ep_scatter:
        # `Y` and its strides now name the staging window; the kernel indexes it
        # by dst_row instead of by sorted row, so no `start_m` bias applies.
        y_ptr = ep_scatter.out
        stride_y_m = ep_scatter.out.stride(0)
        stride_y_n = ep_scatter.out.stride(1)
        dst_row = ep_scatter.dst_row
    else:
        y_ptr = y
        stride_y_m = y.stride(1)
        stride_y_n = y.stride(2)
        dst_row = None
    # Companion ue8m0 scale buffer for the MXFP8 emit path.
    if out_mx_quant:
        n_out = padded_N // reduction_n_matmul  # post-swiglu width
        assert n_out % 32 == 0, "out_mx_quant requires N_out % 32 == 0"
        m_out = y.shape[-2]
        y_scale = torch.empty((m_out, n_out // 32), dtype=torch.uint8, device=x.device)
        stride_y_mx_m = y_scale.stride(0)
        stride_y_mx_n = y_scale.stride(1)
    else:
        y_scale = None
        stride_y_mx_m = 0
        stride_y_mx_n = 0
    stride_bias = None if bias is None else bias.stride(0)
    # moe metadata
    expt_data = routing_data.expt_data
    expt_hist = None if expt_data is None else expt_data.hist
    expt_hist_sum = None if expt_data is None else expt_data.token_offs_pad[-1]
    expt_token_offs_raw = None if expt_data is None else expt_data.token_offs_raw
    expt_block_pid_map = None if expt_data is None else expt_data.block_pid_map
    # pid grid
    grid_m = routing_data.n_blocks(M, config["block_m"])
    grid_n = triton.cdiv(N, config["block_n"])
    if use_gluon and config["persistent_iters"] > 1:
        num_blocks_n = grid_n
        grid_n = triton.cdiv(num_blocks_n, config["persistent_iters"])
    grid = grid_m * grid_n * config["split_k"]
    # launch kernel
    if use_gluon and config["persistent_iters"] > 1:
        _moe_gemm_a8w4_decode_persistent_gluon[(grid,)](
            y,
            y.stride(1),
            y.stride(2),
            x,
            x.stride(0),
            x.stride(1),
            x_scales,
            stride_x_mx_m,
            stride_x_mx_k,
            w,
            w.stride(0),
            w.stride(1),
            w.stride(2),
            w_scales,
            w_scales.stride(0),
            w_scales.stride(1),
            w_scales.stride(2),
            x_static_scale,
            quant_static_scale,
            bias,
            stride_bias,
            gammas,
            num_tokens,
            N,
            K,
            gather_indx,
            expt_hist,
            expt_token_offs_raw,
            expt_hist_sum,
            expt_block_pid_map,
            grid_m,
            num_blocks_n,
            apply_swiglu_matmul,
            alpha,
            limit,
            reduction_n_matmul,
            swiglu_add_residual,
            routing_data.n_expts_act,
            config["block_m"],
            config["block_n"],
            config["block_k"],
            XCD_SWIZZLE=config["xcd_swizzle"],
            NUM_BUFFERS=config["num_buffers"],
            SWIZZLE_MX_SCALE=swizzle_mx_scale,
            X_SCALE_TDM=X_SCALE_TDM,
            PRESHUFFLED=preshuffled,
            CLAMP_BOUNDS=K % config["block_k"] != 0,
            N_ITERS=config["persistent_iters"],
            num_warps=config["num_warps"],
            UPCAST_INDICES=should_upcast_indices(x, w, y_ptr),
            waves_per_eu=config["waves_per_eu"],
            YMxScale=y_scale,
            stride_y_mx_m=stride_y_mx_m,
            stride_y_mx_n=stride_y_mx_n,
            HAS_MX_OUT=out_mx_quant,
        )
    elif use_gluon and block_m == 16:
        _moe_gemm_a8w4_decode_gluon[(grid,)](
            y_ptr,
            stride_y_m,
            stride_y_n,
            x,
            x.stride(0),
            x.stride(1),
            x_scales,
            stride_x_mx_m,
            stride_x_mx_k,
            w,
            w.stride(0),
            w.stride(1),
            w.stride(2),
            w_scales,
            w_scales.stride(0),
            w_scales.stride(1),
            w_scales.stride(2),
            x_static_scale,
            quant_static_scale,
            bias,
            stride_bias,
            gammas,
            num_tokens,
            N,
            K,
            gather_indx,
            expt_hist,
            expt_token_offs_raw,
            expt_hist_sum,
            expt_block_pid_map,
            grid_m,
            grid_n,
            apply_swiglu_matmul,
            alpha,
            limit,
            reduction_n_matmul,
            swiglu_add_residual,
            routing_data.n_expts_act,
            config["block_m"],
            config["block_n"],
            config["block_k"],
            XCD_SWIZZLE=config["xcd_swizzle"],
            NUM_BUFFERS=config["num_buffers"],
            SWIZZLE_MX_SCALE=swizzle_mx_scale,
            X_SCALE_TDM=X_SCALE_TDM,
            PRESHUFFLED=preshuffled,
            CLAMP_BOUNDS=K % config["block_k"] != 0,
            num_warps=config["num_warps"],
            UPCAST_INDICES=should_upcast_indices(x, w, y_ptr),
            waves_per_eu=config["waves_per_eu"],
            YMxScale=y_scale,
            stride_y_mx_m=stride_y_mx_m,
            stride_y_mx_n=stride_y_mx_n,
            HAS_MX_OUT=out_mx_quant,
            DstRow=dst_row,
            EP_SCATTER=fused_ep_scatter,
            Y_ROWS=(ep_scatter.out.shape[0] if fused_ep_scatter else 0),
        )
    elif use_gluon:
        assert prefill_variant in ("default", "omar"), prefill_variant
        is_omar = prefill_variant == "omar"
        if is_omar and omar_auto:
            auto = _omar_auto_options(
                config,
                M,
                K,
                routing_data.n_expts_tot,
                has_gather=gather_indx is not None,
                has_x_scales=x_scales is not None,
                mx_situ=bool(out_mx_quant and apply_situ),
                plain=(
                    bias is None
                    and gammas is None
                    and x_static_scale is None
                    and quant_static_scale is None
                    and not fused_ep_scatter
                ),
                N=N,
                resident_ok=(
                    bias is None
                    and x_static_scale is None
                    and quant_static_scale is None
                    and not fused_ep_scatter
                    and not out_mx_quant
                    and not apply_situ
                ),
                out_bytes=out_dtype.itemsize,
                n_blocks=grid_m,
            )
            split_k_pipeline = auto["split_k_pipeline"]
            direct_store = auto["direct_store"]
            x_scale_resident = auto["x_scale_resident"]
            unified_k_loop = auto["unified_k_loop"]
            gather_idx_lds = auto["gather_idx_lds"]
            xg = auto["xg"]
            loop_epilogue = auto["loop_epilogue"]
            fold_tail = auto["fold_tail"]
            persist_n = auto["persist_n"]
            x_res = auto["x_res"]
            y_split = auto["y_split"]
            fold_res = auto["fold_res"]
            lpt_order = auto["lpt_order"]
            fuse_w_scales = auto["fuse_w_scales"] or fuse_w_scales
            fold_tdm_x = auto["fold_tdm_x"]
            if fold_res:
                # Keep the fold only where it drops at least 5% of the row blocks.
                fmap_ = _omar_fold_map(routing_data, config["block_m"], fold_res)
                n_valid = getattr(routing_data, "_omar_n_valid", None)
                if n_valid is None:
                    n_valid = int((expt_block_pid_map >= 0).sum())
                    routing_data._omar_n_valid = n_valid
                if n_valid - fmap_.shape[0] < 0.05 * n_valid:
                    fold_res, lpt_order, xg = 0, False, 0
            end_split = 0
            # 128-row tiles only (measured: no gain or a loss with 64-row tiles).
            if persist_n and config["block_m"] >= 128:
                # The last dispatch round: its (n mod CUs) blocks go out as 2 (or 3) N pieces each.
                n_launch = _omar_fold_map(
                    routing_data, config["block_m"], fold_res
                ).shape[0]
                s_rem = n_launch % get_num_sms()
                # Up to 4 rounds a half split fills the last round; deeper lists balance better in more pieces.
                if s_rem == 0:
                    end_split = 0
                elif 2 * s_rem <= get_num_sms() and n_launch < 4 * get_num_sms():
                    end_split = 2
                else:
                    end_split = max(3, min(7, n_launch // get_num_sms()))
            if gather_indx is None and not persist_n:
                # Rows read in place and no resident path: the split-K options alone
                # measure the same as the stock kernel there (GEMM2: 305 vs 307 us) and
                # the stock launch is cheaper on the host, so use it.
                is_omar = False
                split_k_pipeline = False
                direct_store = False
                x_scale_resident = 0
                unified_k_loop = False
        assert is_omar or (
            not gather_idx16
            and x_scale_resident == 0
            and not fuse_w_scales
            and not split_k_pipeline
            and not direct_store
            and not persistent
            and not fast_situ
            and not split_prefetch2
            and not split_one_barrier
            and not tail_block_m
            and not w_first
            and not x_async_copy
            and not fold_tail
            and not unified_k_loop
            and not gather_idx_lds
            and not loop_epilogue
            and not x_direct
            and not persist_n
            and not x_early
        ), "the gather_idx16 / x_scale_resident / fuse_w_scales / split_k_pipeline options need prefill_variant='omar'"
        omar_idx16 = (
            is_omar
            and gather_indx is not None
            and (num_tokens <= 65535 if gather_idx16 is None else gather_idx16)
        )
        assert not omar_idx16 or num_tokens <= 65535, "16-bit ids need <= 65535 tokens"
        # Resident x scales copy whole K tiles of scales; an uneven last tile
        # would read past the end of a scale row.
        assert (
            x_scale_resident == 0 or K % config["block_k"] == 0
        ), "x_scale_resident needs K to be a multiple of block_k"
        assert (
            not x_async_copy or K % config["block_k"] == 0
        ), "x_async_copy needs K to be a multiple of block_k"
        omar_kwargs = {}
        if is_omar:
            omar_kwargs = {
                "GATHER_IDX16": omar_idx16,
                "X_SCALE_RESIDENT": x_scale_resident,
                "FUSE_W_SCALES": fuse_w_scales,
                "SPLIT_K_PIPELINE": split_k_pipeline,
                "DIRECT_STORE": direct_store,
                "FAST_SITU": fast_situ,
                "SPLIT_PREFETCH2": int(split_prefetch2),
                "SPLIT_ONE_BARRIER": split_one_barrier,
                "W_FIRST": w_first,
                "X_ASYNC_COPY": x_async_copy,
                "UNIFIED_K_LOOP": unified_k_loop,
                "GATHER_IDX_LDS": gather_idx_lds,
                "LOOP_EPILOGUE": bool(loop_epilogue),
                # loop_epilogue = True means 16-row chunks; an int gives the rows.
                "LOOP_EPILOGUE_ROWS": (
                    16 if loop_epilogue in (0, 1, True, False) else int(loop_epilogue)
                ),
                "X_DIRECT": x_direct,
                "PERSIST_N": persist_n,
                "X_RES": x_res,
                # 0 = one store, 2 = two half-tile stores, 4 = four quarter-tile stores.
                "Y_SPLIT": 2 if y_split is True else int(y_split),
                "XG": int(xg),
                "FOLD_RES": int(fold_res) if persist_n else 0,
                "FOLD_TDM_X": bool(fold_tdm_x)
                and bool(fold_res)
                and bool(fuse_w_scales),
                "PIN_LOADS": pin_loads,
                "X_EARLY": x_early,
                "P2_NUM_K_ITER": (
                    triton.cdiv(K, config["block_k"])
                    if (split_prefetch2 == 9 or split_one_barrier)
                    else 0
                ),
                # Slot count of the resident x / x-scale buffers. Resident x is large,
                # so it gets exactly one slot per K tile instead of a power of two.
                "X_SCALE_KT_POW2": (
                    triton.cdiv(K, config["block_k"])
                    if x_res
                    else triton.next_power_of_2(triton.cdiv(K, config["block_k"]))
                ),
            }
        layouts = get_moe_a8w4_layouts(
            num_warps=config["num_warps"],
            BLOCK_M=config["block_m"],
            BLOCK_N=config["block_n"],
            BLOCK_K=config["block_k"],
            ctas_per_cga=config["ctas_per_cga"],
            ACTIVATION_REDUCTION_N=reduction_n_matmul,
            PRESHUFFLED=preshuffled,
            SWIZZLE_MX_SCALE=swizzle_mx_scale,
            is_x_microscaled=x_scales is not None,
            has_quant_static_scale=quant_static_scale is not None,
            apply_swiglu=apply_swiglu_matmul,
            GatherIndx=gather_indx,
            X_SCALE_TDM=X_SCALE_TDM,
            out_mx_quant=out_mx_quant,
            is_prefill=M >= 1024,
            gather_idx16=omar_idx16,
        )
        if is_omar and persistent:
            assert x_scales is not None and X_SCALE_TDM, "persistent needs TDM x scales"
            assert bias is None and not fused_ep_scatter and config["split_k"] == 1
            assert x_static_scale is None and quant_static_scale is None
            # One workgroup per row block; it walks the block's grid_n N tiles.
            _moe_gemm_a8w4_prefill_persistent_gluon[(grid_m,)](
                y_ptr,
                stride_y_m,
                stride_y_n,
                x,
                x.stride(0),
                x.stride(1),
                x_scales,
                stride_x_mx_m,
                stride_x_mx_k,
                w,
                w.stride(0),
                w.stride(1),
                w.stride(2),
                w_scales,
                w_scales.stride(0),
                w_scales.stride(1),
                w_scales.stride(2),
                gammas,
                num_tokens,
                N,
                K,
                gather_indx,
                expt_hist,
                expt_token_offs_raw,
                expt_hist_sum,
                expt_block_pid_map,
                grid_n,
                apply_swiglu_matmul,
                alpha,
                limit,
                reduction_n_matmul,
                swiglu_add_residual,
                routing_data.n_expts_act,
                config["block_m"],
                config["block_n"],
                config["block_k"],
                NUM_BUFFERS=config["num_buffers"],
                SWIZZLE_MX_SCALE=swizzle_mx_scale,
                PRESHUFFLED=preshuffled,
                CLAMP_BOUNDS=K % config["block_k"] != 0,
                num_warps=config["num_warps"],
                WMMA_LAYOUT=layouts["WMMA_LAYOUT"],
                DOT_LAYOUT_X=layouts["DOT_LAYOUT_X"],
                DOT_LAYOUT_W=layouts["DOT_LAYOUT_W"],
                SHARED_LAYOUT_X=layouts["SHARED_LAYOUT_X"],
                SHARED_LAYOUT_W=layouts["SHARED_LAYOUT_W"],
                SHARED_LAYOUT_W_SCALES=layouts["SHARED_LAYOUT_W_SCALES"],
                SHARED_LAYOUT_X_SCALES=layouts["SHARED_LAYOUT_X_SCALES"],
                X_GATHER_IDX_LAYOUT=layouts["X_GATHER_IDX_LAYOUT"],
                YMxScale=y_scale,
                stride_y_mx_m=stride_y_mx_m,
                stride_y_mx_n=stride_y_mx_n,
                HAS_MX_OUT=out_mx_quant,
                APPLY_SITU=apply_situ,
                situ_beta=float(situ_beta),
                situ_linear_beta=float(situ_linear_beta),
                GATHER_IDX16=omar_idx16,
                waves_per_eu=config["waves_per_eu"],
            )
        else:
            prefill_kernel = (
                _moe_gemm_a8w4_prefill_omar_gluon
                if is_omar
                else _moe_gemm_a8w4_prefill_gluon
            )

            def _launch_prefill(
                cfg_, lay_, okw_, pid_map_, hist_sum_, gm_, nsplit_=None
            ):
                prefill_kernel[(gm_ * (1 if okw_.get("PERSIST_N") else grid_n),)](
                    y_ptr,
                    stride_y_m,
                    stride_y_n,
                    x,
                    x.stride(0),
                    x.stride(1),
                    x_scales,
                    stride_x_mx_m,
                    stride_x_mx_k,
                    w,
                    w.stride(0),
                    w.stride(1),
                    w.stride(2),
                    w_scales,
                    w_scales.stride(0),
                    w_scales.stride(1),
                    w_scales.stride(2),
                    x_static_scale,
                    quant_static_scale,
                    bias,
                    stride_bias,
                    gammas,
                    num_tokens,
                    N,
                    K,
                    gather_indx,
                    expt_hist,
                    expt_token_offs_raw,
                    hist_sum_,
                    pid_map_,
                    gm_,
                    grid_n,
                    apply_swiglu_matmul,
                    alpha,
                    limit,
                    reduction_n_matmul,
                    swiglu_add_residual,
                    routing_data.n_expts_act,
                    cfg_["block_m"],
                    cfg_["block_n"],
                    cfg_["block_k"],
                    XCD_SWIZZLE=cfg_["xcd_swizzle"],
                    NUM_BUFFERS=cfg_["num_buffers"],
                    SWIZZLE_MX_SCALE=swizzle_mx_scale,
                    PRESHUFFLED=preshuffled,
                    X_SCALE_TDM=X_SCALE_TDM,
                    CLAMP_BOUNDS=K % cfg_["block_k"] != 0,
                    num_warps=cfg_["num_warps"],
                    num_ctas=cfg_["num_ctas"],
                    UPCAST_INDICES=should_upcast_indices(x, w, y_ptr),
                    waves_per_eu=cfg_["waves_per_eu"],
                    YMxScale=y_scale,
                    stride_y_mx_m=stride_y_mx_m,
                    stride_y_mx_n=stride_y_mx_n,
                    HAS_MX_OUT=out_mx_quant,
                    DstRow=dst_row,
                    EP_SCATTER=fused_ep_scatter,
                    Y_ROWS=(ep_scatter.out.shape[0] if fused_ep_scatter else 0),
                    APPLY_SITU=apply_situ,
                    situ_beta=float(situ_beta),
                    situ_linear_beta=float(situ_linear_beta),
                    **({} if nsplit_ is None else {"NSplit": nsplit_}),
                    **okw_,
                    **lay_,
                )

            if is_omar and fold_tail:
                assert gather_indx is not None and not fused_ep_scatter
                fold_layouts = get_moe_a8w4_layouts(
                    num_warps=config["num_warps"],
                    BLOCK_M=fold_tail,
                    BLOCK_N=config["block_n"],
                    BLOCK_K=config["block_k"],
                    ctas_per_cga=config["ctas_per_cga"],
                    ACTIVATION_REDUCTION_N=reduction_n_matmul,
                    PRESHUFFLED=preshuffled,
                    SWIZZLE_MX_SCALE=swizzle_mx_scale,
                    is_x_microscaled=x_scales is not None,
                    has_quant_static_scale=quant_static_scale is not None,
                    apply_swiglu=apply_swiglu_matmul,
                    GatherIndx=gather_indx,
                    X_SCALE_TDM=True,
                    out_mx_quant=out_mx_quant,
                    is_prefill=M >= 1024,
                    gather_idx16=omar_idx16,
                )
                fold_okw = dict(
                    omar_kwargs,
                    FOLD_TAIL=fold_tail,
                    T_SHARED_LAYOUT_X=fold_layouts["SHARED_LAYOUT_X"],
                    T_SHARED_LAYOUT_X_SCALES=fold_layouts["SHARED_LAYOUT_X_SCALES"],
                    T_X_GATHER_IDX_LAYOUT=fold_layouts["X_GATHER_IDX_LAYOUT"],
                )
                fold_map = _omar_fold_map(routing_data, config["block_m"], fold_tail)
                if omar_auto:
                    # Folded blocks cost ~1.25x a full one: launch them first (fills the last round).
                    fold_map = _omar_lpt_map(
                        routing_data, fold_map, config["block_m"], fold_tail
                    )
                _launch_prefill(
                    config,
                    layouts,
                    fold_okw,
                    fold_map,
                    expt_hist_sum,
                    fold_map.shape[0],
                )
            elif is_omar and tail_block_m:
                assert gather_indx is not None and not fused_ep_scatter
                assert config["block_m"] % tail_block_m == 0 and tail_block_m >= 32
                main_map, tail_map = _omar_tail_split(
                    routing_data, config["block_m"], tail_block_m
                )
                _launch_prefill(
                    config,
                    layouts,
                    omar_kwargs,
                    main_map,
                    expt_hist_sum,
                    main_map.shape[0],
                )
                if tail_map.shape[0] > 0:
                    tail_cfg = dict(config, block_m=tail_block_m, **(tail_config or {}))
                    tail_cfg["num_buffers"] = min(
                        tail_cfg["num_buffers"], triton.cdiv(K, tail_cfg["block_k"])
                    )
                    assert N % tail_cfg["block_n"] == 0 and grid_n == triton.cdiv(
                        N, tail_cfg["block_n"]
                    ), "the tail launch must use the main launch's block_n"
                    tail_okw = dict(
                        omar_kwargs,
                        X_SCALE_KT_POW2=triton.next_power_of_2(
                            triton.cdiv(K, tail_cfg["block_k"])
                        ),
                    )
                    tail_layouts = get_moe_a8w4_layouts(
                        num_warps=tail_cfg["num_warps"],
                        BLOCK_M=tail_cfg["block_m"],
                        BLOCK_N=tail_cfg["block_n"],
                        BLOCK_K=tail_cfg["block_k"],
                        ctas_per_cga=tail_cfg["ctas_per_cga"],
                        ACTIVATION_REDUCTION_N=reduction_n_matmul,
                        PRESHUFFLED=preshuffled,
                        SWIZZLE_MX_SCALE=swizzle_mx_scale,
                        is_x_microscaled=x_scales is not None,
                        has_quant_static_scale=quant_static_scale is not None,
                        apply_swiglu=apply_swiglu_matmul,
                        GatherIndx=gather_indx,
                        X_SCALE_TDM=X_SCALE_TDM,
                        out_mx_quant=out_mx_quant,
                        is_prefill=M >= 1024,
                        gather_idx16=omar_idx16,
                    )
                    _launch_prefill(
                        tail_cfg,
                        tail_layouts,
                        tail_okw,
                        tail_map,
                        expt_hist_sum,
                        tail_map.shape[0],
                    )
            elif is_omar and persist_n and omar_auto and end_split:
                es_map, es_rng = _omar_end_split_map(
                    routing_data,
                    config["block_m"],
                    fold_res,
                    bool(lpt_order),
                    grid_n,
                    get_num_sms(),
                    end_split,
                )
                _launch_prefill(
                    config,
                    layouts,
                    omar_kwargs,
                    es_map,
                    expt_hist_sum,
                    es_map.shape[0],
                    es_rng,
                )
            elif is_omar and persist_n and fold_res:
                fres_map = _omar_fold_map(routing_data, config["block_m"], fold_res)
                if lpt_order:
                    fres_map = _omar_lpt_map(
                        routing_data, fres_map, config["block_m"], fold_res
                    )
                _launch_prefill(
                    config,
                    layouts,
                    omar_kwargs,
                    fres_map,
                    expt_hist_sum,
                    fres_map.shape[0],
                )
            else:
                _launch_prefill(
                    config,
                    layouts,
                    omar_kwargs,
                    expt_block_pid_map,
                    expt_hist_sum,
                    grid_m,
                )
    else:
        _moe_gemm_a8w4_triton[(grid,)](
            y,
            y.stride(0),
            y.stride(1),
            y.stride(2),
            x,
            x.stride(0),
            x.stride(1),
            x_scales,
            stride_x_mx_m,
            stride_x_mx_k,
            w,
            w.stride(0),
            w.stride(1),
            w.stride(2),
            w_scales,
            w_scales.stride(0),
            w_scales.stride(1),
            w_scales.stride(2),
            x_static_scale,
            quant_static_scale,
            bias,
            stride_bias,
            gammas,
            N,
            K,
            gather_indx,
            expt_hist,
            expt_token_offs_raw,
            expt_hist_sum,
            expt_block_pid_map,
            grid_m,
            grid_n,
            apply_swiglu_matmul,
            alpha,
            limit,
            reduction_n_matmul,
            swiglu_add_residual,
            routing_data.n_expts_act,
            config["block_m"],
            config["block_n"],
            config["block_k"],
            config["group_m"],
            XCD_SWIZZLE=config["xcd_swizzle"],
            SWIZZLE_MX_SCALE=swizzle_mx_scale,
            SPLIT_K=config["split_k"],
            EVEN_K=K % config["block_k"] == 0,
            MASK_K_LIMIT=K % config["block_k"],
            W_CACHE_MODIFIER=config["w_cache_modifier"],
            num_warps=config["num_warps"],
            num_stages=config["num_stages"],
            UPCAST_INDICES=should_upcast_indices(x, w, y_ptr),
            waves_per_eu=config["waves_per_eu"],
            matrix_instr_nonkdim=config["matrix_instr_nonkdim"],
            kpack=config["kpack"],
            YMxScale=y_scale,
            stride_y_mx_m=stride_y_mx_m,
            stride_y_mx_n=stride_y_mx_n,
            HAS_MX_OUT=out_mx_quant,
        )

    # MXFP8 emit path: scatter_indx is None and split_k==1, so we bypass
    # reduce_grouped and return (fp8 values, ue8m0 scales) directly.
    if out_mx_quant:
        return y.squeeze(0), y_scale
    # Expert-parallel combine: hand the rows to the staging window instead of
    # reducing them. Returns the window view, which is not a per-token output --
    # the caller's combine produces that once every rank has delivered.
    if ep_scatter is not None:
        if fused_ep_scatter:
            # The epilogue already placed every row in the window.
            return ep_scatter.out
        return scatter_grouped(y, ep_scatter.dst_row, ep_scatter.out)
    # Build grouped reduction inputs in a uniform way
    group_indx = (
        None
        if scatter_indx is None
        else scatter_indx.view(-1, routing_data.n_expts_act)
    )
    group_valid = (
        None
        if (gate_valid is None or scatter_indx is None)
        else gate_valid.view(-1, routing_data.n_expts_act)
    )
    # Step 9: external residual fold-in is now wired into reduce_grouped.
    y_final = reduce_grouped(
        y,
        group_indx,
        y_final,
        apply_swiglu_reduction,
        alpha,
        limit,
        reduction_n_reduction,
        out_dtype=out_dtype,
        swiglu_add_residual=swiglu_add_residual,
        residual=residual,
        indx_valid=group_valid,
    )
    return y_final


# -----------------------------------------------------------------------------
# Reference Implementation
# -----------------------------------------------------------------------------


def swiglu_torch(a, alpha, limit, add_residual=True):
    a_gelu = a[..., ::2]
    if limit is not None:
        a_gelu = a_gelu.clamp(max=limit)
    a_linear = a[..., 1::2]
    if limit is not None:
        a_linear = a_linear.clamp(min=-limit, max=limit)

    out_gelu = a_gelu * torch.sigmoid(alpha * a_gelu)
    if add_residual:
        out = out_gelu * (a_linear + 1)
    else:
        out = out_gelu * a_linear
    return out


def moe_gemm_torch(
    x,
    w,
    bias,
    routing_data: RoutingData = None,
    gather_indx=None,
    scatter_indx=None,
    gammas=None,
    apply_swiglu=False,
    alpha=1.0,
    limit=1.0,
    add_residual=True,
):
    assert x.dtype.itemsize > 1
    assert w.dtype.itemsize > 1
    if bias is not None and bias.ndim == 1:
        bias = bias.view(1, *bias.shape)
    if w.ndim == 2:
        w = w.view(1, *w.shape)
    n_expts_act = routing_data.n_expts_act
    # memory offsets
    if routing_data.n_expts_tot > 1:
        sizes = routing_data.expt_hist
        off = torch.zeros(sizes.shape[0] + 1, dtype=torch.int32, device=x.device)
        off[1:] = torch.cumsum(sizes, 0)
        offs = list(itertools.pairwise(off))
    else:
        offs = [[0, x.shape[0]] for _ in range(w.shape[0])]
    # compute
    n_rows = x.shape[0] if gather_indx is None else gather_indx.shape[0]
    n_cols = w.shape[-1] // 2 if apply_swiglu else w.shape[-1]
    y = torch.zeros((n_rows, n_cols), device=x.device, dtype=x.dtype)
    for i, (lo, hi) in enumerate(offs):
        if gather_indx is None:
            idx = torch.arange(lo, hi, device=x.device)
        else:
            gather_indx = gather_indx.to(torch.int32)
            idx = gather_indx[lo:hi] // n_expts_act
        out = torch.matmul(x[idx, :].float(), w[i].float())
        if bias is not None:
            out += bias[i, :]
        if apply_swiglu:
            out = swiglu_torch(out, alpha, limit, add_residual)
        if gammas is not None:
            out *= gammas[lo:hi, None]
        y[lo:hi, :] = out
    if scatter_indx is None:
        return y
    # accumulate output from all experts
    scatter_indx = scatter_indx.to(torch.int32)
    n_rows = y.shape[0] // n_expts_act
    out = torch.zeros((n_rows, y.shape[-1]), dtype=torch.float32, device=x.device)
    src_idx = scatter_indx.view(-1, n_expts_act)
    for i in range(n_rows):
        out[i, :] = y[src_idx[i], :].float().sum(0)

    return out
