# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.fusions.attn_res import (
    _attn_res_consume_kernel,
    _attn_res_kernel,
    _attn_res_produce_kernel,
)
from aiter.ops.triton._gluon_kernels.gfx1250.fusions.attn_res_dense import (
    _attn_res_direct,
    _attn_res_pipeline,
)
from aiter.ops.triton.fusions import attn_res as _ar
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)


@functools.cache
def _table():
    """The launch table, resolved and loaded once per process."""
    return load_config_json(
        f"{resolve_config_dir('fusions', 'ATTN_RES', backend='gluon')}/DEFAULT.json"
    )


# Repeated attn_res() calls. All that a call derives for its launch follows from
# _plan_key(), so that a later call with an equal key only passes on its own tensors.
_PLANS = {}
_MAX_PLANS = 1024


def _plan_key(tensors, *options):
    specs = [
        None if x is None else (x.shape, x.stride(), x.device, _ar._tensor_spec(x))
        for x in tensors
    ]
    return (*options, *specs)


class _Plan:
    """The launch of an attn_res() call without its tensors."""

    def __init__(self, key):
        self.key = key

    def save(self, key, grid, argv, kernel, num_warps):
        # The producer also takes the norm weight again and two buffers it does not use.
        self.spare = kernel is _attn_res_produce_kernel
        self.after = argv[11:] if self.spare else argv[7:]
        self.launch = (key, grid, {"num_warps": num_warps}, kernel, kernel.arg_names)
        if len(_PLANS) >= _MAX_PLANS:
            _PLANS.clear()
        _PLANS[self.key] = self

    def replay(self, prefix, delta, blocks, *weights):
        out = torch.empty_like(prefix, memory_format=torch.contiguous_format)
        argv = (prefix, delta, blocks, *weights, out)
        if self.spare:
            mix, stats = (
                torch.empty((1,), device=prefix.device, dtype=torch.float32)
                for _ in range(2)
            )
            argv += (None, weights[0], mix, stats)
        key, grid, tune, kernel, names = self.launch
        _ar._launch_attn_res(key, grid, argv + self.after, tune, kernel, names)
        return out


class _ScheduledLaunch:
    """Save static arguments only. Each call supplies live inputs and outputs."""

    def __init__(self):
        self.workspace = None
        self.launch = None

    def save(self, key, grid, argv, kernel, num_warps):
        # Only the producer and consumer use the schedule's mixture buffers.
        pos = kernel.arg_names.index("output_ptr")
        self.before = argv[3:pos]
        self.after = argv[pos + 2 :]
        self.signature = self._signature(*argv[:3], *argv[pos : pos + 2])
        self.launch = (key, grid, {"num_warps": num_warps}, kernel, kernel.arg_names)

    @staticmethod
    def _signature(prefix, delta, blocks, out, scale):
        return tuple(
            (
                None
                if x is None
                else (x.shape, x.stride(), x.get_device(), _ar._tensor_spec(x))
            )
            for x in (prefix, delta, blocks, out, scale)
        )

    def replay(self, prefix, delta, blocks, out, scale):
        if self.signature != self._signature(prefix, delta, blocks, out, scale):
            return False
        key, grid, tune, kernel, names = self.launch
        argv = (prefix, delta, blocks, *self.before, out, scale, *self.after)
        _ar._launch_attn_res(key, grid, argv, tune, kernel, names)
        return True


def _check_schedule(calls, num_tokens):
    if type(num_tokens) is not int or num_tokens <= 0 or not calls:
        raise ValueError("expected nonempty calls and a positive num_tokens")
    device = calls[0]["norm_weight"].device
    if device.type != "cuda" or any(
        w.device != device or w.shape != (7168,)
        for call in calls
        for w in (call["norm_weight"], call["qk_weight"], call["output_norm_weight"])
        if w is not None
    ):
        raise ValueError("prepared AttnRes requires 7168-element vectors on one GPU")


def _prepare(calls, groups, num_tokens):
    device = calls[0]["norm_weight"].device
    steps = [_ScheduledLaunch() for _ in calls]
    if groups:
        # Groups do not overlap. Use the current group's stride, also at the tail.
        size = num_tokens * max(end - first for first, end, _ in groups)
        hidden = groups[0][2].shape[1]
        mix = torch.empty((size, hidden), dtype=torch.float32, device=device)
        stats = torch.empty((size, 2), dtype=torch.float32, device=device)
        for first, end, _ in groups:
            k = end - first
            rows = num_tokens * k
            steps[first - 1].workspace = (
                mix[:rows].view(num_tokens, k, hidden),
                stats[:rows].view(num_tokens, k, 2),
            )
    return steps, triton.runtime.driver.active.get_current_stream(device.index)


def _launch(kernel, grid, num_warps, *args, _step=None, _plan=None, **constexprs):
    """kernel[(grid,)](*args, **constexprs) through the Triton path's launch cache."""
    argv = args + tuple(constexprs[n] for n in kernel.arg_names[len(args) :])
    key = None
    if _ar._LAUNCH_CACHE_ENABLED:
        # What Triton specializes on: tensor specs, T as an int spec, the rest by value.
        key = (kernel, num_warps) + tuple(
            (
                _ar._tensor_spec(v)
                if isinstance(v, torch.Tensor)
                else _ar._int_spec(v) if n == "T" else v
            )
            for n, v in zip(kernel.arg_names, argv)
        )
    _ar._launch_attn_res(
        key, grid, argv, {"num_warps": num_warps}, kernel, kernel.arg_names
    )
    for saved in (_step, _plan):
        if saved is not None and key is not None:
            saved.save(key, grid, argv, kernel, num_warps)


@functools.lru_cache
def _config(key, T=0, residual_added=False, dense=False):
    """Reuse resolved settings across calls of one size. Treat them as read-only."""
    cfg = _table()
    if key == "ahead_k":
        return cfg[key]
    kind = (
        "plain" if key[0] == "n" else "consume" if key.startswith("cons") else "produce"
    )
    key = "h" if key[0] == "h" else key
    tuned = select_leq_config(cfg["default"], T, prefix="T_LEQ_").get(key, {})
    if residual_added:
        tuned = {
            **tuned,
            **select_leq_config(cfg["residual_added"], T, prefix="T_LEQ_").get(key, {}),
        }
    if dense:
        tuned = {**tuned, **select_leq_config(cfg["scheduled_n1b"], T, prefix="T_LEQ_")}
    return {**cfg[kind], **tuned}


def _out(prefix, quant_dtype, out=None, out_scale=None):
    """The call's output (and fp8 scale): the caller's buffers when given."""
    if out is None:
        out = torch.empty_like(
            prefix,
            dtype=quant_dtype or prefix.dtype,
            memory_format=torch.contiguous_format,
        )
    if quant_dtype is None:
        return out, None, 0.0
    if out_scale is None:
        out_scale = torch.empty(
            (prefix.shape[0], 1), device=prefix.device, dtype=torch.float32
        )
    return out, out_scale, float(torch.finfo(quant_dtype).max)


def _pieces(nch, chunk):
    ps, pw, start = [], [], 0
    for bit in reversed(range(nch.bit_length())):
        if nch >> bit & 1:
            ps.append(start)
            pw.append(chunk << bit)
            start += chunk << bit
    return ps, pw


def _block_tiles(num_blocks, hidden, nch, chunk, lds_max):
    nbp = triton.next_power_of_2(max(num_blocks, 1))
    bd = triton.next_power_of_2(hidden)
    if nbp * bd * 2 * 2 > lds_max // 2:
        return nbp, bd, _pieces(nch, chunk)
    return nbp, bd, ([0], [bd])


def _check(
    prefix,
    delta,
    blocks,
    weights,
    num_blocks,
    block_write_idx,
    quant_dtype,
    residual_added,
):
    T, H = prefix.shape
    dev = prefix.get_device()
    if not (
        prefix.stride(-1) == 1
        and blocks.dim() == 3
        and blocks.shape[0] >= T
        and blocks.shape[2] == H
        and blocks.stride(-1) == 1
        and blocks.stride(1) == H
        and blocks.get_device() == dev
    ):
        raise ValueError(
            "attn_res: blocks must be a row-major [T, B, H] tensor on the prefix device"
        )
    if delta is not None and not (
        delta.shape == prefix.shape
        and delta.stride(-1) == 1
        and delta.get_device() == dev
    ):
        raise ValueError(
            "attn_res: delta must be a row-major [T, H] tensor like prefix"
        )
    if not (
        0 <= num_blocks <= blocks.shape[1]
        and block_write_idx < blocks.shape[1]
        and (block_write_idx < 0 or block_write_idx >= num_blocks)
    ):
        raise ValueError(
            f"attn_res: num_blocks {num_blocks} / block_write_idx {block_write_idx} "
            f"out of range for {blocks.shape[1]} blocks"
        )
    if residual_added and delta is not None:
        raise ValueError("residual_added: pass delta=None")
    if quant_dtype not in (None, torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        raise ValueError(f"attn_res: unsupported quant_dtype {quant_dtype}")
    packed = []
    for w in weights:
        if w is not None:
            if w.numel() != H or w.get_device() != dev:
                raise ValueError(
                    f"attn_res: weights must have {H} elements on the prefix device"
                )
            if not w.is_contiguous():
                w = w.contiguous()
        packed.append(w)
    return packed


def attn_res_produce(
    prefix,
    delta,
    blocks,
    norm_weight,
    qk_weight,
    output_norm_weight,
    num_blocks,
    block_write_idx,
    eps,
    output_norm_eps,
    *,
    w_next=None,
    quant_dtype=None,
    store_prefix=True,
    residual_added=False,
    out=None,
    out_scale=None,
    launch=None,
    _step=None,
    _plan=None,
):
    """One call; with w_next [K, H] it also returns the mixtures [T, K, H] and stats [T, K, 2] of the next K calls."""
    norm_weight, qk_weight, output_norm_weight = _check(
        prefix,
        delta,
        blocks,
        (norm_weight, qk_weight, output_norm_weight),
        num_blocks,
        block_write_idx,
        quant_dtype,
        residual_added,
    )
    T, H = prefix.shape
    ahead = w_next is not None and w_next.shape[0] > 0
    assert not ahead or (
        num_blocks > 0 and w_next.dtype == torch.float32 and w_next.is_contiguous()
    )
    k = w_next.shape[0] if ahead else 0
    out, scale, qmax = _out(prefix, quant_dtype, out, out_scale)
    if ahead and _step is not None:
        mix, stats = _step.workspace
    else:
        mix = torch.empty(
            (T, k, H) if ahead else (1,), device=prefix.device, dtype=torch.float32
        )
        stats = torch.empty(
            (T, k, 2) if ahead else (1,), device=prefix.device, dtype=torch.float32
        )
    if launch is None:
        launch = _config(f"h{num_blocks}" if ahead else "produce", T, residual_added)
    nslot, num_warps, ctas_per_cu = launch["nslot"], launch["num_warps"], launch["cpc"]
    epl = 32 // num_warps
    chunk = 32 * epl * num_warps
    nch = triton.cdiv(H, chunk)
    lds_max = triton.runtime.driver.active.utils.get_device_properties(
        prefix.device.index
    )["max_shared_mem"]
    nbp, bd, (ps, pw) = _block_tiles(num_blocks, H, nch, chunk, lds_max)
    lds = (
        nslot
        * 2
        * ((1 + (delta is not None)) * bd + (nbp * sum(pw) if num_blocks else 0))
    )
    cpc = ctas_per_cu or max(1, min(4, lds_max // lds))
    cus = torch.cuda.get_device_properties(prefix.device).multi_processor_count
    ks = launch.get("ks", 1) if T * launch.get("ks", 1) <= cus else 1
    grid = min(T, cpc * cus) * ks
    _launch(
        _attn_res_produce_kernel,
        grid,
        num_warps,
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        out,
        scale,
        w_next if ahead else norm_weight,
        mix,
        stats,
        T,
        k,
        prefix.stride(0),
        0 if delta is None else delta.stride(0),
        blocks.stride(0),
        out.stride(0),
        eps,
        output_norm_eps,
        _step=_step,
        _plan=_plan,
        HIDDEN=H,
        NUM_BLOCKS=num_blocks,
        BLOCK_WRITE_IDX=max(block_write_idx, 0),
        HAS_DELTA=delta is not None,
        WRITE_BLOCK=block_write_idx >= 0,
        STORE_PREFIX=store_prefix,
        APPLY_OUTPUT_NORM=output_norm_weight is not None,
        QUANT_MAX=qmax,
        NBP=nbp,
        EPL=epl,
        C=chunk,
        NCH=nch,
        BD=bd,
        PS=tuple(ps),
        PW=tuple(pw),
        NSLOT=nslot,
        AHEAD=ahead,
        NUM_WARPS=num_warps,
        EARLY=launch.get("early", 0),
        UB=launch["ub"],
        KSPLIT=ks,
    )
    res = (out,) if scale is None else (out, scale)
    return res + ((mix, stats) if ahead else ())


def attn_res_consume(
    prefix,
    delta,
    blocks,
    mix,
    stats,
    norm_weight,
    qk_weight,
    output_norm_weight,
    block_write_idx,
    eps,
    output_norm_eps,
    *,
    quant_dtype=None,
    store_prefix=True,
    residual_added=False,
    out=None,
    out_scale=None,
    _step=None,
):
    """One call that reads one mixture row mix [T, H] and stats [T, 2] instead of the blocks."""
    norm_weight, qk_weight, output_norm_weight = _check(
        prefix,
        delta,
        blocks,
        (norm_weight, qk_weight, output_norm_weight),
        0,
        block_write_idx,
        quant_dtype,
        residual_added,
    )
    T, H = prefix.shape
    c = _config("consf" if quant_dtype is not None else "consb", T, residual_added)
    nslot, num_warps = c["nslot"], c["num_warps"]
    assert prefix.stride(-1) == 1 and (delta is None or delta.stride(-1) == 1)
    assert mix.shape == prefix.shape and mix.stride(-1) == 1 and stats.stride(-1) == 1
    out, scale, qmax = _out(prefix, quant_dtype, out, out_scale)
    epl = 32 // num_warps
    chunk = 32 * epl * num_warps
    assert H % chunk == 0
    nch = H // chunk
    ps, pw = _pieces(nch, chunk)
    pbd = triton.next_power_of_2(H)
    cpc = c["cpc"] if delta is not None else c["cpc_no_delta"]
    lds_max = triton.runtime.driver.active.utils.get_device_properties(
        prefix.device.index
    )["max_shared_mem"]
    assert cpc * nslot * ((1 + (delta is not None)) * 2 + 4) * pbd <= lds_max, "LDS"
    grid = min(
        T, cpc * torch.cuda.get_device_properties(prefix.device).multi_processor_count
    )
    _launch(
        _attn_res_consume_kernel,
        grid,
        num_warps,
        prefix,
        delta,
        blocks,
        mix,
        stats,
        norm_weight,
        qk_weight,
        output_norm_weight,
        out,
        scale,
        T,
        prefix.stride(0),
        0 if delta is None else delta.stride(0),
        blocks.stride(0),
        mix.stride(0),
        stats.stride(0),
        out.stride(0),
        eps,
        output_norm_eps,
        _step=_step,
        HIDDEN=H,
        BLOCK_WRITE_IDX=max(block_write_idx, 0),
        WRITE_BLOCK=block_write_idx >= 0,
        HAS_DELTA=delta is not None,
        STORE_PREFIX=store_prefix,
        APPLY_OUTPUT_NORM=output_norm_weight is not None,
        QUANT_MAX=qmax,
        EPL=epl,
        C=chunk,
        NCH=nch,
        PS=tuple(ps),
        PW=tuple(pw),
        NSLOT=nslot,
        PBD=pbd,
        NUM_WARPS=num_warps,
    )
    return out if scale is None else (out, scale)


@functools.lru_cache(maxsize=1024)
def _standalone_plan(device, T, depth):
    """Choose a dense single-call kernel. Keep the original reduction geometry."""
    cfg = _table()["standalone_bf16"]
    # Direct entries give inclusive row bounds. Pipelines also specify CTAs/CU.
    direct = cfg["direct"].get(str(depth))
    pipe = cfg["pipeline"].get(str(depth))
    use_direct = direct is not None and direct[0] <= T <= direct[1]
    if not use_direct and not (pipe is not None and pipe[0] <= T <= pipe[1]):
        return None
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    limit = triton.runtime.driver.active.utils.get_device_properties(device.index)[
        "max_shared_mem"
    ]
    if cus != cfg["cu_count"] or limit < cfg["min_lds"]:
        return None
    base = _config(f"n{depth}b", T)
    waves = base["num_warps"]
    if waves != (4 if depth <= 2 else 8):
        return None
    if depth == 1:
        if base["kernel"] != "produce" or base.get("ks", 1) != 1:
            return None
    elif base["kernel"] != "plain" or base["nslot"] != 2:
        return None
    nbp, bd, (ps, pw) = _block_tiles(depth, 7168, 7, 1024, limit)
    params = {"DEPTH": depth, "NBP": nbp, "WAVES": waves}
    if use_direct:
        return _attn_res_direct, T, waves, params
    slots = 1 if depth == 1 else 2
    if 2 * slots * (2 * bd + nbp * sum(pw)) + 1024 > limit:
        return None
    grid = min(T, cus * pipe[2])
    lo, hi = cfg["balance_deep"]
    if depth > 4 and lo <= T <= hi:
        # Keep the iteration count and distribute the last rows more evenly.
        grid = triton.cdiv(T, triton.cdiv(T, grid))
    params.update(PS=tuple(ps), PW=tuple(pw))
    return _attn_res_pipeline, grid, waves, params


def attn_res(
    prefix,
    delta,
    blocks,
    norm_weight,
    qk_weight,
    output_norm_weight,
    num_blocks,
    block_write_idx,
    eps,
    output_norm_eps,
    *,
    quant_dtype=None,
    store_prefix=True,
    residual_added=False,
    out=None,
    out_scale=None,
    _step=None,
):
    """One AttnRes call. Returns out, or (out, scale) with quant_dtype."""
    plan = None
    if (
        _step is None
        and quant_dtype is None
        and out is None
        and out_scale is None
        and _ar._LAUNCH_CACHE_ENABLED
    ):
        weights = (norm_weight, qk_weight, output_norm_weight)
        key = _plan_key(
            (prefix, delta, blocks, *weights),
            num_blocks,
            block_write_idx,
            eps,
            output_norm_eps,
            store_prefix,
            residual_added,
        )
        plan = _PLANS.get(key)
        if plan is not None:
            return plan.replay(prefix, delta, blocks, *weights)
        if all(w is None or w.is_contiguous() for w in weights):
            plan = _Plan(key)
    T, H = prefix.shape
    if T == 0:
        out, scale, _ = _out(prefix, quant_dtype, out, out_scale)
        return out if scale is None else (out, scale)
    # Prepared schedules have their own replay ABI and one-block producer.
    if (
        _step is None
        and quant_dtype is None
        and not residual_added
        and block_write_idx < 0
        and store_prefix
        and delta is not None
        and H == 7168
        and (dense := _standalone_plan(prefix.device, T, num_blocks)) is not None
        and blocks.ndim == 3
        and blocks.shape[1] == 8
        and prefix.is_contiguous()
        and delta.is_contiguous()
        and blocks.is_contiguous()
        and prefix.dtype == delta.dtype == blocks.dtype == torch.bfloat16
        and norm_weight is not None
        and qk_weight is not None
        and output_norm_weight is not None
        and norm_weight.dtype
        == qk_weight.dtype
        == output_norm_weight.dtype
        == torch.bfloat16
        and (
            out is None
            or (
                out.shape == prefix.shape
                and out.is_contiguous()
                and out.dtype == prefix.dtype
                and out.device == prefix.device
            )
        )
    ):
        weights = _check(
            prefix,
            delta,
            blocks,
            (norm_weight, qk_weight, output_norm_weight),
            num_blocks,
            block_write_idx,
            quant_dtype,
            residual_added,
        )
        out, _, _ = _out(prefix, None, out)
        kernel, grid, waves, params = dense
        _launch(
            kernel,
            grid,
            waves,
            prefix,
            delta,
            blocks,
            *weights,
            out,
            T,
            eps,
            output_norm_eps,
            _plan=plan,
            **params,
        )
        return out
    dense = (
        _step is not None
        and num_blocks == 1
        and quant_dtype is None
        and delta is not None
        and block_write_idx < 0
        and store_prefix
        and output_norm_weight is not None
        and prefix.is_contiguous()
        and delta.is_contiguous()
        and blocks.is_contiguous()
        and blocks.shape[1] == 8
        and (out is None or (out.shape == prefix.shape and out.is_contiguous()))
        and blocks.shape[0] == T
        and delta.dtype == prefix.dtype
        and H == 7168
    )
    c = _config(
        f"n{num_blocks}{'f' if quant_dtype is not None else 'b'}",
        T,
        residual_added,
        dense,
    )
    nslot, early, ub, num_warps, cpc = (
        c["nslot"],
        c["early"],
        c["ub"],
        c["num_warps"],
        c["cpc"],
    )
    if c["kernel"] == "produce":
        res = attn_res_produce(
            prefix,
            delta,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks,
            block_write_idx,
            eps,
            output_norm_eps,
            quant_dtype=quant_dtype,
            store_prefix=store_prefix,
            residual_added=residual_added,
            launch=c,
            _step=_step,
            _plan=plan,
            out=out,
            out_scale=out_scale,
        )
        return res[0] if quant_dtype is None else res
    norm_weight, qk_weight, output_norm_weight = _check(
        prefix,
        delta,
        blocks,
        (norm_weight, qk_weight, output_norm_weight),
        num_blocks,
        block_write_idx,
        quant_dtype,
        residual_added,
    )
    out, scale, qmax = _out(prefix, quant_dtype, out, out_scale)
    epl = 32 // num_warps
    chunk = 32 * epl * num_warps
    nch = triton.cdiv(H, chunk)
    lds_max = triton.runtime.driver.active.utils.get_device_properties(
        prefix.device.index
    )["max_shared_mem"]
    nbp, bd, (ps, pw) = _block_tiles(num_blocks, H, nch, chunk, lds_max)
    lds = (
        nslot
        * 2
        * ((1 + (delta is not None)) * bd + (nbp * sum(pw) if num_blocks else 0))
    )
    cpc = cpc or max(1, min(4, lds_max // lds))
    grid = min(
        T, cpc * torch.cuda.get_device_properties(prefix.device).multi_processor_count
    )
    _launch(
        _attn_res_kernel,
        grid,
        num_warps,
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        out,
        scale,
        T,
        prefix.stride(0),
        0 if delta is None else delta.stride(0),
        blocks.stride(0),
        out.stride(0),
        eps,
        output_norm_eps,
        _step=_step,
        _plan=plan,
        HIDDEN=H,
        NUM_BLOCKS=num_blocks,
        BLOCK_WRITE_IDX=max(block_write_idx, 0),
        HAS_DELTA=delta is not None,
        WRITE_BLOCK=block_write_idx >= 0,
        STORE_PREFIX=store_prefix,
        APPLY_OUTPUT_NORM=output_norm_weight is not None,
        QUANT_MAX=qmax,
        NBP=nbp,
        EPL=epl,
        C=chunk,
        NCH=nch,
        BD=bd,
        PS=tuple(ps),
        PW=tuple(pw),
        NSLOT=nslot,
        NUM_WARPS=num_warps,
        EARLY=early,
        UB=ub,
    )
    return out if scale is None else (out, scale)


def attn_res_fwd(
    query, residuals, rms_weight, output_rms_weight, rms_eps, *, hidden=7168
):
    """fusions.attn_res_fwd, packed layout. Returns None for inputs these kernels do not serve."""
    if not (
        isinstance(residuals, torch.Tensor)
        and residuals.dim() >= 3
        and residuals.is_contiguous()
    ):
        return None
    L, D = residuals.shape[-2:]
    if not (
        residuals.is_cuda
        and residuals.dtype == torch.bfloat16
        and D == hidden == query.numel()
        and L <= 9
    ):
        return None
    x = residuals.view(-1, L, D)
    onw = None if output_rms_weight is None else output_rms_weight.flatten()
    out = attn_res(
        x[:, L - 1],
        None,
        x,
        rms_weight.flatten(),
        query.flatten(),
        onw,
        L - 1,
        -1,
        rms_eps,
        rms_eps,
        store_prefix=False,
    )
    return out.view(residuals.shape[:-2] + (D,))


def attn_res_gate(
    prefix, blocks, score_weight, eps, output_rms_weight, output_rms_eps, *, hidden=7168
):
    """fusions.attn_res_gate without add, close_block or quant. Returns None for inputs these kernels do not serve."""
    if not (
        prefix.dim() == 2
        and blocks.dim() == 3
        and prefix.stride(-1) == blocks.stride(-1) == 1
    ):
        return None
    if not (
        prefix.is_cuda
        and prefix.dtype == blocks.dtype == torch.bfloat16
        and prefix.shape[-1] == hidden
    ):
        return None
    if blocks.stride(-2) != hidden or blocks.shape[-2] > 8:
        return None
    args = (
        prefix,
        None,
        blocks,
        score_weight.flatten(),
        None,
        output_rms_weight,
        blocks.shape[-2],
        -1,
        eps,
    )
    return attn_res(*args, output_rms_eps, store_prefix=False)


def attn_res_schedule(calls, use_ahead=True, *, residual_added=False, num_tokens=None):
    """Mix-ahead plan and state for one model forward; pass it to attn_res_inplace with each call's index."""
    if num_tokens is not None:
        _check_schedule(calls, num_tokens)
    ahead_k = {int(n): k for n, k in _config("ahead_k").items()}
    role, src, groups, i = ["plain"] * len(calls), [None] * len(calls), [], 0
    while i < len(calls):
        n, eps, j = calls[i]["n"], calls[i]["eps"], i
        while j < len(calls) and (calls[j]["n"], calls[j]["eps"]) == (n, eps):
            j += 1
        for g in (
            range(i, j, ahead_k.get(n, 0) + 1) if use_ahead and n in ahead_k else ()
        ):
            e = min(j, g + ahead_k[n] + 1)
            if e - g >= 2:
                role[g], src[g] = "produce", (len(groups), -1)
                w = [
                    calls[c]["norm_weight"].float() * calls[c]["qk_weight"].float()
                    for c in range(g + 1, e)
                ]
                groups.append((g + 1, e, torch.stack(w).contiguous()))
                for c in range(g + 1, e):
                    role[c], src[c] = "consume", (len(groups) - 1, c - g - 1)
        i = j
    keys = [
        (
            c["n"],
            c["block_write_idx"],
            c["quant_dtype"],
            c["eps"],
            c["output_norm_eps"],
            c["store_prefix"],
            residual_added,
            c["norm_weight"].data_ptr(),
            c["qk_weight"].data_ptr(),
            (
                None
                if c["output_norm_weight"] is None
                else c["output_norm_weight"].data_ptr()
            ),
        )
        for c in calls
    ]
    prepared = None if num_tokens is None else _prepare(calls, groups, num_tokens)
    return {
        "prepared": prepared,
        "num_tokens": num_tokens,
        "calls": calls,
        "keys": keys,
        "residual_added": residual_added,
        "role": role,
        "src": src,
        "groups": groups,
        "mix": {},
        "last": -1,
    }


def attn_res_inplace(
    prefix,
    delta,
    blocks,
    norm_weight,
    qk_weight,
    output_norm_weight,
    num_blocks,
    block_write_idx,
    eps,
    output_norm_eps,
    *,
    quant_dtype=None,
    store_prefix=True,
    residual_added=False,
    out=None,
    out_scale=None,
    schedule=None,
    call_idx=None,
    hidden=7168,
):
    """In-place AttnRes call, through the schedule when it names this call. None for unsupported inputs."""
    if not (
        prefix.is_cuda
        and prefix.dtype == blocks.dtype == torch.bfloat16
        and prefix.shape[-1] == hidden
    ):
        return None
    if num_blocks > 8:
        return None
    i = call_idx
    c = (
        schedule["calls"][i]
        if schedule is not None and i is not None and 0 <= i < len(schedule["calls"])
        else None
    )
    if c is not None and schedule["keys"][i] != (
        num_blocks,
        block_write_idx,
        quant_dtype,
        eps,
        output_norm_eps,
        store_prefix,
        residual_added,
        norm_weight.data_ptr(),
        qk_weight.data_ptr(),
        None if output_norm_weight is None else output_norm_weight.data_ptr(),
    ):
        c = None
    if c is None:
        if schedule is not None:
            schedule["mix"].clear()
        args = (
            prefix,
            delta,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks,
            block_write_idx,
        )
        return attn_res(
            *args,
            eps,
            output_norm_eps,
            quant_dtype=quant_dtype,
            store_prefix=store_prefix,
            residual_added=residual_added,
            out=out,
            out_scale=out_scale,
        )
    if i <= schedule["last"]:
        schedule["mix"].clear()
    schedule["last"] = i
    T = prefix.shape[0]
    role, src, groups = schedule["role"], schedule["src"], schedule["groups"]
    r = role[i]
    if r == "consume":
        g, s = src[i]
        ent = schedule["mix"].get(g)
        if ent is None or ent[2] != blocks.data_ptr() or ent[3] != T:
            r = "plain"
    step = None
    if T == schedule.get("num_tokens") and r == role[i]:
        steps, stream = schedule["prepared"]
        if (
            triton.runtime.driver.active.get_current_stream(prefix.get_device())
            != stream
        ):
            raise ValueError("use the stream that created the AttnRes schedule")
        step = steps[i]
        if _ar._LAUNCH_CACHE_ENABLED and step.launch is not None:
            out, scale, _ = _out(prefix, quant_dtype, out, out_scale)
            if step.replay(prefix, delta, blocks, out, scale):
                if r == "produce":
                    schedule["mix"][src[i][0]] = (*step.workspace, blocks.data_ptr(), T)
                elif r == "consume" and s == ent[0].shape[1] - 1:
                    del schedule["mix"][g]
                return out if scale is None else (out, scale)
            out_scale = scale

    w = (c["norm_weight"], c["qk_weight"], c["output_norm_weight"])
    kw = {
        "quant_dtype": c["quant_dtype"],
        "store_prefix": c["store_prefix"],
        "residual_added": schedule["residual_added"],
        "out": out,
        "out_scale": out_scale,
        "_step": step,
    }
    args = (c["block_write_idx"], c["eps"], c["output_norm_eps"])
    if r == "plain":
        out = attn_res(prefix, delta, blocks, *w, c["n"], *args, **kw)
    elif r == "produce":
        g = src[i][0]
        res = attn_res_produce(
            prefix, delta, blocks, *w, c["n"], *args, w_next=groups[g][2], **kw
        )
        schedule["mix"][g] = (res[-2], res[-1], blocks.data_ptr(), T)
        out = res[0] if c["quant_dtype"] is None else (res[0], res[1])
    else:
        mix, stats = ent[0], ent[1]
        out = attn_res_consume(
            prefix, delta, blocks, mix[:, s], stats[:, s], *w, *args, **kw
        )
        if s == mix.shape[1] - 1:
            del schedule["mix"][g]
    return out
