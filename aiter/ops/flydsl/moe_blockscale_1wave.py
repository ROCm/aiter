# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Launch wrappers of the gfx950 FP8 blockscale (``QuantType.per_1x128``) MoE
stages in ``kernels/moe_blockscale_1wave.py``.

A tuned row names a stage ``flydsl_moe{1,2}_blockscale_1w_{16 RT}x{16 NI}``;
the two stages are independent, so a row may pair one of them with the CK
kernel of the other stage (they share ``moe_sorting``'s ``block_m``). The
calling convention is ``ck_moe_stage1`` / ``ck_moe_stage2``'s: sorted ids of
``moe_sorting``, weights in the ``shuffle_weight(layout=(16, 16))`` layout,
fp32 scales per 1x128 activation block and per 128x128 weight block.
"""

import functools
import re

import torch
from torch import Tensor

from .aot_launch import aot_factory

# (RT, NI) of the tiles a row may name, by stage
TILES = {
    1: ((1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (4, 1)),
    2: ((1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (4, 1), (4, 2)),
}
_NAME = re.compile(r"flydsl_moe([12])_blockscale_1w_(\d+)x(\d+)")
_FP8_STORAGE = (torch.float8_e4m3fn, torch.int8, torch.uint8)
# torch.set_default_device (ATOM's ModelRunner, the MoE tuner) installs a
# torch-function mode, and every tensor attribute read then passes its Python
# hook (about 0.6 us each on MI355X, 20 us of a stage launch). The stages create
# no tensor on a device of their choosing, so they run outside it.
_no_torch_function_mode = torch._C.DisableTorchFunction


def kernel_name(stage: int, rt: int, ni: int) -> str:
    return f"flydsl_moe{stage}_blockscale_1w_{16 * rt}x{16 * ni}"


def parse_kernel_name(name) -> tuple[int, int, int] | None:
    """``(stage, RT, NI)`` of a tuned kernel name, None for any other name."""
    m = _NAME.fullmatch(name) if isinstance(name, str) else None
    if m is None:
        return None
    stage, rows, cols = (int(g) for g in m.groups())
    if rows % 16 or cols % 16 or (rows // 16, cols // 16) not in TILES[stage]:
        return None
    return stage, rows // 16, cols // 16


def unsupported_reason(
    name, stage: int, *, model_dim: int, inter_dim: int, block_m: int
) -> str | None:
    """Why ``name`` cannot run this stage of a per_1x128 FP8 g1u1 SiLU MoE
    with these widths and this sort block; None when it can."""
    parsed = parse_kernel_name(name)
    if parsed is None or parsed[0] != stage:
        return f"{name!r} is not a blockscale 1-wave stage-{stage} kernel"
    rt = parsed[1]
    if model_dim % 128 or inter_dim % 128:
        return (
            f"model_dim={model_dim} and inter_dim={inter_dim} must be multiples of 128"
        )
    if block_m % (16 * rt):
        return f"sort block_m={block_m} is not a multiple of the tile's {16 * rt} rows"
    weight_rows, k = (
        (2 * inter_dim, model_dim) if stage == 1 else (model_dim, inter_dim)
    )
    if weight_rows * k >= 2**31:
        return "one expert's weight must be below 2 GB"
    return None


@aot_factory("moe_blockscale_1wave")
@functools.lru_cache(maxsize=1024)
def _launcher(
    stage: int,
    rt: int,
    ni: int,
    n: int,
    k: int,
    block_m: int,
    doweight: bool,
    clamp: bool,
    device: torch.device,
):
    # The device keeps one launcher per device on the JIT path; on disk the
    # entry is shared by every device.
    from .kernels.moe_blockscale_1wave import compile_moe_blockscale_1wave

    return compile_moe_blockscale_1wave(
        stage=stage,
        RT=rt,
        NI=ni,
        N=n,
        K=k,
        block_m=block_m,
        doweight=doweight,
        clamp=clamp,
    )


def _check(cond: bool, what: str) -> None:
    if not cond:
        raise ValueError(f"FlyDSL blockscale MoE: {what}")


_run_compiled = None
_current_stream_arg = None
# (stage, kernel name, N, K, sort block_m, route weights, clamp, device) ->
# (launch handle, rows of a tile) of the stage calls this process has checked.
# A small-token stage is host bound, so a call like one of them repeats only the
# checks of its tensors.
_HANDLES: dict = {}


def _handle(stage, name, n, k, block_m, doweight, clamp, device):
    """Launch handle and tile rows of a stage call, after the checks that depend
    on the kernel and the widths alone."""
    parsed = parse_kernel_name(name)
    _check(
        parsed is not None and parsed[0] == stage,
        f"not a stage-{stage} kernel: {name!r}",
    )
    _, rt, ni = parsed
    _check(
        block_m is not None and int(block_m) % (16 * rt) == 0,
        f"sort block_m={block_m} does not fit {name}",
    )
    _check(k % 128 == 0 and n % 128 == 0, "widths must be multiples of 128")
    handle = _launcher.lazy(stage, rt, ni, n, k, int(block_m), doweight, clamp, device)
    return handle, 16 * rt


def _explain(a, a_scale, w, w_scale, out, sorted_token_ids, sorted_expert_ids, k):
    """Raise for the first operand rule a stage call breaks."""
    _check(
        a.dtype in _FP8_STORAGE and w.dtype in _FP8_STORAGE,
        "activations and weights must be FP8",
    )
    _check(out.dtype == torch.bfloat16, "the output must be BF16")
    _check(
        a_scale is not None and a_scale.dtype == torch.float32,
        "the activation scale must be FP32",
    )
    _check(
        w_scale is not None and w_scale.dtype == torch.float32,
        "the weight scale must be FP32",
    )
    _check(
        a_scale.nelement() == a.nelement() // 128,
        "the activation scale must hold one value per 1x128 block",
    )
    _check(
        w_scale.nelement() == w.shape[0] * (w.shape[1] // 128) * (k // 128),
        "the weight scale must hold one value per 128x128 block",
    )
    for t in (a, w, out, sorted_token_ids, sorted_expert_ids):
        _check(t.is_contiguous(), "tensors must be contiguous")
    raise ValueError("FlyDSL blockscale MoE: unsupported operands")


def _launch(
    stage,
    name,
    a,
    a_scale,
    w,
    w_scale,
    out,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    sorted_weights,
    topk,
    block_m,
    tokens,
    n,
    k,
    limit,
):
    global _run_compiled, _current_stream_arg
    if _run_compiled is None:
        from .kernels import tensor_shim

        _current_stream_arg = tensor_shim.current_stream_arg
        _run_compiled = tensor_shim._run_compiled
    device = a.device
    doweight = sorted_weights is not None
    clamp = stage == 1 and bool(limit)
    key = (stage, name, n, k, block_m, doweight, clamp, device)
    known = _HANDLES.get(key)
    if known is None:
        known = _HANDLES[key] = _handle(*key)
    handle, tile_rows = known
    if not (
        a.dtype in _FP8_STORAGE
        and w.dtype in _FP8_STORAGE
        and out.dtype is torch.bfloat16
        and a_scale is not None
        and a_scale.dtype is torch.float32
        and w_scale is not None
        and w_scale.dtype is torch.float32
        and a_scale.nelement() == a.nelement() // 128
        and w_scale.nelement() == w.shape[0] * (w.shape[1] // 128) * (k // 128)
        and a.is_contiguous()
        and w.is_contiguous()
        and out.is_contiguous()
        and sorted_token_ids.is_contiguous()
        and sorted_expert_ids.is_contiguous()
    ):
        _explain(a, a_scale, w, w_scale, out, sorted_token_ids, sorted_expert_ids, k)
    if not a_scale.is_contiguous():
        a_scale = a_scale.contiguous()
    if not w_scale.is_contiguous():
        w_scale = w_scale.contiguous()
    rows = sorted_token_ids.shape[0]
    args = (
        a.data_ptr(),
        a_scale.data_ptr(),
        w.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        sorted_token_ids.data_ptr(),
        sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(),
        sorted_weights.data_ptr() if doweight else 0,
        int(tokens),
        int(topk),
        rows,
        sorted_expert_ids.shape[0],
        float(limit) if clamp else 0.0,
        (rows + tile_rows - 1) // tile_rows,
    )
    if torch.cuda.current_device() != device.index:
        with torch.cuda.device(device):
            _run_compiled(handle, *args, _current_stream_arg(device))
    else:
        _run_compiled(handle, *args, _current_stream_arg(device))


def moe_blockscale_stage1(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    kernelName: str = "",
    w1_scale: Tensor | None = None,
    a1_scale: Tensor | None = None,
    block_m: int | None = None,
    sorted_weights: Tensor | None = None,
    swiglu_limit: float | None = None,
) -> Tensor:
    """``out[token, slot] = silu(gate) * up`` of every routed (token, slot):
    ``hidden_states`` [tokens, model_dim] FP8, ``w1`` [experts, 2 inter_dim,
    model_dim], ``out`` [tokens, topk, inter_dim] BF16. ``sorted_weights``
    multiplies gate and up by the route weight; ``swiglu_limit`` bounds the
    gate above and the up value on both sides. Returns ``out``."""
    with _no_torch_function_mode():
        _check(
            hidden_states.ndim == 2 and w1.ndim == 3,
            "stage 1 takes [tokens, K] and [experts, 2 N, K]",
        )
        tokens, k = hidden_states.shape
        n = w1.shape[1] // 2
        _check(
            w1.shape[2] == k and w1.shape[1] == 2 * n,
            "w1 must be [experts, 2 inter_dim, model_dim]",
        )
        _check(
            out.nelement() == tokens * topk * n,
            "out must be [tokens, topk, inter_dim]",
        )
        _launch(
            1,
            kernelName,
            hidden_states,
            a1_scale,
            w1,
            w1_scale,
            out,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
            sorted_weights,
            topk,
            block_m,
            tokens,
            n,
            k,
            swiglu_limit,
        )
    return out


def moe_blockscale_stage2(
    inter_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    kernelName: str = "",
    w2_scale: Tensor | None = None,
    a2_scale: Tensor | None = None,
    block_m: int | None = None,
    sorted_weights: Tensor | None = None,
) -> Tensor:
    """Adds every route's ``w2[expert] @ inter_states[token, slot]`` (times its
    route weight with ``sorted_weights``) to ``out[token]``: ``inter_states``
    [tokens, topk, inter_dim] FP8, ``w2`` [experts, model_dim, inter_dim],
    ``out`` [tokens, model_dim] BF16, zeroed by the caller. Returns ``out``."""
    with _no_torch_function_mode():
        _check(
            w2.ndim == 3 and out.ndim == 2,
            "stage 2 takes [experts, N, K] and out [tokens, N]",
        )
        tokens, n = out.shape
        k = w2.shape[2]
        _check(w2.shape[1] == n, "w2 must be [experts, model_dim, inter_dim]")
        _check(
            inter_states.nelement() == tokens * topk * k,
            "inter_states must be [tokens, topk, inter_dim]",
        )
        _launch(
            2,
            kernelName,
            inter_states,
            a2_scale,
            w2,
            w2_scale,
            out,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
            sorted_weights,
            topk,
            block_m,
            tokens,
            n,
            k,
            None,
        )
    return out
