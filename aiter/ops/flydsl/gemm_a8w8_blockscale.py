# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Aiter adapter for the FlyDSL FP8 blockscale kernels (kernels/blockscale_8wave):
plans each launch, compiles one launcher per plan, and owns split-K's
workspace and tickets."""

import dataclasses
import functools

import torch
from torch import Tensor

from ...jit.utils.build_targets import torch_processor_count_to_cu
from ...utility.graph_alloc import capture_scoped_cache, persistent_alloc
from .aot_launch import aot_factory
from .gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    kernel_fits_shape,
    kernelInstance,
    kernels_by_name,
)
from .kernels.blockscale_8wave.plan import (
    TICKET_HALF,
    Plan,
    SkinnyPlan,
    plan_fits,
    plan_gemm,
    split_ws_bytes,
)


@functools.cache
def _device_target(device: torch.device) -> tuple[str, int]:
    props = torch.cuda.get_device_properties(device)
    gfx = props.gcnArchName.split(":", 1)[0]
    return gfx, torch_processor_count_to_cu(gfx, props.multi_processor_count)


def is_supported(XQ: Tensor, WQ: Tensor, Out: Tensor, preshuffle_b: bool) -> bool:
    """Whether this backend can honor the call; tuned dispatch asserts this."""
    if XQ.ndim != 2 or WQ.ndim != 2 or Out.ndim != 2:
        return False
    M, K = XQ.shape
    N = WQ.shape[0]
    if WQ.shape[1] != K or tuple(Out.shape) != (M, N):
        return False
    if not XQ.is_cuda or WQ.device != XQ.device or Out.device != XQ.device:
        return False
    fp8_storage = (torch.float8_e4m3fn, torch.int8, torch.uint8)
    if XQ.dtype not in fp8_storage or WQ.dtype not in fp8_storage:
        return False
    if Out.dtype not in (torch.bfloat16, torch.float16):
        return False
    gfx, cu_num = _device_target(XQ.device)
    # An empty batch (M = 0, e.g. an idle data-parallel rank) launches nothing,
    # so it is supported wherever (N, K) is.
    return kernel_fits_shape(kernelInstance(preshuffle_b), max(M, 1), N, K, gfx, cu_num)


def _prepare_scales(
    x_scale: Tensor,
    w_scale: Tensor,
    M: int,
    N: int,
    K: int,
    preshuffle_b: bool,
) -> tuple[Tensor, Tensor]:
    """Normalize existing aiter scale contracts to the kernel's physical layout."""
    KB = K // 128
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        raise ValueError("FlyDSL blockscale requires FP32 scales")
    if tuple(w_scale.shape) != ((N + 127) // 128, KB):
        raise ValueError("w_scale must have shape (ceil(N / 128), K / 128)")
    if x_scale.nelement() != M * KB:
        raise ValueError("x_scale tensor must have the correct number of elements")
    # The kernel reads x_scale as [K/128, M] memory. Plain B passes (M, K/128)
    # row-major, transposed here. Preshuffled B passes it already transposed:
    # as contiguous memory (any view), or as SGLang's (M, K/128) view with
    # stride (1, M). A contiguous row-major (M, K/128) x_scale with preshuffled
    # B cannot be told apart and gives wrong results.
    if not preshuffle_b:
        x_scale = x_scale.view(M, KB)
        x_scale = x_scale.transpose(0, 1).contiguous()
    elif x_scale.shape == (M, KB) and x_scale.stride() == (1, M):
        x_scale = x_scale.T.contiguous()
    elif not x_scale.is_contiguous():
        raise ValueError(
            "preshuffle x_scale must be contiguous [K/128, M] bytes "
            "or an (M, K/128) view with stride (1, M)"
        )
    sa = x_scale.view(-1)
    return sa, w_scale.contiguous().view(-1)


class _Tickets:
    """Split-K tickets of one stream and the half its next launch counts on.

    Every launch leaves the half it counted on zero (the last arrival resets
    each ticket) and zeroes the other, so a launch interrupted mid-way leaves
    stale counts only in the half the next launch zeroes.
    """

    def __init__(self, device: torch.device):
        self.buf = torch.zeros(2 * TICKET_HALF, dtype=torch.int32, device=device)
        self.par = 0

    def next_half(self) -> int:
        par, self.par = self.par, self.par ^ 1
        return par


@capture_scoped_cache
def _split_tickets(device: torch.device, stream: torch.cuda.Stream) -> _Tickets:
    # Per stream: launches on one stream are ordered, so they share tickets.
    # A captured graph keeps its capture stream's tickets and half, but
    # replays on the caller's stream: replaying it concurrently with split-K
    # launches on its capture stream (eager or another replay) races on them.
    # Never evicted: a captured graph may point at them.
    with persistent_alloc(device):
        return _Tickets(device)


_PLAN_TYPES = {cls.__name__: cls for cls in (Plan, SkinnyPlan)}


def _plan_key(plan: Plan | SkinnyPlan) -> tuple:
    # The AOT cache keys its disk entries by the factory's arguments, which
    # must be plain values: a dataclass would keep the launch on the JIT path.
    return (type(plan).__name__, *dataclasses.astuple(plan))


@aot_factory("gemm_a8w8_blockscale")
@functools.lru_cache(maxsize=1024)
def _compile_gemm(
    N: int,
    K: int,
    kernel_name: str,
    device: torch.device,
    out_dtype: torch.dtype,
    plan_key: tuple,
):
    from .kernels.blockscale_8wave.skinny import compile_gemm_fp8_skinny
    from .kernels.blockscale_8wave.tile import compile_gemm_fp8_8wave

    # The output tensor specializes the epilogue and the plan the kernel. Keep
    # separate launchers since each caches the first typed CompiledFunction it
    # compiles.
    kind, *fields = plan_key
    plan = _PLAN_TYPES[kind](*fields)
    ki = kernels_by_name[kernel_name]
    if isinstance(plan, SkinnyPlan):
        launch = compile_gemm_fp8_skinny(N, K, ki.preshuffle_b, plan)
    else:
        launch = compile_gemm_fp8_8wave(N, K, preshuffle_b=ki.preshuffle_b, plan=plan)
    # The kernels' schedules were tuned at opt_level 2.
    launch.compile_hints["opt_level"] = 2
    # LLVM's loop strength reduction slows this kernel's K loop by ~1% on MI355X.
    launch.compile_hints["llvm_options"]["disable-lsr"] = True
    return launch


def run_gemm_a8w8_blockscale(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    preshuffle_b: bool = False,
    plan: Plan | SkinnyPlan | None = None,
) -> Tensor:
    """Run the named candidate into ``Out``; never silently benchmark a fallback.

    Plain B: XQ[M,K], WQ[N,K], row-major x_scale[M,K/128].
    Preshuffled B: shuffle_weight(WQ, (16,16)) and column-major x_scale.
    Both use w_scale[ceil(N/128),K/128] and BF16/FP16 output on gfx950.
    plan (tests and benchmarks): run this plan instead of the planner's.
    """
    ki = kernels_by_name.get(kernel_name)
    if ki is None:
        raise ValueError(f"Unknown FlyDSL blockscale kernel: {kernel_name!r}")
    if ki.preshuffle_b != preshuffle_b:
        raise ValueError("FlyDSL blockscale kernelName does not match the B layout")
    if not is_supported(XQ, WQ, Out, preshuffle_b):
        raise ValueError("Unsupported gfx, shape or dtype for FlyDSL blockscale")
    if x_scale.device != XQ.device or w_scale.device != XQ.device:
        raise ValueError("FlyDSL blockscale scales must be on the input device")

    M, K = XQ.shape
    N = WQ.shape[0]
    if M == 0:
        return Out
    if plan is None:
        plan = plan_gemm(M, N, K, preshuffle_b)
    elif not plan_fits(plan, M, N, K, preshuffle_b):
        raise ValueError(f"FlyDSL blockscale {plan} does not fit {(M, N, K)}")

    import flydsl.expr as fx

    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    with torch.cuda.device(XQ.device):
        sa, sb = _prepare_scales(x_scale, w_scale, M, N, K, preshuffle_b)
        out_contiguous = Out.contiguous()
        out_type = fx.BFloat16 if Out.dtype == torch.bfloat16 else fx.Float16
        # Only Out's dtype and the plan vary the launch arguments, so the
        # compile arguments determine the launcher's argument signature. The
        # device keeps one launcher per device on the JIT path; on disk the
        # entry is shared by every device.
        launch = _compile_gemm.lazy(
            N, K, kernel_name, XQ.device, Out.dtype, _plan_key(plan)
        )
        # Keep matrix dimensions separate in the launch ABI: flattening a
        # >2**31-element matrix overflows a dynamic i32 FlyDSL extent.
        args = [
            ptr_arg(XQ.contiguous()),
            ptr_arg(WQ.contiguous()),
            ptr_arg(out_contiguous, out_type),
            ptr_arg(sa, fx.Float32),
            ptr_arg(sb, fx.Float32),
            M,
        ]
        if isinstance(plan, Plan) and plan.splits > 1:
            # Fully written before it is read: per launch from the caching
            # allocator (a graph's private pool under capture).
            ws = torch.empty(
                split_ws_bytes(plan, M, N) // 4,
                dtype=torch.float32,
                device=XQ.device,
            )
            stream = torch.cuda.current_stream(XQ.device)
            tickets = _split_tickets(XQ.device, stream)
            args += [
                ptr_arg(ws, fx.Float32),
                ptr_arg(tickets.buf, fx.Int32),
                tickets.next_half(),
            ]
            args.append(fx.Stream(stream))
        else:
            args.append(current_stream_arg(XQ.device))
        _run_compiled(launch, *args)
        if out_contiguous is not Out:
            Out.copy_(out_contiguous)
    return Out
