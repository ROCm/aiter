# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import importlib.util
import math
import operator
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.library import Library

from aiter import logger

from ..jit.core import (
    AITER_CONFIGS,
    AITER_LOG_TUNED_CONFIG,
    compile_ops,
)
from ..jit.utils.asm_guard import require_gfx1250_asm
from ..jit.utils.build_targets import base_gfx_arch, is_gfx1250_family
from ..jit.utils.chip_info import get_cu_num
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..jit.utils.torch_guard import torch_compile_guard
from ..ops.gemm_op_common import (
    find_padded_m_row,
    get_padded_m,
    mxscale_w_scale_block,
    warm_up_tuned_shape,
    with_mxscale_w_scale_block,
)
from ..plugin import route as _route
from ..utility import dtypes
from ..utility.graph_alloc import capture_scoped_cache, persistent_alloc
from .mxfp8fp4gemm_common import (
    _MXFP8_GEMM_CONFIG_KEYS,
    get_mxfp8_asm_dir,
    get_mxfp8_config_file,
    mxfp8_compile_guard,
)

aiter_lib = Library("aiter", "FRAGMENT")


# Arches whose prebuilt HIP CK blockscale modules ship matching code objects.
# Other arches (e.g. gfx1201) SIGSEGV uncatchably at kernel launch, so gate
# before the HIP call rather than try/except. Extend when prebuilts add archs.
_BLOCKSCALE_HIP_PREBUILT_ARCHES = frozenset(
    {"gfx940", "gfx941", "gfx942", "gfx950", "gfx1250"}
)


def _hip_blockscale_supported() -> bool:
    """True if the prebuilt HIP CK blockscale module covers the running arch (else triton)."""
    try:
        return get_gfx() in _BLOCKSCALE_HIP_PREBUILT_ARCHES
    except Exception:  # noqa: BLE001
        return False


def _ck_a8w8_supported() -> bool:
    """The CK/asm INT8 a8w8 GEMM ships gfx9 (CDNA) code objects only; other
    arches (e.g. RDNA gfx11/gfx12) must fall back to the Triton kernel."""
    try:
        return get_gfx().startswith("gfx9")
    except Exception:  # noqa: BLE001
        return True


def gen_gemm_a8w8_ck_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    bias: torch.Tensor | None = None,
    splitK: int = 0,
) -> torch.Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8", fc_name="gemm_a8w8", gen_fake=gen_gemm_a8w8_ck_fake_tensors
)
def gemm_a8w8_ck(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    bias: torch.Tensor | None = None,
    splitK: int = 0,
) -> torch.Tensor: ...


def gen_gemm_a8w8_bpreshuffle_ck_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    splitK: int = 0,
) -> torch.Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8_bpreshuffle",
    fc_name="gemm_a8w8_bpreshuffle",
    gen_fake=gen_gemm_a8w8_bpreshuffle_ck_fake_tensors,
)
def gemm_a8w8_bpreshuffle_ck(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    splitK: int = 0,
) -> torch.Tensor: ...


def gen_gemm_a8w8_bpreshuffle_cktile_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    splitK: int = 0,
) -> torch.Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8_bpreshuffle_cktile",
    fc_name="gemm_a8w8_bpreshuffle_cktile",
    gen_fake=gen_gemm_a8w8_bpreshuffle_cktile_fake_tensors,
)
def gemm_a8w8_bpreshuffle_cktile(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
    splitK: int = 0,
) -> Tensor: ...


def _ck_bpreshuffle_output_fits(m: int, n: int, out_elem_bytes: int) -> bool:
    """CK bpreshuffle addresses C, padded to its M tile (at most 256 rows), with
    signed 32-bit byte offsets and writes wrong rows without error from 2 GiB."""
    return -(-m // 256) * 256 * n * out_elem_bytes < 1 << 31


@functools.cache
def _parse_flydsl_kernel_name(kernel_name: str):
    """Parse a flydsl kernelName into ``(tile_m, tile_n, tile_k, async_copy,
    waves_per_eu, xcd_swizzle, lds_stage, scheduler, k_split)``, or None on
    failure. Legacy names lacking the xcd/lds/scheduler tokens default them to
    ``0``/``2``/``"Default"``; the ``_ksN`` split-K suffix is only emitted for
    k_split > 1, so every previously tuned name still parses to k_split=1.
    """
    import re

    m = re.match(
        r"flydsl_bpreshuflle_(\d+)x(\d+)x(\d+)_\w+_\w+_\w+_(\d+)x(\d+)(?:x(\d+))?(?:x(\d+))?"
        r"(?:_(?!ks\d+$)([A-Za-z][A-Za-z0-9]*))?(?:_ks(\d+))?$",
        kernel_name,
    )
    if m is None:
        return None
    tm, tn, tk, acp, wpe = (int(m.group(i)) for i in range(1, 6))
    xcd_swizzle = int(m.group(6)) if m.group(6) else 0
    lds_stage = int(m.group(7)) if m.group(7) else 2
    scheduler = m.group(8) if m.group(8) else "Default"
    k_split = int(m.group(9)) if m.group(9) else 1
    return (tm, tn, tk, acp, wpe, xcd_swizzle, lds_stage, scheduler, k_split)


# gfx950 launch records of the FlyDSL per-token calls this process has served:
# kernelName -> the relaunch of that pipeline, bound to its records (False: a
# name that keeps none).
_flydsl_bpreshuffle_records = {}


class _FlydslFlatOperand:
    """A contiguous tensor as the flat view a FlyDSL compiled function is
    launched with: that function reads the address, the element count and the
    stride of a tensor argument, and building this costs a third of a flat
    torch view. The bound ``data_ptr`` keeps the tensor alive."""

    __slots__ = ("data_ptr", "shape")

    def __init__(self, data_ptr, count):
        self.data_ptr = data_ptr
        self.shape = (count,)

    def stride(self):
        return (1,)


def _flydsl_bpreshuffle_handle(launcher, key):
    """The compiled function ``_run_compiled(launcher, ...,
    specialization_key=key)`` dispatches to once it has launched, for a record
    that calls it directly from then on; None while there is none to keep (a
    compile-only process, a launcher with no cache entry or a loaded one that
    checks its arguments): the record then keeps launching through
    ``_run_compiled``."""
    import flydsl.compiler as flyc
    from flydsl.utils import env

    if env.compile.compile_only:
        return None
    binding = getattr(launcher, "_aiter_aot", None)
    if binding:
        # What the AOT cache launches for the launcher, in this epoch.
        if binding.epoch != binding.cache.epoch:
            return None
        cf = binding.kernels.get(key)
        exe = getattr(cf, "_exe", None)
        if exe is not None:
            # No entry: the cache's stand-in for the JIT path, which keeps
            # its function in the launcher it runs, under the cache's key.
            inner = getattr(exe, "_aiter_aot", None)
            if inner:
                exe = inner.launcher()
            key = cf._key
            if key is None:
                cf = getattr(exe, "_cf", None)
            else:
                cf = getattr(exe, "_cf_by_specialization", {}).get(key)
    elif key is None:
        cf = getattr(launcher, "_cf", None)
    else:
        cf = getattr(launcher, "_cf_by_specialization", {}).get(key)
    return cf if isinstance(cf, flyc.CompiledFunction) else None


@functools.cache
def _flydsl_argument_block():
    """The type of the argument block a compiled FlyDSL function is launched
    with, one block per thread (the function reads it while the launch runs):
    ``call`` is the ``pack_into`` that writes the launch's values, the block,
    the function's entry and the slot addresses the entry takes."""
    import ctypes
    import threading

    class _FlydslArgumentBlock(threading.local):
        def __init__(self, exe, layout, image, offsets):
            block = ctypes.create_string_buffer(image, len(image))
            base = ctypes.addressof(block)
            argv = (ctypes.c_void_p * len(offsets))(*[base + o for o in offsets])
            self.call = (layout.pack_into, block, exe, argv)

    return _FlydslArgumentBlock


def _flydsl_bpreshuffle_block(cf, args, varying, values):
    """An argument block of ``cf`` that the relaunch packs ``values`` into (one
    integer per argument slot of the arguments ``varying`` of ``args``:
    address and element count of a flat operand, else the value) to launch
    ``cf(*args)`` without the per-argument dispatch of the call, which is a
    quarter of the host time of a 4-wave / 8-wave relaunch. The slots are
    those the function's own dispatch fills, laid out for one ``pack_into``,
    and the block is kept only if packing ``values`` writes the bytes that
    dispatch writes for ``args``; False otherwise (another slot layout, a
    traced kernel): the relaunch then keeps calling ``cf``."""
    import struct

    state = getattr(cf, "_call_state", None)
    spec = getattr(state, "_spec", None)
    exe = getattr(state, "_func_exe", None)
    if (
        not spec
        or exe is None
        or getattr(state, "_presets", True)
        or getattr(state, "_predispatch", True) is not None
    ):
        return False
    try:
        # What the dispatch of cf(*args) writes, slot by slot.
        slots = {}
        for index, (arg, ctype, fill) in enumerate(spec):
            if fill is None:
                return False
            storage = ctype()
            fill(args[arg], storage)
            slots.setdefault(arg, []).append((index, bytes(storage)))
        offsets = [0] * len(spec)
        fmt = ""
        written = []
        for arg in varying:
            for index, raw in slots.pop(arg):
                code = {8: "Q", 4: "i"}.get(len(raw))
                if code is None:
                    return False
                fmt += code
                # Native alignment: the slot ends where the format so far does.
                offsets[index] = struct.calcsize(fmt) - len(raw)
                written.append((offsets[index], raw))
        layout = struct.Struct(fmt)
        image = bytearray(layout.pack(*values))
        if any(image[at : at + len(raw)] != raw for at, raw in written):
            return False
        # The arguments every launch of the record repeats keep the bytes of
        # this dispatch, behind the packed ones.
        for group in slots.values():
            for index, raw in group:
                image += bytes(-len(image) % 8)
                offsets[index] = len(image)
                image += raw
        return _flydsl_argument_block()(exe, layout, bytes(image), offsets)
    except (AttributeError, LookupError, TypeError, ValueError, struct.error):
        # Not the slots this was written for.
        return False


def _flydsl_bpreshuffle_relaunch(known, XQ, WQ, x_scale, w_scale, Out) -> bool:
    """Launch a 4-wave / 8-wave call like one the checked path has launched
    before (same kernel, N, K, output dtype and device) and return True; False
    when the call needs the checked path. Their wrappers cost about twice the
    host time of the launch itself, which bounds the wall time of short calls,
    so this repeats only the checks the launch depends on and, once
    ``_run_compiled`` has launched the record, calls the compiled function of
    that launch with the operands' flat views, then launches it from its
    argument block (``_flydsl_bpreshuffle_block``). The caller has checked
    that every operand is contiguous."""
    x_shape = XQ.shape
    w_shape = WQ.shape
    if len(x_shape) != 2 or len(w_shape) != 2:
        return False
    M, K = x_shape
    N = w_shape[0]
    device = XQ.device
    record = known.get((N, K, Out.dtype, device))
    if record is None:
        return False
    (
        cf,
        binding,
        raw_stream,
        launcher,
        key,
        max_m,
        fp8,
        bias,
        semaphore,
        block,
        sparse_max_m,
        sparse,
    ) = record
    if (
        w_shape[1] != K
        or not 0 < M <= max_m
        or Out.shape != (M, N)
        or XQ.dtype is not fp8
        or WQ.dtype is not fp8
        or x_scale.dtype is not torch.float32
        or w_scale.dtype is not torch.float32
        or x_scale.nelement() != M
        or w_scale.nelement() != N
        or WQ.device != device
        or Out.device != device
        or x_scale.device != device
        or w_scale.device != device
        or torch.cuda.current_device() != device.index
    ):
        return False
    if M <= sparse_max_m:
        # The launcher the wrapper picks for a grid of at most one workgroup
        # per CU (gemm_kernels.preshuffle_a_lds_preload_max_m), with its own
        # compiled function and argument block.
        record = sparse
        cf, binding, launcher, block = record[0], record[1], record[3], record[9]
    if cf is not None and (binding is None or binding.epoch == binding.cache.epoch):
        c = Out.data_ptr()
        mn = M * N
        if semaphore is None:
            # 8-wave launcher: (A, B, C, A scale, B scale, M, N, stream).
            varying = (0, 1, 2, 3, 4, 5, 6, 7)
            values = (
                XQ.data_ptr(),
                M * K,
                WQ.data_ptr(),
                N * K,
                c,
                mn,
                x_scale.data_ptr(),
                M,
                w_scale.data_ptr(),
                N,
                M,
                N,
                raw_stream(device.index),
            )
        else:
            # 4-wave launcher without split-K: C is its own workspace; the
            # semaphore and the bias are the record's placeholders.
            varying = (0, 1, 3, 4, 5, 6, 8, 9, 10)
            values = (
                c,
                mn,
                c,
                mn,
                XQ.data_ptr(),
                M * K,
                WQ.data_ptr(),
                N * K,
                x_scale.data_ptr(),
                M,
                w_scale.data_ptr(),
                N,
                M,
                N,
                raw_stream(device.index),
            )
        if block:
            pack, target, exe, argv = block.call
            pack(target, 0, *values)
            exe(argv)
            return True
        # Neither the dtype nor the rank of a tensor argument is read: the
        # flat operands stand for the int8 / fp32 views the function was
        # compiled with, and the raw handle for the stream.
        flat = _FlydslFlatOperand
        out = flat(Out.data_ptr, mn)
        if semaphore is None:
            args = (
                flat(XQ.data_ptr, M * K),
                flat(WQ.data_ptr, N * K),
                out,
                flat(x_scale.data_ptr, M),
                flat(w_scale.data_ptr, N),
                M,
                N,
                values[-1],
            )
        else:
            args = (
                out,
                out,
                semaphore,
                flat(XQ.data_ptr, M * K),
                flat(WQ.data_ptr, N * K),
                flat(x_scale.data_ptr, M),
                flat(w_scale.data_ptr, N),
                bias,
                M,
                N,
                values[-1],
            )
        cf(*args)
        if block is None:
            record[9] = _flydsl_bpreshuffle_block(cf, args, varying, values)
        return True
    from .flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

    int8 = torch.int8
    # Contiguous operands: ravel() is the flat view, at less host time than
    # view(-1).
    out = Out.ravel()
    if x_scale.dim() != 1:
        x_scale = x_scale.ravel()
    if w_scale.dim() != 1:
        w_scale = w_scale.ravel()
    if semaphore is None:
        _run_compiled(
            launcher,
            XQ.view(int8).ravel(),
            WQ.view(int8).ravel(),
            out,
            x_scale,
            w_scale,
            M,
            N,
            current_stream_arg(device),
        )
    else:
        _run_compiled(
            launcher,
            out,
            out,
            semaphore,
            XQ.view(int8).ravel(),
            WQ.view(int8).ravel(),
            x_scale,
            w_scale,
            bias,
            M,
            N,
            current_stream_arg(device),
            specialization_key=key,
        )
    if raw_stream is not None:
        record[0] = _flydsl_bpreshuffle_handle(launcher, key)
        record[9] = None
    return True


def _flydsl_bpreshuffle_relaunch_1wave(
    first,
    name,
    block_rows,
    block_cols,
    grid_class,
    direct,
    XQ,
    WQ,
    x_scale,
    w_scale,
    Out,
) -> bool:
    """``launch_1wave`` with the same checks, calling the compiled function
    of the launch directly once ``launch_1wave`` has launched it: a small-M
    1-wave call is host bound, and the dispatch through ``_run_compiled``
    and the stream wrapper are about a sixth of its host time; from its
    second direct launch on the function is launched from its argument block
    (``_flydsl_bpreshuffle_block``). The caller has checked that every
    operand is contiguous."""
    x_shape = XQ.shape
    w_shape = WQ.shape
    if len(x_shape) != 2 or len(w_shape) != 2:
        return False
    M, K = x_shape
    N = w_shape[0]
    device = XQ.device
    s_dtype = x_scale.dtype
    n_mb = (M + block_rows - 1) // block_rows
    # launch_1wave's key of the launch (a preshuffled B).
    key = (
        name,
        True,
        N,
        K,
        Out.dtype,
        device,
        grid_class(n_mb, (N + block_cols - 1) // block_cols),
        s_dtype,
    )
    record = direct.get(key)
    if record is None:
        return first(direct, key, XQ, WQ, x_scale, w_scale, Out)
    cf, binding, raw_stream, max_m, fp8, block = record
    if (
        w_shape[1] != K
        or not 0 < M <= max_m
        or Out.shape != (M, N)
        or XQ.dtype not in fp8
        or WQ.dtype not in fp8
        or w_scale.dtype is not s_dtype
        or x_scale.nelement() != M
        or w_scale.nelement() != N
        or WQ.device != device
        or Out.device != device
        or x_scale.device != device
        or w_scale.device != device
        or torch.cuda.current_device() != device.index
    ):
        return False
    if binding is not None and binding.epoch != binding.cache.epoch:
        # The AOT cache was invalidated: launch_1wave launches what it
        # loads now.
        direct.pop(key, None)
        return first(direct, key, XQ, WQ, x_scale, w_scale, Out)
    values = (
        XQ.data_ptr(),
        WQ.data_ptr(),
        x_scale.data_ptr(),
        w_scale.data_ptr(),
        Out.data_ptr(),
        M,
        n_mb,
        raw_stream(device.index),
    )
    if block:
        pack, target, exe, argv = block.call
        pack(target, 0, *values)
        exe(argv)
        return True
    cf(*values)
    if block is None:
        # Scalar arguments: one slot each, the launch's own values.
        record[5] = _flydsl_bpreshuffle_block(
            cf, values, (0, 1, 2, 3, 4, 5, 6, 7), values
        )
    return True


def _flydsl_bpreshuffle_first_1wave(
    launch_1wave, launches, raw_stream, fp8, direct, key, XQ, WQ, x_scale, w_scale, Out
) -> bool:
    """``launch_1wave`` for a call ``_flydsl_bpreshuffle_relaunch_1wave`` has
    no compiled function for; it keeps the one this launch dispatched to. A
    kernel whose launches have none to keep goes back to ``launch_1wave``."""
    name = key[0]
    if not launch_1wave(XQ, WQ, x_scale, w_scale, Out, name, True):
        return False
    launcher, max_m, q_dtype = launches[key]
    if q_dtype is not None:
        fp8 = (q_dtype,)
    cf = _flydsl_bpreshuffle_handle(launcher, None)
    if cf is None:
        _flydsl_bpreshuffle_records[name] = False
    else:
        binding = getattr(launcher, "_aiter_aot", None) or None
        # Last: the function's argument block, None until its first direct
        # launch.
        direct[key] = [cf, binding, raw_stream, max_m, fp8, None]
    return True


def _flydsl_bpreshuffle_keep_1wave(kernel_name) -> None:
    """Bind the relaunch of a 1-wave kernel the checked path is about to
    launch. gfx950 only: every other arch, and an AOT replay, which stands in
    for any arch, keep ``launch_1wave``."""
    import os

    if os.environ.get("AITER_AOT_REPLAY") == "1":
        return
    relaunch = False
    if get_gfx() == "gfx950":
        from .flydsl.gemm_a8w8_1wave import (
            _FP8,
            _LAUNCHES,
            _grid_class,
            launch_1wave,
            parse_1wave_kernel_name,
        )
        from .flydsl.kernels.tensor_shim import _get_current_raw_stream

        tile = parse_1wave_kernel_name(kernel_name)
        # (row tiles, column tiles, INT8, preshuffled B)
        if tile is not None and tile[3] and _get_current_raw_stream is not None:
            relaunch = functools.partial(
                _flydsl_bpreshuffle_relaunch_1wave,
                functools.partial(
                    _flydsl_bpreshuffle_first_1wave,
                    launch_1wave,
                    _LAUNCHES,
                    _get_current_raw_stream,
                    _FP8,
                ),
                kernel_name,
                16 * int(tile[0]),
                16 * int(tile[1]),
                _grid_class,
                {},
            )
    _flydsl_bpreshuffle_records.setdefault(kernel_name, relaunch)


def _flydsl_bpreshuffle_keep(
    XQ, WQ, x_scale, w_scale, Out, kernel_name, parsed=None
) -> None:
    """Record the 8-wave launch, or with ``parsed`` the 4-wave launch, the
    checked path has just made, for ``_flydsl_bpreshuffle_relaunch``. gfx950
    only, fp8 operands with fp32 scales on one device, no split-K: the
    argument types the launcher was then compiled for."""
    import os

    # An AOT replay stands in for any arch: it keeps nothing.
    if get_gfx() != "gfx950" or os.environ.get("AITER_AOT_REPLAY") == "1":
        return
    fp8 = XQ.dtype
    device = XQ.device
    if (
        XQ.dim() != 2
        or WQ.dim() != 2
        or WQ.dtype is not fp8
        or "float8" not in str(fp8)
        or x_scale.dtype is not torch.float32
        or w_scale.dtype is not torch.float32
        or device.type != "cuda"
        or WQ.device != device
        or Out.device != device
        or x_scale.device != device
        or w_scale.device != device
    ):
        return
    N, K = WQ.shape[0], XQ.shape[1]
    relaunch = _flydsl_bpreshuffle_records.get(kernel_name)
    if relaunch and (N, K, Out.dtype, device) in relaunch.args[0]:
        return
    from .flydsl.kernels import tensor_shim

    if parsed is None:
        from .flydsl.gemm_a8w8_bpreshuffle_8wave import (
            _I32_MAX,
            compile_8wave_gemm,
            parse_8wave_kernel_name,
        )

        cfg = parse_8wave_kernel_name(kernel_name)
        # The launcher flydsl_8wave_gemm_a8 runs (same factory arguments).
        launcher = compile_8wave_gemm(
            K=K,
            block_m=cfg["block_m"],
            block_n=cfg["block_n"],
            waves_per_eu=cfg["waves_per_eu"],
            xcd_swizzle=cfg["xcd_swizzle"],
        )
        key = bias = semaphore = sparse_launcher = None
        sparse_max_m = 0
        # _validate: M * N * 2 and M * K below 2**31.
        max_m = min((_I32_MAX - 1) // (2 * N), (_I32_MAX - 1) // K)
    else:
        from .flydsl.gemm_kernels import (
            PRESHUFFLE_M_MAX,
            _preshuffle_launcher,
            preshuffle_a_lds_preload_max_m,
        )

        tm, tn, tk, acp, wpe, xcd_swizzle, lds_stage, scheduler, k_split = parsed
        if k_split != 1:
            return
        # The launchers flydsl_preshuffle_gemm_a8 runs: the same factory
        # arguments in the same order, which is what its cache keys. The key
        # of a record has no M, so it holds both the launcher of a dense grid
        # and, for the M the wrapper sends there, the one of a sparse grid.
        scheduler_on = str(scheduler).lower() != "off"
        compile_kwargs = {
            "N": N,
            "K": K,
            "tile_m": tm,
            "tile_n": tn,
            "tile_k": tk,
            "in_dtype": "fp8",
            "out_dtype": "bf16" if Out.dtype == torch.bfloat16 else "fp16",
            "use_async_copy": bool(acp),
            "waves_per_eu": None if wpe <= 0 else wpe,
            "enable_scheduler": scheduler_on,
            "xcd_swizzle": int(xcd_swizzle),
            "lds_stage": int(lds_stage),
            "split_k": 1,
        }
        launcher = _preshuffle_launcher.lazy(**compile_kwargs)
        sparse_max_m = preshuffle_a_lds_preload_max_m(
            N, tm, tn, tk, "fp8", bool(acp), scheduler_on, 1
        )
        sparse_launcher = (
            _preshuffle_launcher.lazy(**compile_kwargs, a_lds_preload=True)
            if sparse_max_m
            else None
        )
        key = (torch.float32, torch.float32, device)
        # The placeholders of the launcher's bias and semaphore arguments.
        bias = torch.empty(0, dtype=Out.dtype, device=device)
        semaphore = torch.empty(0, dtype=torch.int32, device=device)
        # The launcher takes at most PRESHUFFLE_M_MAX rows and packs the
        # element counts of A and C as int32.
        i32_max = (1 << 31) - 1
        max_m = min(PRESHUFFLE_M_MAX, i32_max // K, i32_max // N)
    if not relaunch:
        relaunch = _flydsl_bpreshuffle_records[kernel_name] = functools.partial(
            _flydsl_bpreshuffle_relaunch, {}
        )

    # The compiled function of the launch (None until the record's first
    # launch through _run_compiled), then the launcher's AOT binding and
    # torch's stream query, which that function is called with; last, that
    # function's argument block (None until its first direct launch).
    def record(launcher, sparse_max_m, sparse):
        return [
            None,
            getattr(launcher, "_aiter_aot", None) or None,
            tensor_shim._get_current_raw_stream,
            launcher,
            key,
            max_m,
            fp8,
            bias,
            semaphore,
            None,
            sparse_max_m,
            sparse,
        ]

    # Last, the largest M of a sparse grid and the record of its launcher
    # (0 and None when the kernel has none).
    relaunch.args[0][N, K, Out.dtype, device] = record(
        launcher,
        sparse_max_m,
        record(sparse_launcher, 0, None) if sparse_max_m else None,
    )


# The FlyDSL per-token 1-wave wrapper's launch of a call it has served before
# (launch_1wave), once that module is imported.
# torch.set_default_device (ATOM's ModelRunner, the MoE tuner) installs a
# torch-function mode, and every tensor attribute read then passes its Python
# hook (about 0.6 us each on MI355X: a cached 1-wave launch reads about 30, 16 us
# of a 22 us call; a checked 8-wave launch about 60). The gfx950 FlyDSL wrappers
# below create no tensor on a device of their choosing, so they run outside it.
_no_torch_function_mode = torch._C.DisableTorchFunction

_flydsl_launch_1wave = None


def gemm_a8w8_bpreshuffle_flydsl(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    config: dict,
) -> Tensor:
    global _flydsl_launch_1wave
    # A call like one served before on gfx950 (no other arch binds a relaunch)
    # skips the dispatch and the wrapper below. A relaunch repeats the checks
    # of launch_1wave, so a call it leaves to the checked path skips that too.
    # A strided operand is what the checked path exists for (it copies): that
    # is tested before any record lookup, A and Out first, so such a call
    # costs one or two is_contiguous() here and no failed lookup.
    relaunch = _flydsl_bpreshuffle_records.get(config.get("kernelName"))
    if relaunch:
        with _no_torch_function_mode():
            if (
                XQ.is_contiguous()
                and Out.is_contiguous()
                and x_scale.is_contiguous()
                and w_scale.is_contiguous()
                and WQ.is_contiguous()
                and relaunch(XQ, WQ, x_scale, w_scale, Out)
            ):
                return Out
        launch_1wave = None
    else:
        launch_1wave = _flydsl_launch_1wave
    # A small-M launch is host bound: a 1-wave call like one served before
    # skips the dispatch below (launch_1wave repeats the checks it depends on).
    if launch_1wave is not None:
        with _no_torch_function_mode():
            if launch_1wave(
                XQ, WQ, x_scale, w_scale, Out, config.get("kernelName"), True
            ):
                return Out
    kernel_name = str(config.get("kernelName", ""))
    # gfx1250 runs the WMMA ptpc backend; other archs use the MFMA preshuffle path.
    if is_gfx1250_family(get_gfx()):
        from .flydsl.bpreshuffle_gemm_gfx1250 import run_gemm_a8w8_bpreshuffle_gfx1250

        return run_gemm_a8w8_bpreshuffle_gfx1250(
            XQ, WQ, x_scale, w_scale, Out, kernel_name
        )

    if kernel_name.startswith("flydsl_bpreshuffle_4w_"):
        from .flydsl.gemm_a8w8_bpreshuffle_4wave import (
            run_gemm_a8w8_bpreshuffle_4wave,
        )

        with _no_torch_function_mode():
            return run_gemm_a8w8_bpreshuffle_4wave(
                XQ, WQ, x_scale, w_scale, Out, kernel_name
            )

    if kernel_name.startswith("flydsl_bpreshuffle_8w_"):
        if Out.dtype != dtypes.bf16 and get_gfx() == "gfx950":
            # The 8-wave kernel writes bf16 only. Another output dtype is CK's,
            # as it was before the row was tuned to FlyDSL.
            return gemm_a8w8_bpreshuffle_ck(XQ, WQ, x_scale, w_scale, Out)
        from .flydsl.gemm_a8w8_bpreshuffle_8wave import run_gemm_a8w8_bpreshuffle_8wave

        with _no_torch_function_mode():
            out = run_gemm_a8w8_bpreshuffle_8wave(
                XQ, WQ, x_scale, w_scale, Out, kernel_name
            )
            _flydsl_bpreshuffle_keep(XQ, WQ, x_scale, w_scale, Out, kernel_name)
        return out

    if kernel_name.startswith("flydsl_bpreshuffle_1w_"):
        from .flydsl.gemm_a8w8_1wave import launch_1wave, run_gemm_a8w8_1wave

        _flydsl_launch_1wave = launch_1wave
        if relaunch is None:
            _flydsl_bpreshuffle_keep_1wave(kernel_name)
        with _no_torch_function_mode():
            return run_gemm_a8w8_1wave(XQ, WQ, x_scale, w_scale, Out, kernel_name)

    from .flydsl.gemm_kernels import PRESHUFFLE_M_MAX, flydsl_preshuffle_gemm_a8

    parsed = _parse_flydsl_kernel_name(kernel_name)
    if parsed is None:
        return gemm_a8w8_bpreshuffle_ck(XQ, WQ, x_scale, w_scale, Out)
    tm, tn, tk, acp, wpe, xcd_swizzle, lds_stage, scheduler, k_split = parsed
    # The launcher raises for M > PRESHUFFLE_M_MAX (the padded-M lookup serves
    # every M > 8192 with the M=8192 row when N > 4096) and for a K the tuned
    # split-K or tile_k does not divide (e.g. _ks7 on K=7168 padded to 8192).
    # Fall back to CK for those, but not past CK's own output limit, where it
    # writes wrong rows without an error and the FlyDSL error is the better one.
    m, k = XQ.shape[0], XQ.shape[-1]
    launcher_rejects = (
        m > PRESHUFFLE_M_MAX or k % k_split != 0 or (k // k_split) % tk != 0
    )
    if launcher_rejects and _ck_bpreshuffle_output_fits(
        m, WQ.shape[0], Out.element_size()
    ):
        # CK reads every operand, scales included, through raw contiguous
        # pointers; keep the FlyDSL path's normalization.
        return gemm_a8w8_bpreshuffle_ck(
            XQ.contiguous(),
            WQ.contiguous(),
            x_scale.contiguous(),
            w_scale.contiguous(),
            Out,
        )

    flydsl_preshuffle_gemm_a8(
        XQ.contiguous(),
        WQ.contiguous(),
        x_scale,
        w_scale,
        Out,
        tm,
        tn,
        tk,
        acp,
        wpe,
        xcd_swizzle,
        lds_stage=lds_stage,
        enable_scheduler=str(scheduler).lower() != "off",
        split_k=k_split,
    )
    _flydsl_bpreshuffle_keep(XQ, WQ, x_scale, w_scale, Out, kernel_name, parsed)
    return Out


# The FlyDSL blockscale wrapper's launch of a 1-wave call it has served before
# (launch_1wave), once that module is imported.
_flydsl_blockscale_launch_1wave = None


def gemm_a8w8_blockscale_flydsl(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    config: dict,
    isBpreshuffled: bool = False,
) -> Tensor:
    # A tuned FlyDSL row must execute FlyDSL, never silently select another backend.
    global _flydsl_blockscale_launch_1wave
    launch_1wave = _flydsl_blockscale_launch_1wave
    # A small-M launch is host bound: a call like one served before skips the
    # checks below (launch_1wave repeats those the launch depends on).
    if launch_1wave is not None:
        with _no_torch_function_mode():
            if launch_1wave(
                XQ, WQ, x_scale, w_scale, Out, config.get("kernelName"), isBpreshuffled
            ):
                return Out
    with _no_torch_function_mode():
        gfx = get_gfx()
        assert gfx == "gfx950", f"FlyDSL blockscale only supports gfx950, got {gfx}"
        assert Out.dtype in (
            dtypes.bf16,
            dtypes.fp16,
        ), f"FlyDSL blockscale only supports BF16/FP16 output, got {Out.dtype}"
        assert x_scale.dtype == dtypes.fp32 and w_scale.dtype == dtypes.fp32, (
            "FlyDSL blockscale requires FP32 scales, "
            f"got x_scale={x_scale.dtype}, w_scale={w_scale.dtype}"
        )
        try:
            from .flydsl.gemm_a8w8_blockscale import (
                is_supported,
                launch_1wave,
                run_gemm_a8w8_blockscale,
            )

            _flydsl_blockscale_launch_1wave = launch_1wave
            kernel_name = str(config.get("kernelName", ""))
            assert is_supported(XQ, WQ, Out, isBpreshuffled, kernel_name), (
                "Unsupported shape, dtype or device for FlyDSL blockscale: "
                f"XQ={tuple(XQ.shape)}/{XQ.dtype}/{XQ.device}, "
                f"WQ={tuple(WQ.shape)}/{WQ.dtype}/{WQ.device}, "
                f"Out={tuple(Out.shape)}/{Out.dtype}/{Out.device}, "
                f"{isBpreshuffled=}, {kernel_name=}"
            )
            return run_gemm_a8w8_blockscale(
                XQ,
                WQ,
                x_scale,
                w_scale,
                Out,
                kernel_name,
                isBpreshuffled,
                checked=True,
            )
        except ImportError as exc:
            # Includes imports deferred until the first kernel compilation/launch.
            raise AssertionError(f"FlyDSL blockscale import failed: {exc}") from exc


def gemm_a8w8_mxfp8_128_bpreshuffle_flydsl(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    config: dict,
    a_is_preshuffled: bool = False,
) -> Tensor:
    kernel_name = str(config.get("kernelName", ""))
    if not is_gfx1250_family(get_gfx()):
        raise RuntimeError(
            "gemm_a8w8_mxfp8_128_bpreshuffle_flydsl is only supported on gfx1250"
        )
    from .flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250,
    )

    return run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        kernel_name,
        a_is_preshuffled=a_is_preshuffled,
    )


@compile_ops(
    "module_gemm_a8w8_asm",
    fc_name="gemm_a8w8_asm",
    ffi_type="ctypes",
)
def _gemm_a8w8_asm(
    XQ: Tensor,  # A:[M, K] i8
    WQ: Tensor,  # B:[N, K] i8 -> shuffle layout(32,16)
    x_scale: Tensor,  # A_scale:[M, 1] f32
    w_scale: Tensor,  # B_scale:[1, N] f32
    Out: Tensor,  # Out:[M, N] bf16
    kernelName: str | None = None,
    bias: Tensor | None = None,  # bias:[1, N] f32
    bpreshuffle: bool = True,
    splitK: int = -1,
) -> None: ...


def gemm_a8w8_asm(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernelName: str = "",
    bias: Tensor | None = None,
    bpreshuffle: bool | None = True,
    splitK: int | None = None,
) -> Tensor:
    _gemm_a8w8_asm(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        kernelName if kernelName else None,
        bias,
        bool(bpreshuffle) if bpreshuffle is not None else True,
        splitK if splitK is not None else -1,
    )
    return Out


def gen_gemm_a8w8_blockscale_ck_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    splitK: int = 0,
    kernelName: str = "",
) -> Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8_blockscale",
    fc_name="gemm_a8w8_blockscale",
    gen_fake=gen_gemm_a8w8_blockscale_ck_fake_tensors,
)
def gemm_a8w8_blockscale_ck(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    splitK: int = 0,
    kernelName: str = "",
) -> torch.Tensor: ...


def gen_gemm_a8w8_blockscale_cktile_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    isBpreshuffled: bool = False,
    splitK: int = 0,
    kernelName: str = "",
) -> Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8_blockscale_cktile",
    fc_name="gemm_a8w8_blockscale_cktile",
    gen_fake=gen_gemm_a8w8_blockscale_cktile_fake_tensors,
)
def gemm_a8w8_blockscale_cktile(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    isBpreshuffled: bool = False,
    splitK: int = 0,
    kernelName: str = "",
) -> torch.Tensor: ...


def gen_gemm_a8w8_blockscale_bpreshuffle_ck_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelName: str = "",
) -> Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8_blockscale_bpreshuffle",
    fc_name="gemm_a8w8_blockscale_bpreshuffle",
    gen_fake=gen_gemm_a8w8_blockscale_bpreshuffle_ck_fake_tensors,
)
def gemm_a8w8_blockscale_bpreshuffle_ck(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelName: str = "",
) -> torch.Tensor: ...


def gen_gemm_a8w8_blockscale_bpreshuffle_cktile_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    isBpreshuffled: bool = True,
    kernelName: str = "",
) -> Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8_blockscale_bpreshuffle_cktile",
    fc_name="gemm_a8w8_blockscale_bpreshuffle_cktile",
    gen_fake=gen_gemm_a8w8_blockscale_bpreshuffle_cktile_fake_tensors,
)
def gemm_a8w8_blockscale_bpreshuffle_cktile(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    isBpreshuffled: bool = True,
    kernelName: str = "",
) -> torch.Tensor: ...


@compile_ops(
    "module_gemm_a8w8_blockscale_asm",
    fc_name="flatmm_a8w8_blockscale_asm",
    ffi_type="ctypes",
)
def _flatmm_a8w8_blockscale_asm(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
) -> None: ...
def flatmm_a8w8_blockscale_asm(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
) -> Tensor:
    _flatmm_a8w8_blockscale_asm(XQ, WQ, x_scale, w_scale, out)
    return out


@compile_ops(
    "module_gemm_a8w8_blockscale_bpreshuffle_asm",
    fc_name="gemm_a8w8_blockscale_bpreshuffle_asm",
    ffi_type="ctypes",
)
def _gemm_a8w8_blockscale_bpreshuffle_asm(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    A_scale: Tensor,
    B_scale: Tensor,
    bias: Tensor | None = None,
    splitK: int = -1,
    kernelName: str | None = None,
    bpreshuffle: int = 1,
    zero_bias_buf: Tensor | None = None,
) -> None: ...


# Ref on https://github.com/ROCm/aiter/blob/1be4ee9f70a7a7de5e9f57de2c0ecb9d13ed5983/aiter/ops/gemm_op_a16w16.py#L37-L57
@capture_scoped_cache
def get_zero_bias_buf_keyed(
    device: torch.device, stream_id: int, out_shape: int
) -> Tensor:
    with persistent_alloc(device):
        return torch.zeros(1, out_shape, dtype=torch.float32, device=device)


def get_zero_bias_buf(B: Tensor) -> Tensor:
    stream = torch.cuda.current_stream(B.device)
    return get_zero_bias_buf_keyed(B.device, stream.cuda_stream, B.shape[0])


def gemm_a8w8_blockscale_bpreshuffle_asm(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    A_scale: Tensor,
    B_scale: Tensor,
    bias: Tensor | None = None,
    splitK: int | None = None,
    kernelName: str | None = None,
    bpreshuffle: bool | None = True,
    zero_bias_buf: Tensor | None = None,
) -> Tensor:
    if bias is None and zero_bias_buf is None:
        zero_bias_buf = get_zero_bias_buf(B)
    _gemm_a8w8_blockscale_bpreshuffle_asm(
        A,
        B,
        out,
        A_scale,
        B_scale,
        bias,
        splitK if splitK is not None else -1,
        kernelName,
        int(bpreshuffle) if bpreshuffle is not None else 1,
        zero_bias_buf,
    )
    return out


@functools.lru_cache(maxsize=1024)
def compute_gemm_SplitK(M: int, N: int, K: int, tile_m: int, tile_n: int, tile_k: int):
    cu_num = get_cu_num()
    tile_num = ((M + tile_m - 1) // tile_m) * ((N + tile_n - 1) // tile_n)
    cusPerTile = cu_num / tile_num
    splitK = 0
    while cusPerTile >= pow(2, splitK + 1) and (pow(2, splitK + 1) * tile_k) < 2 * K:
        splitK += 1
    return splitK


_CKGEMM_CONFIG_CACHE: dict = {}
_CKGEMM_HAS_GFX: dict = {}


@functools.lru_cache(maxsize=1024)
def get_CKGEMM_config(
    M: int, N: int, K: int, tuned_file=None, *, gfx=None, cu_num=None
):
    if tuned_file is None:
        tuned_file = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_FILE
    warm_up_tuned_shape(tuned_file, N, K, gfx, cu_num)
    if tuned_file not in _CKGEMM_CONFIG_CACHE:
        ckgemm_dict = pd.read_csv(f"{tuned_file}").drop_duplicates()
        # Use (gfx, cu_num, M, N, K) key when the CSV has a gfx column (new schema).
        # Fall back to (cu_num, M, N, K) for old CSVs that pre-date the gfx column.
        if "gfx" in ckgemm_dict.columns:
            _CKGEMM_CONFIG_CACHE[tuned_file] = ckgemm_dict.set_index(
                ["gfx", "cu_num", "M", "N", "K"]
            ).to_dict("index")
            _CKGEMM_HAS_GFX[tuned_file] = True
        else:
            logger.warning(
                f"{tuned_file} has no 'gfx' column -- falling back to cu_num-only key. "
                "Re-run the tuner or migrate the CSV to add a gfx column."
            )
            _CKGEMM_CONFIG_CACHE[tuned_file] = ckgemm_dict.set_index(
                ["cu_num", "M", "N", "K"]
            ).to_dict("index")
            _CKGEMM_HAS_GFX[tuned_file] = False

    gfx = get_gfx() if gfx is None else gfx
    cu_num = get_cu_num() if cu_num is None else cu_num
    has_gfx = _CKGEMM_HAS_GFX[tuned_file]
    # A0 bring-up: reuse gfx1250 family tuned rows when strict has none.
    if (
        has_gfx
        and base_gfx_arch(gfx) != gfx
        and gfx not in {key[0] for key in _CKGEMM_CONFIG_CACHE[tuned_file]}
    ):
        gfx = base_gfx_arch(gfx)
    padded_M = M
    config = None
    for gl in [None, 0, 1]:
        padded_M = M if gl is None else get_padded_m(M, N, K, gl)
        key = (gfx, cu_num, padded_M, N, K) if has_gfx else (cu_num, padded_M, N, K)
        config = _CKGEMM_CONFIG_CACHE[tuned_file].get(key, None)
        if config is not None:
            if AITER_LOG_TUNED_CONFIG:
                logger.info(
                    f"shape is M:{M}, N:{N}, K:{K}, found padded_M: {padded_M}, N:{N}, K:{K} is tuned on cu_num = {cu_num} in {tuned_file} , kernel name is {config['kernelName']}!"
                )
            break
    if config is None:
        logger.info(
            f"shape is M:{M}, N:{N}, K:{K}, not found tuned config in {tuned_file}, will use default config!"
        )
    return config


_GEMM_QUANT_TYPE_CACHE: dict = {}
_GEMM_QUANT_TYPE_HAS_GFX: dict = {}


@functools.lru_cache(maxsize=1024)
def get_GEMM_config_with_quant_type(
    M: int,
    N: int,
    K: int,
    q_dtype_w: torch.dtype,
    tuned_file=None,
):
    if tuned_file is None:
        tuned_file = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE
    warm_up_tuned_shape(tuned_file, N, K, q_dtype_w=q_dtype_w)
    # Load file if not cached
    if tuned_file not in _GEMM_QUANT_TYPE_CACHE:
        asmGemmDictDf = pd.read_csv(tuned_file).drop_duplicates()
        # Use (gfx, cu_num, M, N, K, q_dtype_w) key when the CSV has a gfx column (new schema).
        # Fall back to (cu_num, M, N, K, q_dtype_w) for old CSVs that pre-date the gfx column.
        if "gfx" in asmGemmDictDf.columns:
            _GEMM_QUANT_TYPE_CACHE[tuned_file] = asmGemmDictDf.set_index(
                ["gfx", "cu_num", "M", "N", "K", "q_dtype_w"]
            ).to_dict("index")
            _GEMM_QUANT_TYPE_HAS_GFX[tuned_file] = True
        else:
            logger.warning(
                f"{tuned_file} has no 'gfx' column -- falling back to cu_num-only key. "
                "Re-run the tuner or migrate the CSV to add a gfx column."
            )
            _GEMM_QUANT_TYPE_CACHE[tuned_file] = asmGemmDictDf.set_index(
                ["cu_num", "M", "N", "K", "q_dtype_w"]
            ).to_dict("index")
            _GEMM_QUANT_TYPE_HAS_GFX[tuned_file] = False

    gfx = get_gfx()
    cu_num = get_cu_num()
    has_gfx = _GEMM_QUANT_TYPE_HAS_GFX[tuned_file]
    # A0 bring-up: reuse gfx1250 family tuned rows when strict has none.
    if (
        has_gfx
        and base_gfx_arch(gfx) != gfx
        and gfx not in {key[0] for key in _GEMM_QUANT_TYPE_CACHE[tuned_file]}
    ):
        gfx = base_gfx_arch(gfx)
    padded_M = M
    config = None
    for gl in [None, 0, 1]:
        padded_M = M if gl is None else get_padded_m(M, N, K, gl)
        key = (
            (gfx, cu_num, padded_M, N, K, str(q_dtype_w))
            if has_gfx
            else (cu_num, padded_M, N, K, str(q_dtype_w))
        )
        config = _GEMM_QUANT_TYPE_CACHE[tuned_file].get(key, None)
        if config is not None:
            if AITER_LOG_TUNED_CONFIG:
                msg = f"shape M:{M}, N:{N}, K:{K} q_dtype_w:{q_dtype_w}, found padded_M: {padded_M}, N:{N}, K:{K} is tuned, in {tuned_file}!"
                if "libtype" in config:
                    msg += f" libtype is {config['libtype']}!"
                if "kernelName" in config:
                    msg += f" kernelName is {config['kernelName']} (kernelId {config.get('kernelId')})!"
                logger.info(msg)
            break
    if config is None:
        logger.info(
            f"shape is M:{M}, N:{N}, K:{K}, q_dtype_w:{q_dtype_w}, not found tuned config in {tuned_file}, will use default config!"
        )
    return config


def gemm_a8w8_fake(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    bias: Tensor | None = None,
    dtype: torch.dtype = dtypes.bf16,
    splitK: int | None = None,
) -> Tensor:
    return torch.empty(XQ.shape[0], WQ.shape[0], dtype=dtype, device=XQ.device)


@torch_compile_guard(gen_fake=gemm_a8w8_fake)
def gemm_a8w8(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    bias: Tensor | None = None,
    dtype: torch.dtype = dtypes.bf16,
    splitK: int | None = None,
) -> Tensor:
    # assert dtype in [
    #     dtypes.bf16,
    #     dtypes.fp16,
    # ], f"Output {dtype=} is currently not supported in gemm_a8w8"
    if not _ck_a8w8_supported():
        # RDNA (gfx11/gfx12): the CK/asm a8w8 kernel is unavailable; route to the
        # portable Triton kernel. Registered/faked via @torch_compile_guard above,
        # so callers stay torch.compile- and graph-capture-safe.
        from ..ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8 as gemm_a8w8_triton

        return gemm_a8w8_triton(XQ, WQ, x_scale, w_scale, bias, dtype=dtype)
    return gemm_a8w8_CK(XQ, WQ, x_scale, w_scale, bias, dtype, splitK)


def gemm_a8w8_ASM(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    bias: Tensor,
    dtype=dtypes.bf16,
    check=False,
):
    """
    Notes for use gemm_a8w8_ASM:
    1. WQ(weight) must be shuffle, you can use \
        'weightshuffle = shuffle_weight(weight,layout=(32,16))'
    2. Use asm gemm must give bias, if not have bias, please give  \
        'bias=torch.zeros(n,dtype=dtypes.fp32,device='cuda')'
    """
    if check:
        assert dtype in [
            dtypes.bf16,
        ], f"Output {dtype=} is currently not supported in gemm_a8w8_ASM"
        assert (
            x_scale.dtype == dtypes.fp32 and w_scale.dtype == dtypes.fp32
        ), f"{x_scale.dtype=} or {w_scale.dtype=} must be dtypes.fp32"
    m = XQ.shape[0]
    n = WQ.shape[0]
    k = XQ.shape[-1]
    if m == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup and the asm kernel launch below.
        return torch.empty(m, n, dtype=dtype, device=XQ.device)
    kernelName = ""
    asm_config = None
    if x_scale.dtype == dtypes.fp32 and w_scale.dtype == dtypes.fp32:
        candidate = get_GEMM_config_with_quant_type(
            m,
            n,
            k,
            dtypes.i8,
            AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE,
        )
        # Only FlyDSL rows in this shared table belong to another backend. Older
        # and merged tables leave libtype blank (read as NaN) or fill it with 0.
        if (
            candidate is not None
            and str(candidate.get("libtype", "")).strip() != "flydsl"
        ):
            asm_config = candidate
    if asm_config is not None:
        assert (
            bias is not None
        ), "Use asm gemm must give bias, please give a bias=torch.zeros(n,dtype=dtypes.fp32,device='cuda')"
        splitK = asm_config["splitK"]
        kernelName = asm_config["kernelName"]
        Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
        return gemm_a8w8_asm(
            XQ, WQ, x_scale, w_scale, Y, kernelName, bias, splitK=splitK
        )
    Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
    return gemm_a8w8_asm(XQ, WQ, x_scale, w_scale, Y, kernelName, bias, splitK=1)


def gemm_a8w8_flydsl(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
) -> Tensor | None:
    """Run a tuned ``flydsl_a8w8_1w_`` row (gfx950, row-major B) into ``Out``;
    None for a call that kernel does not take, which CK then serves."""
    global _flydsl_launch_1wave
    launch_1wave = _flydsl_launch_1wave
    # A small-M launch is host bound: a call like one served before skips the
    # checks below (launch_1wave repeats those it depends on).
    if launch_1wave is not None:
        with _no_torch_function_mode():
            if launch_1wave(XQ, WQ, x_scale, w_scale, Out, kernel_name, False):
                return Out
    from .flydsl.gemm_a8w8_1wave import (
        fits_shape,
        flydsl_1wave_gemm_a8w8,
        launch_1wave,
        parse_1wave_kernel_name,
    )

    tile = parse_1wave_kernel_name(kernel_name)
    if tile is None and kernel_name.startswith("flydsl_a8w8_8w_"):
        return _gemm_a8w8_flydsl_8wave(XQ, WQ, x_scale, w_scale, Out, kernel_name)
    if (
        tile is None
        or tile[3]  # a preshuffled-B kernel
        or XQ.dim() != 2
        or WQ.dim() != 2
        or not get_gfx().startswith("gfx950")
    ):
        return None
    rt, ni, int8, _ = tile
    q_dtype = dtypes.i8 if int8 else dtypes.fp8
    # CK's own contract: fp32 scales, or scales of the output's dtype.
    if (
        XQ.dtype != q_dtype
        or WQ.dtype != q_dtype
        or Out.dtype not in (dtypes.bf16, dtypes.fp16)
        or x_scale.dtype != w_scale.dtype
        or x_scale.dtype not in (dtypes.fp32, Out.dtype)
        or x_scale.numel() != XQ.shape[0]
        or w_scale.numel() != WQ.shape[0]
        or not fits_shape(rt, ni, XQ.shape[0], WQ.shape[0], XQ.shape[1])
    ):
        return None
    _flydsl_launch_1wave = launch_1wave
    return flydsl_1wave_gemm_a8w8(XQ, WQ, x_scale, w_scale, Out, rt, ni, int8)


def _gemm_a8w8_flydsl_8wave(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
) -> Tensor | None:
    """Run a tuned ``flydsl_a8w8_8w_`` row (gfx950, row-major B, 8-wave LDS
    blocks) into ``Out``; None for a call that kernel does not take."""
    from .flydsl.gemm_a8w8_rowmajor_8wave import (
        fits_shape,
        flydsl_rowmajor_8wave_gemm_a8w8,
        parse_8wave_kernel_name,
    )

    block = parse_8wave_kernel_name(kernel_name)
    if (
        block is None
        or XQ.dim() != 2
        or WQ.dim() != 2
        or not get_gfx().startswith("gfx950")
    ):
        return None
    block_m, block_n, int8 = block
    q_dtype = dtypes.i8 if int8 else dtypes.fp8
    # CK's own contract: fp32 scales, or scales of the output's dtype.
    if (
        XQ.dtype != q_dtype
        or WQ.dtype != q_dtype
        or Out.dtype not in (dtypes.bf16, dtypes.fp16)
        or x_scale.dtype != w_scale.dtype
        or x_scale.dtype not in (dtypes.fp32, Out.dtype)
        or x_scale.numel() != XQ.shape[0]
        or w_scale.numel() != WQ.shape[0]
        or not fits_shape(block_m, block_n, XQ.shape[0], WQ.shape[0], XQ.shape[1])
    ):
        return None
    return flydsl_rowmajor_8wave_gemm_a8w8(
        XQ, WQ, x_scale, w_scale, Out, block_m, block_n, int8
    )


def _fallback_split_k(config: dict) -> int:
    """The CK splitK a tuned FlyDSL row keeps for the calls CK serves."""
    split = config.get("fallbackSplitK", 0)
    # a blank cell reads as NaN
    return 0 if split is None or math.isnan(split) else int(split)


# Waves per CU a gfx950 8-wave launch needs before it is the default of a
# row-major a8w8 shape with no tuned row. Measured against the CK default
# kernel on M = 256 .. 16384 x the (N, K) of the tuned table (cu_num 256): at 8
# the 320-workgroup grids of the long-K shapes lose, from 12 to 64 none does.
_A8W8_UNTUNED_FLYDSL_WAVES_PER_CU = 16


@functools.lru_cache(maxsize=4096)
def _flydsl_a8w8_untuned_kernel(
    m: int, n: int, k: int, int8: bool, cu_num: int
) -> str | None:
    """The FlyDSL kernel of a gfx950 row-major a8w8 shape that has no tuned
    row, or None where the CK default kernel stays.

    From the tiles alone, no shape table:

    * the 1-wave kernel of 16 x 16 output tiles when M is less than one 16-row
      block and the launch is at most one workgroup (one wave) a CU. Such a
      call is host bound, and that launch has the shorter host path; with
      more column blocks than CUs, or at M = 16 (a full row block of the CK
      kernel, its fastest launch), the CK kernel wins part of the shapes in
      device time;
    * the 8-wave kernel (a 256 x 256 output block a workgroup of 8 waves) when
      M fills the rows of one block, the launch puts ``waves`` =
      ``_A8W8_UNTUNED_FLYDSL_WAVES_PER_CU`` x the CUs of the device waves on
      it and its workgroups hold ``waves`` K steps (128 columns) of work
      between them; on a smaller grid or a shorter launch the CK kernel wins
      part of the shapes;
    * None between the two (a full row block or several, each reading B
      again, and too few rows for the 8-wave block) and where no kernel fits
      the shape.

    Measured against CK at M = 1 .. 16384 x the (N, K) of the tuned table
    (cu_num 256), INT8 and FP8.
    """
    if importlib.util.find_spec("flydsl") is None:
        return None
    if m < 16:
        from .flydsl.gemm_a8w8_1wave import fits_shape, kernel_name

        if -(-n // 16) > cu_num or not fits_shape(1, 1, m, n, k):
            return None
        return kernel_name(1, 1, int8)
    from .flydsl import gemm_a8w8_rowmajor_8wave as eight

    block_m, block_n = eight.BLOCKS[0]
    waves = _A8W8_UNTUNED_FLYDSL_WAVES_PER_CU * cu_num
    workgroups = -(-m // block_m) * -(-n // block_n)
    if (
        m < block_m
        or 8 * workgroups < waves
        or workgroups * (k // eight.BLOCK_K) < waves
        or not eight.fits_shape(block_m, block_n, m, n, k)
    ):
        return None
    return eight.kernel_name(block_m, block_n, int8)


def gemm_a8w8_CK(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    bias: Tensor | None = None,
    dtype: torch.dtype = dtypes.bf16,
    splitK: int | None = None,
) -> Tensor:
    # assert dtype in [
    #     dtypes.bf16,
    #     dtypes.fp16,
    # ], f"Output {dtype=} is currently not supported in gemm_a8w8 CK"
    m = XQ.shape[0]
    n = WQ.shape[0]
    k = XQ.shape[-1]
    if m == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup and the CK kernel launch below.
        return torch.empty(m, n, dtype=dtype, device=XQ.device)

    q_dtype_w = WQ.dtype if WQ.dtype in [dtypes.fp8, dtypes.i8] else dtypes.i8
    ck_config = get_GEMM_config_with_quant_type(
        m, n, k, q_dtype_w, AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_FILE
    )
    # A tuned FlyDSL row (kernelName flydsl_a8w8_1w_...) keeps the CK choice it
    # replaced in fallbackSplitK (and fallbackKernelName, which the CK codegen
    # reads) for the calls FlyDSL does not take: a bias, an explicit splitK.
    flydsl_name = None
    if ck_config is not None:
        name = ck_config.get("kernelName")
        if type(name) is str and name.startswith("flydsl_"):
            flydsl_name = name
    Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
    if splitK is None:
        if flydsl_name is not None:
            if bias is None:
                out = gemm_a8w8_flydsl(XQ, WQ, x_scale, w_scale, Y, flydsl_name)
                if out is not None:
                    return out
            splitK = _fallback_split_k(ck_config)
        elif ck_config is not None:
            splitK = ck_config["splitK"]
        else:
            splitK = 0
            # No tuned row: the FlyDSL default of the shape, where it has one.
            if bias is None and get_gfx() == "gfx950":
                name = _flydsl_a8w8_untuned_kernel(
                    m, n, k, WQ.dtype == dtypes.i8, get_cu_num()
                )
                if name is not None:
                    out = gemm_a8w8_flydsl(XQ, WQ, x_scale, w_scale, Y, name)
                    if out is not None:
                        return out
    try:
        return gemm_a8w8_ck(XQ, WQ, x_scale, w_scale, Y, bias, splitK)
    except RuntimeError as e:
        raise RuntimeError(
            f"gemm_a8w8_CK failed for shape M={m}, N={n}, K={k}, "
            f"{dtype=}, {splitK=}, config={ck_config}: {e}"
        ) from e


def gemm_a8w8_bpreshuffle_fake(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    bias: Tensor | None = None,
    dtype: torch.dtype = dtypes.bf16,
    check: bool = False,
) -> Tensor:
    return torch.empty(XQ.shape[0], WQ.shape[0], dtype=dtype, device=XQ.device)


def _check_int8_bpreshuffle_contract(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    bias: Tensor | None,
    dtype: torch.dtype,
) -> None:
    """Reject unsupported signed-INT8 calls before config lookup or launch."""
    if get_gfx() != "gfx950":
        raise NotImplementedError(
            f"gemm_a8w8_bpreshuffle INT8 is supported only on gfx950, got "
            f"{get_gfx()}"
        )
    if dtype != dtypes.bf16:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 supports only BF16 output, got " f"{dtype}"
        )
    if XQ.ndim != 2 or WQ.ndim != 2:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires 2-D XQ (M, K) and WQ "
            f"(N, K), got {tuple(XQ.shape)} and {tuple(WQ.shape)}"
        )
    if XQ.dtype != dtypes.i8 or WQ.dtype != dtypes.i8:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires matching torch.int8 inputs, "
            f"got {XQ.dtype} and {WQ.dtype}"
        )
    if not XQ.is_cuda or not WQ.is_cuda:
        raise ValueError("gemm_a8w8_bpreshuffle INT8 requires GPU tensors")
    if not XQ.is_contiguous() or not WQ.is_contiguous():
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires contiguous XQ and contiguous "
            "(16, 16)-preshuffled WQ"
        )
    M, K = XQ.shape
    N, weight_k = WQ.shape
    if M < 0 or N <= 0 or N % 16:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires M >= 0 and positive N % 16 "
            f"== 0, got M={M}, N={N}"
        )
    if weight_k < K:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires WQ K >= XQ K, got "
            f"WQ K={weight_k}, XQ K={K}"
        )
    if K < 256 or K % 128 or weight_k % 128:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires K >= 256 and both logical "
            f"and preshuffled K divisible by 128, got {K} and {weight_k}"
        )
    from .flydsl.gemm_a8w8_bpreshuffle_4wave import MAX_K

    if weight_k > MAX_K:
        raise ValueError(
            f"gemm_a8w8_bpreshuffle INT8 requires K_w <= {MAX_K} so full-range "
            f"products accumulate in INT32, got K_w={weight_k}"
        )
    if M * N * 2 >= 2**31 or M * weight_k >= 2**31 or N * weight_k >= 2**31:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires M*N*2, M*K_w and N*K_w below "
            f"2**31, got M={M}, N={N}, K_w={weight_k}"
        )
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires FP32 x_scale/w_scale, got "
            f"{x_scale.dtype} and {w_scale.dtype}"
        )
    if x_scale.numel() != M or w_scale.numel() != N:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 requires per-row x_scale and "
            f"per-column w_scale; got {x_scale.numel()} for M={M} and "
            f"{w_scale.numel()} for N={N}"
        )
    tensors = (XQ, WQ, x_scale, w_scale)
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("gemm_a8w8_bpreshuffle INT8 operands must share one device")
    if bias is not None:
        raise ValueError(
            "gemm_a8w8_bpreshuffle INT8 does not fuse bias; add it after the GEMM"
        )


def _int8_row_runs_on_flydsl(config: dict, m: int, k: int) -> bool:
    """Whether a tuned INT8 row launches a FlyDSL kernel at this M and launch K.

    The generic FlyDSL launcher hands an unparseable name, an M above
    PRESHUFFLE_M_MAX, or a K that its split-K or tile_k does not divide to CK,
    whose bpreshuffle kernels take only FP8 operands.
    """
    if str(config["libtype"]) != "flydsl":
        return False
    kernel_name = str(config.get("kernelName", ""))
    if kernel_name.startswith("flydsl_bpreshuffle_4w_"):
        return True
    from .flydsl.gemm_kernels import PRESHUFFLE_M_MAX

    parsed = _parse_flydsl_kernel_name(kernel_name)
    if parsed is None:
        return False
    tk, k_split = parsed[2], parsed[8]
    return m <= PRESHUFFLE_M_MAX and k % k_split == 0 and (k // k_split) % tk == 0


@functools.cache
def _warn_untuned_int8_fallback(
    gfx: str, m: int, n: int, k: int, kernel_name: str
) -> None:
    logger.warning(
        f"[{gfx}] gemm_a8w8_bpreshuffle INT8 untuned M={m}, N={n}, K={k}; "
        f"falling back to '{kernel_name}' (correct, not tuned). "
        "(logged once per shape)"
    )


# Routed on the public entry: it takes no backend pin, and the CK, FlyDSL and
# INT8 choices are made beneath it. The torch_compile_guard sits outside the
# route, as on fused_moe_ and mhc_pre, so a compiling caller still sees one
# opaque op and the route runs inside it.
@torch_compile_guard(gen_fake=gemm_a8w8_bpreshuffle_fake)
@_route(op="gemm_a8w8_bpreshuffle")
def gemm_a8w8_bpreshuffle(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    bias: Tensor | None = None,
    dtype: torch.dtype = dtypes.bf16,
    check: bool = False,
) -> Tensor:
    """Per-token/per-channel FP8 or signed-INT8 preshuffled GEMM.

    Returns a new ``[M, N]`` tensor of ``dtype``,
    ``(XQ @ WQ_rowmajor.T) * x_scale * w_scale.T``; nothing is written in place.
    It is a separate contract from a row-major GEMM for the reason
    :func:`gemm_a8w8_blockscale_bpreshuffle` gives: the preshuffled weight has
    the same shape, dtype and strides as the row-major one.

    Args:
        XQ: ``[M, K]`` fp8 (or int8) activation.
        WQ: ``[N, K_w]`` weight of XQ's dtype, ``shuffle_weight(w,
            layout=(16, 16))``-preshuffled. ``K_w >= K``; a wider ``WQ`` is
            zero-padded K, which a provider reads as ``K_w`` with XQ padded.
        x_scale: fp32 per-token ``[M, 1]`` scale, or a per-tensor ``[1]``.
        w_scale: fp32 per-channel ``[N, 1]`` scale, or a per-tensor ``[1]``.
        bias: must be ``None`` (both paths reject a bias).
        dtype: output dtype; ``bf16`` or ``fp16``.
        check: AITER's own debug flag; a provider may ignore it.

    The gfx950 INT8 path uses the 4-wave FlyDSL kernel with INT32
    accumulation, FP32 row/column scales, and BF16 output. Untuned supported
    shapes use the same kernel through a conservative persistent/non-persistent
    fallback policy.

    INT8 requires ``bias=None``. A bias tensor is rejected before dispatch;
    callers add bias to the BF16 output after the GEMM.

    INT8 requires contiguous ``XQ[M,K]`` and ``WQ[N,K_w]`` tensors, with WQ
    produced by ``shuffle_weight(..., layout=(16, 16))``. K and K_w are
    multiples of 128, K >= 256, N is a multiple of 16, and K_w may be greater
    than K. In that padded-weight case XQ is zero-padded and dispatch resolves
    against the effective launch K_w. The kernel uses 32-bit offsets, so
    ``M * N * 2``, ``M * K_w`` and ``N * K_w`` must each be below ``2**31``.
    It accumulates in INT32, so K_w is at most 130944: K_w full-range products
    of 128 * 128 must stay below ``2**31``.

    AOT packaging covers only specializations reachable from tuned CSV rows.
    An untuned fallback whose K, CU/XCD topology, or persistence variant is not
    packaged requires JIT compilation and therefore fails in run-only mode.
    """
    is_int8 = XQ.dtype == dtypes.i8 or WQ.dtype == dtypes.i8
    if is_int8:
        _check_int8_bpreshuffle_contract(XQ, WQ, x_scale, w_scale, bias, dtype)
    else:
        assert dtype in [
            torch.bfloat16,
            torch.float16,
        ], f"Output {dtype=} is currently not supported in gemm_a8w8"
        assert WQ.dtype == dtypes.fp8, "gemm_a8w8_bpreshuffle only supports fp8"
        assert XQ.dtype == WQ.dtype, "activation and weight dtypes must match"
        assert bias is None, "gemm_a8w8_bpreshuffle does not support FP8 bias"

    m = XQ.shape[0]
    n = WQ.shape[0]
    k = XQ.shape[-1]
    w_k = WQ.shape[-1]
    if w_k < k:
        raise RuntimeError(
            f"gemm_a8w8_bpreshuffle requires WQ K >= XQ K, got WQ K={w_k}, " f"XQ K={k}"
        )

    # if (
    #     ck_config is None
    #     and dtype == dtypes.bf16
    #     and bias is not None
    #     and WQ.dtype != dtypes.i8
    # ):
    #     res = gemm_a8w8_ASM(XQ, WQ, x_scale, w_scale, bias, dtype=dtype, check=check)
    #     if res is not None:
    #         return res
    Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
    return _gemm_a8w8_bpreshuffle_into(XQ, WQ, x_scale, w_scale, Y)


def _bpreshuffle_config(XQ: Tensor, WQ: Tensor) -> dict | None:
    """The tuned row _gemm_a8w8_bpreshuffle_into dispatches on, or None."""
    m, n, k, w_k = XQ.shape[0], WQ.shape[0], XQ.shape[-1], WQ.shape[-1]
    is_int8 = XQ.dtype == dtypes.i8
    q_dtype = dtypes.i8 if is_int8 else dtypes.fp8
    # INT8 kernel names encode the physical K specialization, so padded
    # weights must resolve against the effective launch K. Preserve the
    # historical logical-first lookup for FP8.
    lookup_k = w_k if is_int8 else k
    config = get_GEMM_config_with_quant_type(
        m,
        n,
        lookup_k,
        q_dtype,
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE,
    )
    if not is_int8 and config is None and w_k > k:
        config = get_GEMM_config_with_quant_type(
            m,
            n,
            w_k,
            q_dtype,
            AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE,
        )
    if is_int8 and config is not None and not _int8_row_runs_on_flydsl(config, m, w_k):
        config = None
    return config


def _gemm_a8w8_bpreshuffle_into(
    XQ: Tensor, WQ: Tensor, x_scale: Tensor, w_scale: Tensor, Y: Tensor
) -> Tensor:
    """Run the tuned (or default) bpreshuffle kernel into the dense [M, N] ``Y``.
    Shared by gemm_a8w8_bpreshuffle and gemm_a8w8_bpreshuffle_out so both pick
    the same kernel."""
    m = XQ.shape[0]
    n = WQ.shape[0]
    k = XQ.shape[-1]
    w_k = WQ.shape[-1]
    dtype = Y.dtype
    if m == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup below (gemm_a8w8_bpreshuffle_out already does this itself,
        # so this mainly protects gemm_a8w8_bpreshuffle).
        return Y
    is_int8 = XQ.dtype == dtypes.i8

    config = _bpreshuffle_config(XQ, WQ)
    # A K-padded WQ is preshuffled in blocks laid out over K_w, and every
    # kernel takes a single K for both operands, so run all of them at K_w
    # with XQ zero-padded to match.
    if w_k > k:
        XQ = F.pad(XQ.contiguous(), (0, w_k - k), value=0)
    if config is not None:
        libtype = config["libtype"]
        splitK = int(config["splitK"])
        if libtype == "ck":
            return gemm_a8w8_bpreshuffle_ck(XQ, WQ, x_scale, w_scale, Y, splitK)
        elif libtype == "cktile":
            return gemm_a8w8_bpreshuffle_cktile(XQ, WQ, x_scale, w_scale, Y, splitK)
        elif libtype == "flydsl":
            return gemm_a8w8_bpreshuffle_flydsl(XQ, WQ, x_scale, w_scale, Y, config)

    if is_int8:
        from .flydsl.gemm_a8w8_bpreshuffle_4wave import (
            default_4wave_kernel_name,
        )

        kernel_name = default_4wave_kernel_name(m, n, w_k)
        _warn_untuned_int8_fallback(get_gfx(), m, n, w_k, kernel_name)
        return gemm_a8w8_bpreshuffle_flydsl(
            XQ,
            WQ,
            x_scale,
            w_scale,
            Y,
            {"kernelName": kernel_name},
        )

    if is_gfx1250_family(get_gfx()):
        from ..ops.flydsl.gemm_tune.flydsl_gemm_a8w8_bpreshuffle_wmma_common import (
            kernel_fits_shape,
            kernels_list,
        )

        fits = [ki for ki in kernels_list.values() if kernel_fits_shape(ki, m, n, k)]
        if fits:
            want_tm = min(256, max(16, 1 << (m - 1).bit_length()))
            ki = min(
                fits, key=lambda x: (abs(x.tile_m - want_tm), -x.tile_n, -x.tile_k)
            )
            logger.warning(
                f"[gfx1250] gemm_a8w8_bpreshuffle untuned M={m}, N={n}, K={k}; "
                f"falling back to flydsl kernel '{ki.name}'."
            )
            return gemm_a8w8_bpreshuffle_flydsl(
                XQ, WQ, x_scale, w_scale, Y, {"kernelName": ki.name}
            )
    try:
        if w_k > k:
            return gemm_a8w8_bpreshuffle_cktile(XQ, WQ, x_scale, w_scale, Y, 0)
        return gemm_a8w8_bpreshuffle_ck(XQ, WQ, x_scale, w_scale, Y, 0)
    except RuntimeError as e:
        raise RuntimeError(
            f"gemm_a8w8_bpreshuffle failed for shape M={m}, N={n}, K={k}, "
            f"{dtype=}, config={config}: {e}"
        ) from e


# Split-K reduction left to the consumer (gfx1250 PTPC bpreshuffle).
#
# At decode sizes the tuned gfx1250 GEMM splits K: the 16-row tiles alone would
# put one workgroup on each of N/tile_n of the 256 CUs. The standalone kernel that
# then sums the fp32 partials into bf16 moves little data and costs a launch and a
# memory round trip. A deferred output skips it: the bf16 [M, N] tensor shares its
# allocation with the unreduced [split_k, M, N] partials, and its consumer, which
# reads each element once anyway, sums them as gemm_a8w8_splitk_reduce does (fp32,
# split order, one round-to-nearest-even) and writes the reduced row back, so it
# sees, and leaves behind, exactly what the two-kernel path produces.
#
# Allocation address of a deferred output -> (split_k, M, N, the allocation). The
# entry holds the allocation, so no other tensor can start at that address while
# it is listed. An output nobody claims (a forward that skips its consumer) stays
# until _SPLITK_DEFERRED_MAX newer ones are listed; the oldest is then finished
# with the standalone reduce and dropped. That reduce runs on the stream current
# at the eviction, so an output produced on another stream and never claimed must
# not be read before that stream syncs with it.
_SPLITK_DEFERRED: dict[int, tuple[int, int, int, Tensor]] = {}
_SPLITK_DEFERRED_MAX = 64


def _splitk_partials_offset(m: int, n: int) -> int:
    """Byte offset of the partials behind a deferred bf16 [m, n] output."""
    return -(-m * n * 2 // 256) * 256


def _splitk_views(entry) -> tuple[Tensor, Tensor]:
    """The bf16 [M, N] output and fp32 [split_k, M, N] partials of a table entry."""
    split_k, m, n, buf = entry
    off = _splitk_partials_offset(m, n)
    y = buf[: m * n * 2].view(dtypes.bf16).view(m, n)
    return y, buf[off : off + split_k * m * n * 4].view(torch.float32).view(
        split_k, m, n
    )


def _splitk_deferrable(XQ: Tensor, WQ: Tensor, dtype, max_m: int):
    """(kernelName, split_k) when gemm_a8w8_bpreshuffle would run the gfx1250
    PTPC GEMM with split_k in (2, 4, 8) for this call and M <= max_m, else None.
    Anything else goes through gemm_a8w8_bpreshuffle and its input checks."""
    if (
        XQ.dim() != 2
        or WQ.dim() != 2
        or dtype != dtypes.bf16
        or XQ.dtype != dtypes.fp8
        or WQ.dtype != dtypes.fp8
        or not 0 < XQ.shape[0] <= max_m
        # A padded-K weight takes the padded-XQ path; leave it to the plain GEMM.
        or WQ.shape[1] != XQ.shape[1]
    ):
        return None
    config = _bpreshuffle_config(XQ, WQ)
    # _gemm_a8w8_bpreshuffle_into hands a flydsl row to gemm_a8w8_bpreshuffle_flydsl,
    # which runs run_gemm_a8w8_bpreshuffle_gfx1250 on gfx1250.
    if (
        config is None
        or config["libtype"] != "flydsl"
        or not is_gfx1250_family(get_gfx())
    ):
        return None
    from .flydsl.bpreshuffle_gemm_gfx1250 import parse_wmma_kernel_name

    name = str(config.get("kernelName", ""))
    cfg = parse_wmma_kernel_name(name)
    if cfg is None or cfg["split_k"] not in (2, 4, 8):
        return None
    return name, cfg["split_k"]


def gemm_a8w8_bpreshuffle_splitk_deferred(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    max_m: int = 64,
) -> Tensor:
    """gemm_a8w8_bpreshuffle that may leave its split-K reduction to the consumer.

    When the tuned kernel for this call is the gfx1250 PTPC GEMM with split_k in
    (2, 4, 8) and M <= max_m, the returned bf16 [M, N] tensor is NOT written yet:
    its allocation also holds the fp32 partials. Before anything reads it, pass
    ``gemm_a8w8_bpreshuffle_splitk_partials(Y)`` to a consumer that reduces them as
    it reads Y, or call ``gemm_a8w8_bpreshuffle_splitk_reduce(Y)``. Any other call
    returns gemm_a8w8_bpreshuffle's output. Same kernel, same partials either way,
    so the finished tensor is bitwise what gemm_a8w8_bpreshuffle returns.

    The partials sit behind Y instead of in a second tensor because whether a call
    defers, and with which split_k, follows from the tuned row for this M and is
    known only when the call runs. A caller that traces its model once for every
    M and runs this GEMM as an opaque op of that graph (torch.compile, as ATOM's
    LinearBase does) can hand its consumer Y, whose shape follows from the input
    shapes; a [split_k, M, N] tensor that may not exist would need a
    data-dependent shape there. The explicit form is ``partials=`` of
    run_gemm_a8w8_bpreshuffle_gfx1250, for a caller that picks the kernel and
    owns the buffer.

    None of the following is detected:
    - Y read before it is claimed gives wrong values: it is uninitialised memory.
    - A copy of an unclaimed Y (clone, cast) reads as finished: the hand-off does
      not know it, and it holds those wrong values. Claim Y itself, whole or as a
      leading row slice (any other view raises).
    - A consumer outside the graph that captured this call claims once, at its
      first call; after every later replay it reads the values that claim left
      in Y. The hand-off is host state, decided when this function runs: capture
      the producer and its consumer (or the reduce) in the same graph, so that a
      replay reruns both with the hand-off recorded at capture.

    Y's storage is the whole allocation, about (2 + 4 * split_k) / 2 times an
    [M, N] bf16 tensor (9x at split 4), for as long as Y lives, claimed or not. An
    output never claimed stays listed, storage included; once 64 are listed, each
    new deferred output finishes the oldest with the standalone reduce (or
    raises, under graph capture).
    """
    deferred = _splitk_deferrable(XQ, WQ, dtype, max_m)
    if deferred is None:
        return gemm_a8w8_bpreshuffle(XQ, WQ, x_scale, w_scale, dtype=dtype)
    from .flydsl.bpreshuffle_gemm_gfx1250 import run_gemm_a8w8_bpreshuffle_gfx1250

    kernel_name, split_k = deferred
    m, n = XQ.shape[0], WQ.shape[0]
    nbytes = _splitk_partials_offset(m, n) + split_k * m * n * 4
    entry = (split_k, m, n, torch.empty(nbytes, dtype=torch.uint8, device=XQ.device))
    Y, partials = _splitk_views(entry)
    run_gemm_a8w8_bpreshuffle_gfx1250(
        XQ, WQ, x_scale, w_scale, Y, kernel_name, partials=partials
    )
    if len(_SPLITK_DEFERRED) >= _SPLITK_DEFERRED_MAX:
        if XQ.is_cuda and torch.cuda.is_current_stream_capturing():
            # A replay would reduce into an allocation the table no longer holds.
            raise RuntimeError(
                f"gemm_a8w8_bpreshuffle_splitk_deferred: {_SPLITK_DEFERRED_MAX} "
                "deferred outputs left unclaimed during graph capture"
            )
        oldest = _SPLITK_DEFERRED.pop(next(iter(_SPLITK_DEFERRED)))
        gemm_a8w8_bpreshuffle_splitk_reduce(*_splitk_views(oldest))
    _SPLITK_DEFERRED[Y.data_ptr()] = entry
    return Y


def gemm_a8w8_bpreshuffle_splitk_partials(y: Tensor) -> Tensor | None:
    """Claim the unreduced fp32 [split_k, M, N] partials of ``y``, an output (or a
    leading row slice of one) of gemm_a8w8_bpreshuffle_splitk_deferred, or None
    when ``y`` already holds its values. Raises for any other view of a deferred
    output; a copy of one (clone, dtype cast) is not recognised and reads as None.
    The claimer must leave ``y`` reduced: hand the partials to a consumer that
    writes the row back, or to gemm_a8w8_bpreshuffle_splitk_reduce."""
    storage = y.untyped_storage()
    entry = _SPLITK_DEFERRED.get(storage.data_ptr())
    if entry is None:
        return None
    _, m, n, buf = entry
    if (
        y.data_ptr() != buf.data_ptr()
        or y.dtype != dtypes.bf16
        or y.dim() != 2
        or y.shape[0] > m
        or y.shape[1] != n
        or y.stride() != (n, 1)
    ):
        raise ValueError(
            "gemm_a8w8_bpreshuffle_splitk_partials: a deferred split-K output is "
            f"claimed whole or as a leading row slice ({m}, {n}) bf16, got {y.dtype} {tuple(y.shape)} "
            f"strides={tuple(y.stride())} at byte offset "
            f"{y.data_ptr() - buf.data_ptr()}"
        )
    return _splitk_views(_SPLITK_DEFERRED.pop(storage.data_ptr()))[1]


def gemm_a8w8_bpreshuffle_splitk_reduce(
    y: Tensor, partials: Tensor | None = None
) -> Tensor:
    """Finish a deferred split-K output in place with the standalone reduce kernel
    (the one gemm_a8w8_bpreshuffle runs); ``partials`` are its claimed partials,
    claimed here when None. A tensor that holds its values is returned as is."""
    if partials is None:
        partials = gemm_a8w8_bpreshuffle_splitk_partials(y)
        if partials is None:
            return y
    from .flydsl.bpreshuffle_gemm_gfx1250 import reduce_splitk_partials_gfx1250

    _, m, n = partials.shape
    full = torch.empty(0, dtype=y.dtype, device=y.device)
    full.set_(y.untyped_storage(), 0, (m, n), (n, 1))
    reduce_splitk_partials_gfx1250(partials, full)
    return y


# Only ``out`` is written, so it is the only argument declared mutable; the
# default mutates_args="unknown" would mark every input as written and make
# torch.compile copy them back. Returning nothing keeps the op free of outputs
# that alias an input. This is a separate op because narrowing mutates_args on
# gemm_a8w8_bpreshuffle (optional out) breaks inductor for its no-out callers.
@torch_compile_guard(mutates_args=["out"], gen_fake=lambda *args, **kwargs: None)
def gemm_a8w8_bpreshuffle_out(
    out: Tensor,  # [M, N] bf16, contiguous, caller-owned
    XQ: Tensor,  # [M, K] fp8
    WQ: Tensor,  # [N, K_w] fp8 preshuffled, K_w >= K (as gemm_a8w8_bpreshuffle)
    x_scale: Tensor,  # [M, 1] fp32
    w_scale: Tensor,  # [N, 1] fp32
) -> None:
    """gemm_a8w8_bpreshuffle written into a caller-owned buffer.

    XQ and WQ must be 2-D fp8, x_scale and w_scale fp32 with M and N elements,
    all tensors must be on one CUDA/HIP device, and ``out`` must be a contiguous
    bf16 [M, N] tensor. Strided XQ, WQ and scales are made contiguous before
    dispatch, and ``out`` must not overlap the dense tensors the kernel reads;
    a strided input may alias ``out`` because the kernel reads its copy. A
    K-padded WQ (K_w > K) gets gemm_a8w8_bpreshuffle's padded-K handling
    unchanged. Only bf16 is accepted: the FlyDSL 8-wave kernels, which many
    tuned rows select, write bf16 only.
    CK and CKTile write a dense row-major [M, N], so a strided ``out`` (e.g. a
    column slice of a wider buffer) is rejected instead of being written past
    its bounds. A dense view into a larger buffer is fine if it starts 16-byte
    aligned; CK split-K faults on an out at an odd bf16 offset. Every check runs
    before any kernel launch. Only gfx942 and gfx950 are accepted: elsewhere the
    shared dispatch reaches backends this op was never validated on (the gfx1250
    WMMA backend, or the CK MFMA fallback on RDNA).
    """
    # The dispatcher reads K from shape[-1] but the CK launcher reads size(1),
    # so any other rank would tune for one K and launch with another.
    if XQ.ndim != 2 or WQ.ndim != 2:
        raise ValueError(
            f"XQ and WQ must be 2-D; got XQ {tuple(XQ.shape)}, WQ {tuple(WQ.shape)}"
        )
    m = XQ.shape[0]
    n = WQ.shape[0]
    if out.dtype != dtypes.bf16:
        raise ValueError(f"out must be bf16, got {out.dtype}")
    # Every backend is a GPU kernel that receives raw data pointers.
    if not XQ.is_cuda:
        raise ValueError(f"XQ must be a CUDA/HIP tensor, got device {XQ.device}")
    if any(t.device != XQ.device for t in (out, WQ, x_scale, w_scale)):
        raise ValueError(
            "out, XQ, WQ, x_scale and w_scale must be on the same device; got "
            f"out={out.device}, XQ={XQ.device}, WQ={WQ.device}, "
            f"x_scale={x_scale.device}, w_scale={w_scale.device}"
        )
    if out.shape != (m, n) or not out.is_contiguous():
        raise ValueError(
            f"out must be a contiguous tensor of shape {(m, n)}; got shape "
            f"{tuple(out.shape)}, stride {tuple(out.stride())}"
        )
    # CK split-K faults on an out at an odd bf16 offset; the allocating op only
    # ever hands the kernels torch.empty storage, which is far more aligned.
    if out.data_ptr() % 16:
        raise ValueError(
            f"out must be 16-byte aligned; got data_ptr() % 16 == {out.data_ptr() % 16}"
        )
    if XQ.dtype != dtypes.fp8 or WQ.dtype != dtypes.fp8:
        raise ValueError(
            f"XQ and WQ must be {dtypes.fp8}; got XQ {XQ.dtype}, WQ {WQ.dtype}"
        )
    # Every backend reads the scales as fp32 through raw pointers.
    for name, scale, size in (("x_scale", x_scale, m), ("w_scale", w_scale, n)):
        if scale.dtype != dtypes.fp32 or scale.numel() != size:
            raise ValueError(
                f"{name} must be an fp32 tensor of {size} elements; got "
                f"dtype {scale.dtype}, shape {tuple(scale.shape)}"
            )
    if WQ.shape[-1] < XQ.shape[-1]:
        raise ValueError(
            f"gemm_a8w8_bpreshuffle_out requires WQ K >= XQ K, got WQ K="
            f"{WQ.shape[-1]}, XQ K={XQ.shape[-1]}"
        )
    # Checked after the arguments, so a call that could never launch (for
    # example CPU tensors on a host with no GPU) gets the ValueError above.
    gfx = get_gfx()
    if gfx not in ("gfx942", "gfx950"):
        raise NotImplementedError(
            f"gemm_a8w8_bpreshuffle_out is not supported on {gfx}; "
            "use gemm_a8w8_bpreshuffle"
        )
    # Tuned rows exist for M=0, but no launcher accepts an empty grid.
    if out.numel() == 0:
        return
    # CK and CKTile take only the row stride of XQ/WQ and raw scale pointers,
    # so strided inputs are copied; dense ones pass through untouched.
    if not XQ.is_contiguous():
        XQ = XQ.contiguous()
    if not WQ.is_contiguous():
        WQ = WQ.contiguous()
    if x_scale.shape != (m, 1) or not x_scale.is_contiguous():
        x_scale = x_scale.reshape(m, 1).contiguous()
    if w_scale.shape != (n, 1) or not w_scale.is_contiguous():
        w_scale = w_scale.reshape(n, 1).contiguous()
    # Every operand is dense now, so [data_ptr, data_ptr + nbytes) is its exact
    # byte range. The kernel would overwrite an input it is still reading, and
    # the schema tells torch.compile that only out is written. A strided input
    # that aliased out was copied above, so the kernel reads a safe snapshot.
    out_begin, out_end = out.data_ptr(), out.data_ptr() + out.nbytes
    for name, t in (("XQ", XQ), ("WQ", WQ), ("x_scale", x_scale), ("w_scale", w_scale)):
        if t.data_ptr() < out_end and out_begin < t.data_ptr() + t.nbytes:
            raise ValueError(f"out must not overlap {name}")
    # The launchers use the current device's stream.
    if XQ.device.index == torch.cuda.current_device():
        _gemm_a8w8_bpreshuffle_into(XQ, WQ, x_scale, w_scale, out)
    else:
        with torch.cuda.device(XQ.device):
            _gemm_a8w8_bpreshuffle_into(XQ, WQ, x_scale, w_scale, out)


# M at or above which the triton kernel beats the untuned CK fallback, which
# runs one fixed tile shape at every M. Measured per arch; do not extrapolate.
_BLOCKSCALE_TRITON_FALLBACK_MIN_M = {"gfx942": 2048, "gfx950": 384}

# Waves per CU a gfx950 FlyDSL launch needs before it is the default of an
# FP8 blockscale shape with no tuned row. Measured against the fallbacks on
# M = 1 .. 16384 x the (N, K) of the tuned tables (cu_num 256): at 2 a tenth of
# the points lose to the CK heuristic kernel, at 4 none does.
_BLOCKSCALE_UNTUNED_FLYDSL_WAVES_PER_CU = 4


@functools.lru_cache(maxsize=4096)
def _flydsl_blockscale_untuned_kernel(
    m: int, n: int, k: int, preshuffle: bool, cu_num: int
) -> str | None:
    """The FlyDSL kernel of a gfx950 FP8 blockscale shape that has no tuned
    row, or None where the fallback (CK heuristic kernel, Triton) stays.

    From the tiles alone, no shape table. With ``waves`` =
    ``_BLOCKSCALE_UNTUNED_FLYDSL_WAVES_PER_CU`` x the CUs of the device:

    * the 8-wave kernel (a 256 x 256 output tile a workgroup of 8 waves) when
      M fills the rows of one tile, the launch puts ``waves`` waves on the
      device and its workgroups hold ``waves`` K blocks (128 columns) of work
      between them; a smaller launch is over before the host has issued it,
      and the CK heuristic kernel has the shorter host path;
    * a 1-wave kernel when M is one 16-row block: the widest 16-row tile that
      still launches that many waves, else the narrowest (the most workgroups);
    * None between the two (several row blocks, each reading B again, and too
      few rows for the 8-wave tile) and where no kernel fits the shape.

    Plain B takes the first case only, from the Triton threshold
    (``_BLOCKSCALE_TRITON_FALLBACK_MIN_M``) up and without the wave count:
    its fallback there is Triton, which the 8-wave kernel beats in wall time
    at every shape it fits and in device time from that much work up; below
    the threshold the fallback is the CK heuristic kernel, which the 1-wave
    kernels do not beat reliably.
    """
    if importlib.util.find_spec("flydsl") is None:
        return None
    from .flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
        TILE_K,
        TILE_M,
        TILE_N,
        kernel_fits_shape,
        kernelInstance,
        kernels_list,
    )

    waves = _BLOCKSCALE_UNTUNED_FLYDSL_WAVES_PER_CU * cu_num
    eight = kernelInstance(preshuffle)
    workgroups = -(-m // TILE_M) * -(-n // TILE_N)
    device_bound = workgroups * (k // TILE_K) >= waves and kernel_fits_shape(
        eight, m, n, k, "gfx950"
    )
    if not preshuffle:
        if m >= _BLOCKSCALE_TRITON_FALLBACK_MIN_M["gfx950"] and device_bound:
            return eight.name
        return None
    if m >= TILE_M:
        if 8 * workgroups >= waves and device_bound:
            return eight.name
        return None
    if m > 16:
        return None
    one_block = [
        ki
        for ki in kernels_list.values()
        if ki.waves == 1
        and ki.rt == 1
        and ki.preshuffle_b
        and kernel_fits_shape(ki, m, n, k, "gfx950")
    ]
    if not one_block:
        return None
    busy = [ki for ki in one_block if -(-n // (16 * ki.ni)) >= waves]
    if busy:
        return max(busy, key=lambda ki: ki.ni).name
    return min(one_block, key=lambda ki: ki.ni).name


@functools.lru_cache(maxsize=1024)
def _warn_blockscale_split_k_row_not_bf16(n: int, k: int, dtype: torch.dtype):
    logger.warning(
        f"gemm_a8w8_blockscale N:{n}, K:{k} has split-K rows, which accumulate in "
        f"the output dtype; {dtype} output runs them without split-K."
    )


def _blockscale_triton(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype,
    *,
    group32: bool = False,
    split_k: int | None = None,
) -> Tensor:
    """Run Triton on unshuffled weights with the selected scale format."""
    if group32:
        from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale_group32 import (
            gemm_a8w8_blockscale_group32,
        )

        assert WQ.ndim == w_scale.ndim == 2, "Expected matrix weights and scales"
        group_n = 32 if w_scale.shape[0] == -(-WQ.shape[0] // 32) else 1
        return gemm_a8w8_blockscale_group32(
            XQ,
            WQ,
            x_scale,
            w_scale,
            dtype=dtype,
            weight_group_rows=group_n,
            split_k=split_k,
        )

    from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale as _gemm_a8w8_blockscale_triton,
    )

    xq = XQ if XQ.dtype != torch.uint8 else XQ.view(dtypes.fp8)
    wq = WQ if WQ.dtype != torch.uint8 else WQ.view(dtypes.fp8)
    return _gemm_a8w8_blockscale_triton(xq, wq, x_scale, w_scale, dtype=dtype)


def gemm_a8w8_blockscale_fake(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    isBpreshuffled=False,
    split_k: int | None = None,
) -> torch.Tensor:
    m = XQ.shape[0]
    n = WQ.shape[0]
    Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
    return Y


def _group32_w_scale_block(XQ, WQ, x_scale, w_scale) -> str | None:
    """ "1x32" or "32x32" for native E8M0 group32 operands (typed or uint8
    scales), else None."""
    if not (
        x_scale.dtype in (dtypes.fp8_e8m0, torch.uint8)
        and w_scale.dtype in (dtypes.fp8_e8m0, torch.uint8)
        and XQ.ndim == WQ.ndim == 2
        and x_scale.shape == (XQ.shape[0], XQ.shape[1] // 32)
    ):
        return None
    n, k = WQ.shape
    if w_scale.shape == (n, k // 32):
        return "1x32"
    if w_scale.shape == (-(-n // 32), k // 32):
        return "32x32"
    return None


def gemm_a8w8_blockscale_group32_supported(
    w_scale_block: str, bpreshuffle: bool = False
) -> bool:
    """Whether this arch has a group32 GEMM (E8M0 scales, ``w_scale_block``
    "1x32" or "32x32") for the weight's layout: the Triton one
    `gemm_a8w8_blockscale` runs for a row-major weight, the FlyDSL one
    `gemm_a8w8_blockscale_bpreshuffle` routes a (16, 16)-preshuffled weight to."""
    assert w_scale_block in ("1x32", "32x32"), f"{w_scale_block=} is not group32"
    if not bpreshuffle:
        # gemm_a8w8_blockscale_group32's own gate.
        return get_gfx() == "gfx950"
    from .flydsl.batched_gemm_a8w8 import bmm_a8w8_mxfp8_supported

    return bmm_a8w8_mxfp8_supported(w_scale_block)


_MXSCALE_BPRESHUFFLE_KEYS = ["gfx", "cu_num", "M", "N", "K", "w_scale_block"]

MXSCALE_BMM_KERNEL_ID = "bmm"
# gfx950's gemm_a8w8_mxfp8 kernels (flydsl.gemm_a8w8_mxfp8) on the same raw
# scales, tuned against bmm by the mxfp8 tuner's --mxscale_table.
MXSCALE_MXFP8_KERNEL_ID = "mxfp8"
_MXSCALE_RAW_KERNEL_IDS = (MXSCALE_BMM_KERNEL_ID, MXSCALE_MXFP8_KERNEL_ID)


@functools.cache
def _load_mxscale_bpreshuffle_tuned() -> dict:
    """{(gfx, cu_num, M, N, K, w_scale_block): row} of the e8m0 block-scale
    table for preshuffled weights."""
    path = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE
    df = with_mxscale_w_scale_block(pd.read_csv(path), path).drop_duplicates()
    # A blank cell read as 128x128 can repeat a 128x128 row's shape. Keep the
    # fastest, as the merge does.
    timed = "us" in df
    if timed:
        df = df.sort_values("us", kind="stable")
    repeated = df.duplicated(_MXSCALE_BPRESHUFFLE_KEYS)
    if repeated.any():
        logger.warning(
            f"{path}: {int(repeated.sum())} rows repeat a tuned shape; "
            f"using the {'fastest' if timed else 'first'} row of each."
        )
        df = df[~repeated]
    return df.set_index(_MXSCALE_BPRESHUFFLE_KEYS).to_dict("index")


@functools.cache
def _mxscale_bpreshuffle_tuned_nk() -> frozenset:
    """(gfx, cu_num, N, K, w_scale_block) of every row of the table above. A
    shape outside this set has no row at any M (padded or not), so its lookup
    can answer None without walking the padded-M levels."""
    return frozenset(
        (key[0], key[1], key[3], key[4], key[5])
        for key in _load_mxscale_bpreshuffle_tuned()
    )


# (gfx, N, K, w_scale_block) already reported as untuned. Prefill sees a new M
# almost every step, and the per-M cache below cannot absorb that, so the miss
# is logged once per weight shape instead of once per M (the kernel the
# heuristic picks is unaffected).
_MXSCALE_UNTUNED_REPORTED: set = set()


@functools.lru_cache(maxsize=1024)
def get_mxscale_bpreshuffle_config(m: int, n: int, k: int, w_scale_block: str):
    """Tuned row of an e8m0 block-scale GEMM on preshuffled weights, at M or a
    padded M; None when untuned. Cached per shape; a miss is reported once per
    (N, K, w_scale_block)."""
    warm_up_tuned_shape(
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE,
        n,
        k,
        w_scale_block=w_scale_block,
    )
    gfx, cu_num = get_gfx(), get_cu_num()
    # A0 bring-up: reuse gfx1250 family tuned rows when strict has none.
    if base_gfx_arch(gfx) != gfx and gfx not in {
        key[0] for key in _mxscale_bpreshuffle_tuned_nk()
    }:
        gfx = base_gfx_arch(gfx)
    if (gfx, cu_num, n, k, w_scale_block) not in _mxscale_bpreshuffle_tuned_nk():
        # No row for this N/K at any M: same answer as the walk below.
        row, padded_m = None, m
    else:
        row, padded_m = find_padded_m_row(
            _load_mxscale_bpreshuffle_tuned(),
            lambda pm: (gfx, cu_num, pm, n, k, w_scale_block),
            m,
            n,
            k,
        )
    if row is not None and row.get("libtype") == "flydsl":
        from .flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
            is_compute_wmma_kernel_name,
            parse_wmma_kernel_name,
        )

        kernel_name = str(row["kernelName"])
        wmma_config = parse_wmma_kernel_name(kernel_name)
        # A padded row must not send a decode M below a compute kernel's
        # full M tile; kernel_fits_shape rejects that cluster-barrier case.
        if (
            wmma_config is not None
            and is_compute_wmma_kernel_name(kernel_name)
            and m < wmma_config["tile_m"]
        ):
            row = None
    if row is None:
        report_key = (gfx, n, k, w_scale_block)
        if report_key not in _MXSCALE_UNTUNED_REPORTED:
            _MXSCALE_UNTUNED_REPORTED.add(report_key)
            logger.warning(
                f"mxscale bpreshuffle M:{m}, N:{n}, K:{k}, w_scale {w_scale_block} is "
                f"untuned on {gfx}; the flydsl batched GEMM heuristic picks its kernel. "
                f"(Reported once per N/K/w_scale; other untuned M are not logged.)"
            )
    elif AITER_LOG_TUNED_CONFIG:
        logger.info(
            f"mxscale bpreshuffle M:{m}, N:{n}, K:{k}, w_scale {w_scale_block} is "
            f"tuned at padded_M {padded_m} on {gfx}: {row['kernelName']}"
        )
    return row


# The blockscale x_scale block: a 1x128 x_scale has column-major bytes.
_BLOCKSCALE_X_BLOCK = 128


def _mxfp8_8wave_row(config: dict | None) -> bool:
    """Whether a tuned mxscale bpreshuffle row is a kernelId "mxfp8" row naming
    gfx950's 8-wave kernel (not mxpsh or bmm)."""
    if config is None or str(config["kernelId"]) != MXSCALE_MXFP8_KERNEL_ID:
        return False
    from .flydsl.gemm_a8w8_mxfp8_8wave import NAME_PREFIX

    return str(config["kernelName"]).startswith(f"{NAME_PREFIX}_")


def mxscale_bpreshuffle_8wave_kernel(m: int, n: int, k: int) -> str | None:
    """The tuned kernel name ``gemm_a8w8_blockscale_bpreshuffle`` runs for a
    1x32 E8M0 GEMM of these shapes with a bf16 output when that kernel is
    gfx950's unsplit 8-wave mxfp8 GEMM, else None: a bmm or mxpsh row, no tuned
    row, a tail-split (``_ns``) 8-wave row, or an M x N x K past the 8-wave
    kernel's 32-bit indexing.

    That kernel also reads both scales pre-shuffled, faster than row-major: the
    layout ``aiter.ops.shuffle.shuffle_scale`` writes (rows padded to 256, K a
    multiple of 256), flattened to 1-D. A caller that writes the activation
    scales itself can write that layout for exactly the GEMMs this names and
    pass both with ``gemm_a8w8_blockscale_bpreshuffle(...,
    scales_preshuffled=True)``. The 8-wave kernel runs a tail split only on
    row-major scales, so a split row is left out. For one weight the answer
    can change with M (other rows run bmm or mxpsh on row-major scales), so
    such a caller keeps the weight's scales in both layouts. Pre-shuffled
    calls run aiter's kernel and are not offered to a plugin provider, even
    one enabled for ``gemm_a8w8_blockscale_bpreshuffle``; the answer does not
    depend on the plugin state.
    """
    config = get_mxscale_bpreshuffle_config(m, n, k, "1x32")
    if not _mxfp8_8wave_row(config) or config["libtype"] != "flydsl":
        return None
    from .flydsl.gemm_a8w8_mxfp8_8wave import (
        fits_shape,
        parse_mxfp8_8wave_kernel_name,
    )

    name = str(config["kernelName"])
    parsed = parse_mxfp8_8wave_kernel_name(name)
    if parsed is None or parsed["n_split"] > 1 or not fits_shape(m, n, k):
        return None
    return name


def _preshuffled_group32(XQ, WQ, x_scale, w_scale) -> bool:
    """Whether the scales are a pre-shuffled 1x32 E8M0 pair, with ``XQ``, ``WQ``
    and both scales on one GPU: 1-D (typed or uint8), ``shuffle_scale``'s layout
    over rows padded to 256. The 8-wave kernel takes raw pointers, so an
    operand on the host or another device is refused here rather than read by
    the GPU."""
    if not (
        XQ.is_cuda
        and WQ.device == x_scale.device == w_scale.device == XQ.device
        and XQ.ndim == WQ.ndim == 2
        and x_scale.ndim == w_scale.ndim == 1
        and x_scale.dtype in (dtypes.fp8_e8m0, torch.uint8)
        and w_scale.dtype in (dtypes.fp8_e8m0, torch.uint8)
    ):
        return False
    (m, k), n = XQ.shape, WQ.shape[0]
    padded_m, padded_n = -(-m // 256) * 256, -(-n // 256) * 256
    return (
        x_scale.numel() == padded_m * k // 32 and w_scale.numel() == padded_n * k // 32
    )


def _gemm_mxscale_bpreshuffle_preshuffled(XQ, WQ, x_scale, w_scale, Y):
    """A pre-shuffled 1x32 pair on (16, 16)-preshuffled weights, into ``Y``: the
    8-wave kernel of the tuned row (`mxscale_bpreshuffle_8wave_kernel`), the
    only one that reads that layout."""
    (m, k), n = XQ.shape, WQ.shape[0]
    if not _preshuffled_group32(XQ, WQ, x_scale, w_scale):
        raise ValueError(
            "scales_preshuffled=True takes a 1-D 1x32 e8m0 pair in "
            "aiter.ops.shuffle.shuffle_scale's layout (rows padded to 256), with "
            f"XQ, WQ and both scales on one GPU, got x_scale {tuple(x_scale.shape)} "
            f"{x_scale.dtype} on {x_scale.device}, w_scale {tuple(w_scale.shape)} "
            f"{w_scale.dtype} on {w_scale.device}, XQ on {XQ.device}, WQ on "
            f"{WQ.device} for M={m} N={n} K={k}"
        )
    if Y.device != XQ.device:
        # Its raw pointer is the kernel's output, as the operands' are inputs.
        raise ValueError(
            f"scales_preshuffled=True writes an output on XQ's device {XQ.device}, "
            f"got one on {Y.device}"
        )
    kernel = mxscale_bpreshuffle_8wave_kernel(m, n, k)
    if kernel is None or Y.dtype != dtypes.bf16:
        raise ValueError(
            f"pre-shuffled 1x32 e8m0 scales run the 8-wave kernel only: bf16 output "
            f"and a GEMM mxscale_bpreshuffle_8wave_kernel names, got M={m} N={n} "
            f"K={k} dtype={Y.dtype} (kernel {kernel})"
        )
    from .flydsl.gemm_a8w8_mxfp8_8wave import run_gemm_a8w8_mxfp8_8wave

    e8m0 = dtypes.fp8_e8m0
    return run_gemm_a8w8_mxfp8_8wave(
        XQ, WQ, x_scale.view(e8m0), w_scale.view(e8m0), Y, kernel
    )


def _gemm_mxscale_bpreshuffle(XQ, WQ, x_scale, w_scale, Y):
    """E8M0 block-scale GEMM on (16, 16)-preshuffled weights, scales raw (as
    quantized): a 128-wide x_scale has column-major bytes (blockscale), a
    32-wide one is row-major (group32/MX). A tuned row's kernelId names the
    backend: "mxfp8" is gfx950's FlyDSL MXFP8 dispatcher (run_gemm_a8w8_mxfp8_gfx950),
    which runs the row's mxpsh, 8-wave, 4-wave or K-wave kernelName; "bmm" the flydsl
    batched GEMM (flydsl.batched_gemm_a8w8) run with B = 1.
    Both are tuned with the x_scale block that goes with the w_scale's (1x128
    with 128x128, else 1x32); untuned shapes and other x_scale blocks run bmm
    under its heuristic."""
    m, k = XQ.shape
    n = WQ.shape[0]
    w_scale_block = mxscale_w_scale_block(tuple(w_scale.shape), n, k)
    x_block = k // x_scale.shape[-1]
    # Rows are tuned with the x_scale block that goes with their w_scale's
    # (1x128 with 128x128, else 1x32); bmm reads every other pairing too, its
    # heuristic picks.
    paired = x_block == (_BLOCKSCALE_X_BLOCK if w_scale_block == "128x128" else 32)
    config = get_mxscale_bpreshuffle_config(m, n, k, w_scale_block) if paired else None
    if config is not None and config["libtype"] == "opus":
        from csrc.opus_gemm.opus_gemm_common import (
            a8w8_mxscale_bpreshuffle_supports_shape,
            get_kernel_instance,
        )

        kid = int(config["kernelId"])
        gfx, cu_num = get_gfx(), get_cu_num()
        instance = get_kernel_instance(
            gfx, "a8w8_blockscale_bpreshuffle", kid, cu_num=cu_num
        )
        if instance is None:
            raise ValueError(f"Unknown or unavailable OPUS MXFP8 bpreshuffle kid {kid}")
        if (
            w_scale_block == "128x128"
            and x_block == 128
            and Y.dtype == dtypes.bf16
            and a8w8_mxscale_bpreshuffle_supports_shape(instance, m, n, k)
        ):
            from .opus import opus_gemm

            return opus_gemm(
                XQ,
                WQ,
                Y,
                kid=kid,
                family="a8w8_blockscale_bpreshuffle",
                layout="bpreshuffle",
                x_scale=x_scale,
                w_scale=w_scale,
            )
        # A padded-M lookup can select a kernel that does not support the original M.
        config = None
    if _mxfp8_8wave_row(config):
        from .flydsl.gemm_a8w8_mxfp8_8wave import fits_shape

        # A padded-M lookup (any M above 8192 can take the 8192 row) can hand an
        # 8-wave row an M past its 32-bit bound: run bmm's heuristic, as untuned.
        if not fits_shape(m, n, k):
            config = None
    backend = None if config is None else str(config["kernelId"])
    if config is not None and (
        config["libtype"] != "flydsl" or backend not in _MXSCALE_RAW_KERNEL_IDS
    ):
        raise NotImplementedError(
            f"mxscale bpreshuffle row {config['libtype']}/{config['kernelId']} "
            f"has no implementation"
        )
    if Y.dtype != dtypes.bf16:
        # OPUS and the gfx950 BMM write BF16 only. The mxpsh runner supports
        # FP16 and consumes the same raw E8M0 scales and preshuffled weights.
        from .flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

        kernel_name = (
            str(config["kernelName"]) if backend == MXSCALE_MXFP8_KERNEL_ID else None
        )
        return run_gemm_a8w8_mxfp8_gfx950(
            XQ, WQ, x_scale, w_scale, Y, kernel_name, w_scale_block
        )
    if backend == MXSCALE_MXFP8_KERNEL_ID:
        from .flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

        return run_gemm_a8w8_mxfp8_gfx950(
            XQ, WQ, x_scale, w_scale, Y, str(config["kernelName"]), w_scale_block
        )
    from .flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8

    run_bmm_a8w8_mxfp8(
        XQ.view(m, 1, k),
        WQ.view(1, n, k),
        x_scale.view(m, 1, x_scale.shape[-1]),
        w_scale.view(1, *w_scale.shape),
        Y.view(m, 1, n),
        kernel_name=None if config is None else config["kernelName"],
        x_scale_transposed=x_block == _BLOCKSCALE_X_BLOCK,
    )
    return Y


def _gemm_a8w8_blockscale_native(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    isBpreshuffled: bool = False,
    split_k: int | None = None,
) -> torch.Tensor:
    """The body of :func:`gemm_a8w8_blockscale`, which routes to no provider.

    The public name is a routed custom op, whose fake runs in place of the
    body on FakeTensors. The FlyDSL AOT replay (``aiter/aot/flydsl/gemm.py``)
    calls this one, so that its dry run reaches the FlyDSL kernels of the
    tuned rows, as the bpreshuffle replay names ``out=``.
    """
    is_group32 = _group32_w_scale_block(XQ, WQ, x_scale, w_scale) is not None
    # A malformed byte-scale layout must not fall through to FP32 CK dispatch.
    assert (
        is_group32 or x_scale.dtype == w_scale.dtype == dtypes.fp32
    ), "Expected E8M0 group32 scale shapes (typed or uint8), or FP32 128x128 scales"
    assert (
        split_k is None or is_group32
    ), "split_k override requires native group32 operands"
    assert dtype in (dtypes.bf16, dtypes.fp16) or (
        is_group32 and dtype == dtypes.fp32
    ), f"Output {dtype=} is currently not supported in gemm_a8w8"
    m = XQ.shape[0]
    n = WQ.shape[0]
    k = XQ.shape[1]
    if m == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before any of the
        # branches below reach a tuned lookup or a kernel launch.
        return torch.empty(m, n, dtype=dtype, device=XQ.device)
    if isBpreshuffled:
        if is_group32:
            assert (
                split_k is None
            ), "preshuffled group32 GEMM takes its split from the tuned table"
            e8m0 = dtypes.fp8_e8m0
            # Already inside this op's custom-op body (always real, eager
            # tensors: tracing uses gemm_a8w8_blockscale_fake), so the nested
            # op's body is called directly instead of dispatching
            # torch.ops.aiter.gemm_a8w8_blockscale_bpreshuffle a second time.
            #
            # The target is the native body rather than the public spelling:
            # with no output buffer named, the public one now routes, and a
            # provider serving this nested call would be both the second
            # dispatch this avoids and a different kernel inside what the
            # caller asked AITER to compute. A rebound module attribute (e.g.
            # monkeypatched) is still called.
            bpreshuffle = _gemm_a8w8_blockscale_bpreshuffle_native
            return bpreshuffle(XQ, WQ, x_scale.view(e8m0), w_scale.view(e8m0), dtype)
        if get_gfx() in ["gfx950"] and m >= 16 and k >= 512 and dtype == dtypes.bf16:
            Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
            return gfx950_a8w8_blockscale_ASM(XQ, WQ, x_scale, w_scale, Y)
        else:
            assert 0, "asm kernel only support B preshuffle and m >= 16"

    tuned_file = (
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32_FILE
        if is_group32
        else AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE
    )
    config = get_CKGEMM_config(m, n, k, tuned_file)
    if config is not None:
        libtype = config["libtype"]
        if libtype == "triton":
            return _blockscale_triton(
                XQ, WQ, x_scale, w_scale, dtype, group32=is_group32, split_k=split_k
            )
        # CK/CKTile currently consume FP32 128x128 scales. A misconfigured
        # group32 row must fail instead of reinterpreting its E8M0 bytes.
        assert not is_group32, f"Unsupported libtype {libtype} for group32 GEMM"
        splitK = int(config.get("splitK", 0))
        if splitK > 0 and dtype != dtypes.bf16 and libtype in ("ck", "cktile"):
            _warn_blockscale_split_k_row_not_bf16(n, k, dtype)
            splitK = 0
        kernelName = str(config.get("kernelName", ""))
        Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
        if libtype == "ck":
            return gemm_a8w8_blockscale_ck(
                XQ,
                WQ,
                x_scale,
                w_scale,
                Y,
                splitK=splitK,
                kernelName=kernelName,
            )
        elif libtype == "cktile":
            return gemm_a8w8_blockscale_cktile(
                XQ,
                WQ,
                x_scale,
                w_scale,
                Y,
                splitK=splitK,
                kernelName=kernelName,
            )
        elif libtype == "flydsl":
            return gemm_a8w8_blockscale_flydsl(XQ, WQ, x_scale, w_scale, Y, config)
        else:
            assert 0, f"Unsupported libtype {libtype} for gemm_a8w8_blockscale"

    if is_group32 or not _hip_blockscale_supported():
        return _blockscale_triton(
            XQ, WQ, x_scale, w_scale, dtype, group32=is_group32, split_k=split_k
        )
    gfx = get_gfx()
    min_m = _BLOCKSCALE_TRITON_FALLBACK_MIN_M.get(gfx)
    if min_m is not None and m >= min_m:
        if gfx == "gfx950" and dtype == dtypes.bf16:
            name = _flydsl_blockscale_untuned_kernel(m, n, k, False, get_cu_num())
            if name is not None:
                Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
                return gemm_a8w8_blockscale_flydsl(
                    XQ, WQ, x_scale, w_scale, Y, {"kernelName": name}
                )
        return _blockscale_triton(XQ, WQ, x_scale, w_scale, dtype)
    Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
    try:
        return gemm_a8w8_blockscale_ck(XQ, WQ, x_scale, w_scale, Y)
    except RuntimeError as e:
        raise RuntimeError(
            f"gemm_a8w8_blockscale failed for shape M={m}, N={n}, K={k}, "
            f"{dtype=}, config={config}: {e}"
        ) from e


@_route(op="gemm_a8w8_blockscale", fake=gemm_a8w8_blockscale_fake, mutates_args=[])
@torch_compile_guard(mutates_args=[], gen_fake=gemm_a8w8_blockscale_fake)
def gemm_a8w8_blockscale(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    isBpreshuffled: bool = False,
    split_k: int | None = None,
) -> torch.Tensor:
    """Blockscaled A8W8 GEMM with configuration-first backend dispatch.

    Native E8M0 group32 scales (typed tensors or uint8 views) use
    AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32;
    FP32 128x128 scales use AITER_CONFIG_GEMM_A8W8_BLOCKSCALE. Both tables are
    queried through get_CKGEMM_config before choosing a fallback. A split-K CK
    or CK-Tile row runs without split-K for output other than BF16. Group32
    currently supports libtype="triton", also its default on a config miss.
    Triton tile and split-K parameters come from its own tuning tables.
    For native group32 operands, split_k optionally overrides the positive
    partition count without changing configured backend selection.
    Group32 with isBpreshuffled (weights shuffled (16, 16)) goes to
    gemm_a8w8_blockscale_bpreshuffle's E8M0 route and its
    AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE table.

    Returns a newly allocated ``[M, N]`` tensor of ``dtype``; there is no
    caller-owned output buffer on this contract. ``gemm_a8w8_blockscale_bpreshuffle``
    is the one that takes an ``out=``.
    """
    return _gemm_a8w8_blockscale_native(
        XQ, WQ, x_scale, w_scale, dtype, isBpreshuffled, split_k
    )


def flatmm_a8w8_blockscale_ASM(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype=dtypes.fp16,
):
    assert dtype in [
        dtypes.fp16,
    ], f"Output {dtype=} is currently not supported in gemm_a8w8"
    m = XQ.shape[0]
    n = WQ.shape[0]
    # k = XQ.shape[-1]
    Y = torch.empty(m, n, dtype=dtype, device=XQ.device)
    return flatmm_a8w8_blockscale_asm(XQ, WQ, x_scale, w_scale, Y)


@functools.lru_cache(maxsize=1024)
def _flydsl_mxfp8_fallback_kernel(
    m: int, n: int, k: int, a_preshuffle: bool = False, mx32: bool = False
):
    """Best-effort gfx1250 mxfp8 kernel for a shape with no tuned row.

    ``mx32``: A scale is row-major 1x32 and B scale is 32x4 shuffled;
    tile_n must be a multiple of 32.
    """
    from ..ops.flydsl.gemm_tune.flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common import (
        is_compute_kernel,
        kernel_fits_shape,
        kernels_list,
    )

    # A-preshuffle packs adjacent row pairs, so an odd M has no valid pairing.
    if a_preshuffle and m % 2:
        return None
    fits = [
        ki
        for ki in kernels_list.values()
        if kernel_fits_shape(ki, m, n, k)
        and not (mx32 and (ki.a_preshuffle or ki.tile_n % 32))
    ]
    if not fits:
        return None
    want_tm = min(256, max(16, 1 << (m - 1).bit_length()))
    compute = [ki for ki in fits if is_compute_kernel(ki)]
    if compute:
        return min(
            compute,
            key=lambda x: (
                abs(x.tile_m - want_tm),
                -(x.cluster_m * x.cluster_n),
                x.split_k,
                x.persistent_n_tiles,
                -x.tile_n,
                -x.num_buffers,
            ),
        )
    return min(fits, key=lambda x: (abs(x.tile_m - want_tm), -x.tile_n, -x.tile_k))


def gemm_a8w8_blockscale_bpreshuffle_fake(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    out: Tensor | None = None,
    scales_preshuffled: bool = False,
) -> Tensor:
    # Must mirror the real signature (incl. out=): the abstract_impl forwards the
    # out= kwarg here at trace time. When out is given the real fn returns it, so
    # the fake returns it too (preserves tensor identity for mutation/aliasing).
    if out is not None:
        return out
    return torch.empty(XQ.shape[0], WQ.shape[0], dtype=dtype, device=XQ.device)


@functools.lru_cache(maxsize=1024)
def _warn_blockscale_asm_row_not_bf16(n: int, k: int, dtype: torch.dtype):
    logger.warning(
        f"gemm_a8w8_blockscale_bpreshuffle N:{n}, K:{k} has asm-tuned rows, which "
        f"only write bf16; {dtype} output uses the CK heuristic instead."
    )


# AITER exposes the shuffled-b weight layout as its own public function. It is a
# layout, not a backend, so the name is allowed here -- but the two are not
# independent: gemm_a8w8_blockscale with isBpreshuffled delegates to this one's
# E8M0 route. Whether they should converge is #7150's question, not this one's;
# routing them as they are keeps this pilot out of a public API change.
def _gemm_a8w8_blockscale_bpreshuffle_native(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    out: Tensor | None = None,
    scales_preshuffled: bool = False,
) -> Tensor:
    """Block-scaled A8W8 GEMM whose weight is already in MFMA-fragment order.

    Same math as :func:`gemm_a8w8_blockscale`, but ``WQ`` was permuted by
    ``shuffle_weight(w, layout=(16, 16))`` at load time. It is a separate
    contract rather than a flag for the reason the batched pair gives: the
    shuffled weight has the SAME shape, dtype and strides as the row-major
    one, so a kernel built for the other layout reads the right bytes in the
    wrong order and returns a plausible wrong answer instead of failing.

    Args:
        XQ: ``[M, K]`` fp8 activation.
        WQ: ``[N, K]`` fp8 weight, ``(16, 16)``-preshuffled.
        x_scale: per-block activation scales -- ``[M, K // 32]`` e8m0 for the
            group32 path, else the 128x128 fp32 layout.
        w_scale: the matching weight scales.
        dtype: output dtype; ``bf16`` or ``fp16``.
        out: optional caller-owned ``[M, N]`` output buffer, so the result
            lands at a FIXED address -- what lets this GEMM's consumer be
            captured into a cudagraph without a per-step input copy. Must
            match ``(M, N)``, ``dtype`` and device. Not every backend can
            honour it: the triton fallbacks self-allocate and assert rather
            than silently return a different address.
        scales_preshuffled: both scales are a 1x32 e8m0 pair in
            ``aiter.ops.shuffle.shuffle_scale``'s layout, flattened to 1-D
            (rows padded to 256, K a multiple of 256), instead of row-major.
            See :func:`gemm_a8w8_blockscale_bpreshuffle`.

    Returns the output tensor -- ``out`` itself when one was passed.
    """
    assert dtype in [
        dtypes.bf16,
        dtypes.fp16,
    ], f"Output {dtype=} is currently not supported in gemm_a8w8"
    m = XQ.shape[0]
    n = WQ.shape[0]
    k = XQ.shape[1]
    # `out`: optional caller-owned output buffer so the result lands at a FIXED
    # address (needed to capture this GEMM's consumer into a cudagraph without a
    # per-step input copy). The ck/cktile/asm/opus/flydsl paths below take Y
    # positionally and write into it, so honoring `out` there is free. The
    # triton-fallback branches self-allocate their output and CANNOT honor `out`
    # -> raise rather than silently returning a different address.
    if out is not None:
        # a ValueError, not an assert: the backends write [m, n] through a raw
        # address, and python -O would drop the assert
        if out.shape != (m, n) or out.dtype != dtype or out.device != XQ.device:
            raise ValueError(
                f"gemm_a8w8_blockscale_bpreshuffle: out buffer {tuple(out.shape)}/"
                f"{out.dtype} != expected ({m},{n})/{dtype}"
            )
        Y = out
    else:
        Y = torch.empty(m, n, dtype=dtype, device=XQ.device)

    if m == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before any of the
        # branches below reach a tuned lookup or a kernel launch.
        return Y

    if scales_preshuffled:
        # The 8-wave kernel of the tuned row, on scales it reads as given: a
        # 1-D pair must not fall through to the row-major dispatch below.
        _gemm_mxscale_bpreshuffle_preshuffled(XQ, WQ, x_scale, w_scale, Y)
        return Y

    if (
        x_scale.dtype == dtypes.fp8_e8m0
        and w_scale.dtype == dtypes.fp8_e8m0
        and tuple(x_scale.shape) == (m, k // 32)
    ):
        # group32 (1x32 row-major x_scale): the flydsl batched GEMM at B = 1
        # when the running arch has a kernel for this w_scale block; flydsl
        # picks it.
        from .flydsl.batched_gemm_a8w8 import bmm_a8w8_mxfp8_supported

        if bmm_a8w8_mxfp8_supported(mxscale_w_scale_block(tuple(w_scale.shape), n, k)):
            return _gemm_mxscale_bpreshuffle(XQ, WQ, x_scale, w_scale, Y)

    use_gfx1250_flydsl_or_triton_mxfp8_128 = (
        is_gfx1250_family(get_gfx())
        and x_scale.dtype == dtypes.fp8_e8m0
        and w_scale.dtype == dtypes.fp8_e8m0
    )
    if use_gfx1250_flydsl_or_triton_mxfp8_128:
        config = get_mxscale_bpreshuffle_config(
            m, n, k, mxscale_w_scale_block(tuple(w_scale.shape), n, k)
        )
        # A tuned triton/gluon row wins over flydsl on the SAME mxfp8_128
        # operands: gemm_afp8wfp8_preshuffle consumes the e8m0 scales natively
        # (wmma_scaled on gluon / dot_scaled on triton), so unlike the fp32
        # blockscale path further down there is no scale widening, and the (N, K)
        # shuffled weight + column-major x_scale layout is a direct fit.
        # Deliberately checked BEFORE the FlyDSL availability gate so a
        # triton-tuned shape does not require FlyDSL to be installed.
        if config is not None and config["libtype"] == "triton":
            from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import (
                gemm_afp8wfp8_preshuffle as _gemm_afp8wfp8_preshuffle_triton,
            )

            # Same convention as the fp32 blockscale triton branch below:
            # kernelName optionally carries the backend hint ("triton"/"gluon"),
            # anything else -> None (auto gluon->triton detection).
            kernelName = str(config.get("kernelName", ""))
            backend = kernelName if kernelName in ("triton", "gluon") else None
            return _gemm_afp8wfp8_preshuffle_triton(
                XQ,
                WQ,
                # wmma_scaled/dot_scaled take uint8-typed scale operands; e8m0 is
                # bit-identical, so a view is the whole conversion.
                x_scale.view(torch.uint8),
                w_scale.view(torch.uint8),
                dtype=dtype,
                y=Y,  # honor caller out= (zero-copy); Y = out or fresh empty
                x_scale_group_size=128,
                # The mxfp8_128 contract, not a guess: x_scale bytes are
                # column-major (K // 128, M) -- what per_group_quant_hip(
                # transpose_scale=True) emits, and what the flydsl runner
                # hard-codes as x_scale_transposed=True. It is NOT inferable from
                # strides here: that buffer is a contiguous (M, K // 128) tensor
                # whose *bytes* are transposed, so the stride(0) != 1 probe the
                # fp32 branches use would read it as row-major.
                is_x_scale_transposed=True,
                backend=backend,
            )
        if config is not None and config["libtype"] == "flydsl":
            return gemm_a8w8_mxfp8_128_bpreshuffle_flydsl(
                XQ, WQ, x_scale, w_scale, Y, config
            )

        ki = _flydsl_mxfp8_fallback_kernel(m, n, k)
        if ki is not None:
            logger.warning(
                f"[gfx1250] gemm_a8w8_blockscale_bpreshuffle untuned "
                f"M={m}, N={n}, K={k}; falling back to flydsl kernel '{ki.name}'."
            )
            return gemm_a8w8_mxfp8_128_bpreshuffle_flydsl(
                XQ, WQ, x_scale, w_scale, Y, {"kernelName": ki.name}
            )

    # E8M0 block scales take the flydsl GEMMs on raw scales (bmm or
    # gemm_a8w8_mxfp8, as the tuned row says), FP32 ones CK / asm below.
    if (
        get_gfx() == "gfx950"
        and x_scale.dtype == dtypes.fp8_e8m0
        and w_scale.dtype == dtypes.fp8_e8m0
    ):
        return _gemm_mxscale_bpreshuffle(XQ, WQ, x_scale, w_scale, Y)

    # temporarily guard scale that are not fp32.
    if x_scale.dtype == dtypes.fp8_e8m0:
        x_scale = x_scale.to(dtypes.fp32)
    if w_scale.dtype == dtypes.fp8_e8m0:
        w_scale = w_scale.to(dtypes.fp32)

    if not _hip_blockscale_supported():
        # No CK code object for this arch -> triton preshuffle. WQ is already
        # (16,16)-shuffled (the only blockscale layout) == triton's (N//16, K*16)
        # view; x_scale is column-major. Direct fit.
        from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
            gemm_a8w8_blockscale_preshuffle as _gemm_a8w8_blockscale_preshuffle_triton,
        )

        xq = XQ if XQ.dtype != torch.uint8 else XQ.view(dtypes.fp8)
        wq = WQ if WQ.dtype != torch.uint8 else WQ.view(dtypes.fp8)
        # Explicit config (no PRESHUFFLED tuning file on main yet); mirrors the
        # gfx1201 non-preshuffle M_LEQ_8 default.
        _fallback_cfg = {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 16,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 1,
            "num_warps": 4,
            "num_stages": 2,
            "waves_per_eu": 8,
            "matrix_instr_nonkdim": 16,
            "cache_modifier": ".cg",
            "NUM_KSPLIT": 1,
            "kpack": 2,
        }
        # triton impl accepts a pre-allocated `y=` -> forward `out` (zero-copy).
        return _gemm_a8w8_blockscale_preshuffle_triton(
            xq,
            wq.reshape(n // 16, k * 16),
            x_scale,
            w_scale,
            dtype=dtype,
            y=Y,  # honor caller out= (zero-copy); Y = out or fresh empty
            config=_fallback_cfg,
            is_x_scale_tranposed=x_scale.stride(0) != 1,
        )

    from aiter.ops.opus._arch import _device_arch_and_cu

    gfx, cu = _device_arch_and_cu(XQ.device)
    config = get_CKGEMM_config(
        m,
        n,
        k,
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE,
        gfx=gfx,
        cu_num=cu,
    )
    # Triton path first: it allocates its own output, so skip the Y buffer the
    # ck/asm paths below need.
    if (config is not None and config["libtype"] == "triton") or gfx == "gfx1250":
        # kernelName optionally carries the backend hint ("triton"/"gluon");
        # anything else -> None (auto gluon->triton detection). config=None lets
        # the triton impl load its own tuned config internally. WQ is already
        # (16,16)-shuffled == triton's (N//16, K*16) view; x_scale is
        # column-major -> direct fit.
        from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
            gemm_a8w8_blockscale_preshuffle as _gemm_a8w8_blockscale_preshuffle_triton,
        )

        kernelName = str(config.get("kernelName", "")) if config is not None else ""
        backend = kernelName if kernelName in ("triton", "gluon") else None
        xq = XQ if XQ.dtype != torch.uint8 else XQ.view(dtypes.fp8)
        wq = WQ if WQ.dtype != torch.uint8 else WQ.view(dtypes.fp8)
        # The triton impl accepts a pre-allocated output via `y=`; forward `out`
        # so the result lands at the caller's fixed address (zero-copy path).
        return _gemm_a8w8_blockscale_preshuffle_triton(
            xq,
            wq.reshape(n // 16, k * 16),
            x_scale,
            w_scale,
            dtype=dtype,
            y=Y,  # honor caller out= (zero-copy); Y = out or fresh empty
            backend=backend,
            is_x_scale_tranposed=x_scale.stride(0) != 1,
        )
    if config is not None:
        libtype = config["libtype"]
        kernelName = str(config.get("kernelName", ""))
        if libtype == "cktile":
            return gemm_a8w8_blockscale_bpreshuffle_cktile(
                XQ, WQ, x_scale, w_scale, Y, kernelName=kernelName
            )
        elif libtype == "ck":
            return gemm_a8w8_blockscale_bpreshuffle_ck(
                XQ, WQ, x_scale, w_scale, Y, kernelName=kernelName
            )
        elif libtype == "asm":
            if dtype == dtypes.bf16:
                splitK = config["splitK"]
                return gemm_a8w8_blockscale_bpreshuffle_asm(
                    XQ, WQ, Y, x_scale, w_scale, splitK=splitK, kernelName=kernelName
                )
            _warn_blockscale_asm_row_not_bf16(n, k, dtype)
        elif libtype == "opus":
            from aiter.ops.opus import opus_gemm
            from csrc.opus_gemm.opus_gemm_common import (
                get_kernel_instance,
                parse_integer,
            )

            kid = parse_integer(config["kernelId"], name="saved kernel id")
            instance = get_kernel_instance(
                gfx, "a8w8_blockscale_bpreshuffle", kid, cu_num=cu
            )
            if instance is None or (
                kernelName not in ("", "nan", "None") and kernelName != instance.name
            ):
                raise ValueError(f"Invalid tuned OPUS kernel {kid}")

            return opus_gemm(
                XQ,
                WQ,
                Y,
                kid=kid,
                layout="bpreshuffle",
                x_scale=x_scale,
                w_scale=w_scale,
                family="a8w8_blockscale_bpreshuffle",
            )
        elif libtype == "flydsl" and kernelName.startswith("flydsl_blockscale_"):
            return gemm_a8w8_blockscale_flydsl(
                XQ, WQ, x_scale, w_scale, Y, config, isBpreshuffled=True
            )
    if (
        config is None
        and gfx == "gfx950"
        and dtype == dtypes.bf16
        and x_scale.dtype == w_scale.dtype == dtypes.fp32
    ):
        name = _flydsl_blockscale_untuned_kernel(m, n, k, True, cu)
        if name is not None:
            return gemm_a8w8_blockscale_flydsl(
                XQ, WQ, x_scale, w_scale, Y, {"kernelName": name}, isBpreshuffled=True
            )
    try:
        return gemm_a8w8_blockscale_bpreshuffle_ck(XQ, WQ, x_scale, w_scale, Y)
    except RuntimeError as e:
        raise RuntimeError(
            f"gemm_a8w8_blockscale_bpreshuffle failed for shape M={m}, N={n}, K={k}, "
            f"{dtype=}, config={config}: {e}"
        ) from e


def _gemm_a8w8_blockscale_bpreshuffle_fake(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
) -> Tensor:
    """The tensor the routed form returns, shaped but not filled.

    Allocating rather than handing back an argument is the whole reason the
    routed contract carries no output buffer: see
    :func:`gemm_a8w8_blockscale_bpreshuffle`.
    """
    return torch.empty(XQ.shape[0], WQ.shape[0], dtype=dtype, device=XQ.device)


@_route(
    op="gemm_a8w8_blockscale_bpreshuffle",
    version=2,
    supersedes={1: "a later aiter release"},
    fake=_gemm_a8w8_blockscale_bpreshuffle_fake,
    mutates_args=[],
)
def _gemm_a8w8_blockscale_bpreshuffle_routed(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
) -> Tensor:
    """Block-scaled A8W8 GEMM on a preshuffled weight -- the routed contract.

    v2 drops the ``out=`` buffer v1 carried, which is what lets this op be
    registered as a custom op at all. Everything else is unchanged; the math
    is :func:`_gemm_a8w8_blockscale_bpreshuffle_native`.

    Returns a newly allocated ``[M, N]`` tensor of ``dtype``. It writes
    through none of its arguments: a provider serving this contract must
    allocate its result too, and a caller that wants the result in a buffer
    it owns calls :func:`gemm_a8w8_blockscale_bpreshuffle` with ``out=``,
    which does not route.
    """
    return _gemm_a8w8_blockscale_bpreshuffle_native(
        XQ, WQ, x_scale, w_scale, dtype, None
    )


@torch_compile_guard(gen_fake=gemm_a8w8_blockscale_bpreshuffle_fake)
def gemm_a8w8_blockscale_bpreshuffle(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    out: Tensor | None = None,
    scales_preshuffled: bool = False,
) -> Tensor:
    """Block-scaled A8W8 GEMM whose weight is already in MFMA-fragment order.

    Arguments and output are those of the routed contract; see
    :func:`_gemm_a8w8_blockscale_bpreshuffle_routed`.

    ``out`` is a pre-allocated output buffer, and passing it bypasses
    routing. The reason is a schema one rather than a policy one: with a
    buffer this function RETURNS the tensor it was given, while the schema a
    custom op is registered under declares that its results do not alias its
    inputs. `opcheck` reports the contradiction, and under compile both ways
    of resolving it are wrong. Measured: a fake that allocates leaves the
    caller's buffer UNWRITTEN while still returning the right value -- no
    error, stale buffer, and nothing says so. A fake that hands the argument
    back happens to work, but only by asserting the aliasing its own schema
    denies.

    Leaving the buffer out of the contract removes the contradiction instead
    of picking a side of it: the tensor the routed form returns is one it
    allocated.

    A provider therefore serves the allocating form only. The buffered form
    runs AITER's own kernel, which is what naming the buffer asked for -- and
    what pins the result to a FIXED address, so this GEMM's consumer can be
    captured into a cudagraph without a per-step input copy.

    ``scales_preshuffled=True`` takes a 1x32 e8m0 pair in
    ``aiter.ops.shuffle.shuffle_scale``'s layout, flattened to 1-D (both
    scales: rows padded to 256, K a multiple of 256), instead of row-major
    ones, and runs the tuned row's 8-wave kernel, the only one that reads that
    layout, with a bf16 output (``out`` is honoured). It raises ValueError for
    a GEMM :func:`mxscale_bpreshuffle_8wave_kernel` names no kernel for, a
    pair of other sizes, or a non-bf16 output. Without the flag a 1-D pair is
    not a layout this op reads. Like ``out=``, the flag bypasses routing, for
    the same reason as a different contract: a provider serving the routed
    contract reads row-major scales, so it is never offered a 1-D pair, even
    one enabled for this op; no plugin decision is recorded for these calls.
    """
    if out is None and not scales_preshuffled:
        return _gemm_a8w8_blockscale_bpreshuffle_routed(XQ, WQ, x_scale, w_scale, dtype)
    return _gemm_a8w8_blockscale_bpreshuffle_native(
        XQ, WQ, x_scale, w_scale, dtype, out, scales_preshuffled
    )


def _abpreshuffle_config_from_bpreshuffle(m: int, n: int, k: int, w_scale) -> dict:
    """Fall back to the bpreshuffle winner for a shape with no A-preshuffle row.

    The two kernel families differ only by an ``_apre`` marker, which sits before
    any ``_ps<n>`` persistent-tile suffix. Those bpreshuffle rows are the e8m0
    2D-GEMM rows of the mxscale table -- the very ones the non-A-preshuffled
    gfx1250 path reads -- not the fp32 blockscale-bpreshuffle table.
    """
    from .flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import is_compute_wmma_kernel_name

    config = get_mxscale_bpreshuffle_config(
        m, n, k, mxscale_w_scale_block(tuple(w_scale.shape), n, k)
    )
    borrowed = None
    if config is not None and config.get("libtype") == "flydsl":
        name = str(config["kernelName"])
        head, sep, tail = name.partition("_ps")
        borrowed = dict(config, kernelName=head + "_apre" + sep + tail)
        if is_compute_wmma_kernel_name(borrowed["kernelName"]):
            return borrowed
    ki = _flydsl_mxfp8_fallback_kernel(m, n, k, a_preshuffle=True)
    if ki is not None and (
        borrowed is None or is_compute_wmma_kernel_name(ki.name_for(True))
    ):
        logger.warning(
            f"[gfx1250] gemm_a8w8_blockscale_abpreshuffle untuned "
            f"M={m}, N={n}, K={k}; falling back to flydsl kernel "
            f"'{ki.name_for(True)}'."
        )
        return {"kernelName": ki.name_for(True), "libtype": "flydsl"}
    if borrowed is not None:
        logger.info(
            f"[gfx1250] gemm_a8w8_blockscale_abpreshuffle untuned "
            f"M={m}, N={n}, K={k}; no compute-bound kernel fits, borrowing the "
            f"generic bpreshuffle winner '{borrowed['kernelName']}'."
        )
        return borrowed
    raise RuntimeError(
        f"gemm_a8w8_blockscale_abpreshuffle: no FlyDSL config for M={m}, N={n}, K={k}"
    )


def gemm_a8w8_blockscale_abpreshuffle_fake(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    out: Tensor | None = None,
) -> Tensor:
    # A is padded to an even row count, so XQ.shape[0] is M+1 for odd M.
    if out is not None:
        return out
    return torch.empty(x_scale.shape[0], WQ.shape[0], dtype=dtype, device=XQ.device)


@torch_compile_guard(gen_fake=gemm_a8w8_blockscale_abpreshuffle_fake)
def gemm_a8w8_blockscale_abpreshuffle(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    out: Tensor | None = None,
) -> Tensor:
    """Blockscale GEMM taking an A-preshuffled activation.

    ``XQ`` must already be laid out by :func:`aiter.ops.shuffle.shuffle_mxfp8fp4_a`
    and ``WQ`` by :func:`shuffle_weight`; everything else matches
    :func:`gemm_a8w8_blockscale_bpreshuffle`.  Only the gfx1250 mxfp8_128 FlyDSL
    path implements it, so an unsupported operand set raises rather than silently
    computing a row-major result.

    Odd M: ``shuffle_mxfp8fp4_a`` packs adjacent A row pairs, so the caller must
    pad A to ``M + 1`` rows before shuffling (the kernel reads the last pair
    whole).  A is the ONLY operand that is padded -- ``x_scale`` stays ``(M,
    K//128)`` and the result stays ``(M, N)``, both with the true, odd M, which
    is read from ``x_scale``.  The padded A row is loaded but never contributes:
    its C row, its A row bound and its A-scale super are all clamped to M::

        m_pad = m + (m & 1)
        a = torch.zeros((m_pad, k), dtype=x.dtype, device=x.device)
        a[:m] = x
        y = gemm_a8w8_blockscale_abpreshuffle(
            shuffle_mxfp8fp4_a(a), wq, x_scale, w_scale)   # y is (m, n)
    """
    assert dtype in [
        dtypes.bf16,
        dtypes.fp16,
    ], f"Output {dtype=} is currently not supported in gemm_a8w8"
    m = x_scale.shape[0]
    n = WQ.shape[0]
    k = XQ.shape[1]
    # The kernel reads A as row-major [rows, K] off lda=stride(0); a non-unit
    # inner stride would be read as if it were packed and silently miscompute.
    if XQ.stride(1) != 1 or not WQ.is_contiguous():
        raise RuntimeError(
            "gemm_a8w8_blockscale_abpreshuffle: XQ rows must be contiguous and WQ "
            f"fully contiguous, got XQ.stride={tuple(XQ.stride())}, "
            f"WQ.stride={tuple(WQ.stride())}"
        )
    if XQ.shape[0] != m + (m & 1):
        raise RuntimeError(
            f"gemm_a8w8_blockscale_abpreshuffle: x_scale gives M={m}, so the "
            f"preshuffled A must have {m + (m & 1)} rows, got {XQ.shape[0]}. "
            "shuffle_mxfp8fp4_a packs adjacent row pairs, so an odd M must be "
            "padded to M+1 rows before shuffling."
        )
    if out is not None:
        assert out.shape == (m, n) and out.dtype == dtype and out.device == XQ.device, (
            f"gemm_a8w8_blockscale_abpreshuffle: out buffer {tuple(out.shape)}/"
            f"{out.dtype} != expected ({m},{n})/{dtype}"
        )
        Y = out
    else:
        Y = torch.empty(m, n, dtype=dtype, device=XQ.device)

    if m == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the arch
        # check, the tuned lookup and the kernel launch below.
        return Y

    if not (
        is_gfx1250_family(get_gfx())
        and x_scale.dtype == dtypes.fp8_e8m0
        and w_scale.dtype == dtypes.fp8_e8m0
    ):
        raise RuntimeError(
            "gemm_a8w8_blockscale_abpreshuffle needs gfx1250 with e8m0 scales, got "
            f"gfx={get_gfx()}, {x_scale.dtype=}, {w_scale.dtype=}"
        )

    try:
        config = get_CKGEMM_config(
            m, n, k, AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_ABPRESHUFFLE_FILE
        )
    except FileNotFoundError:
        config = None
    if config is None or config.get("libtype") != "flydsl":
        config = _abpreshuffle_config_from_bpreshuffle(m, n, k, w_scale)
    return gemm_a8w8_mxfp8_128_bpreshuffle_flydsl(
        XQ, WQ, x_scale, w_scale, Y, config, a_is_preshuffled=True
    )


def gfx950_a8w8_blockscale_ASM(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Y: Tensor,
    dtype=dtypes.bf16,
):
    assert dtype in [
        dtypes.bf16,
    ], f"Output {dtype=} is currently not supported in gemm_a8w8"
    return gfx950_a8w8_blockscale_asm(XQ, WQ, x_scale, w_scale, Y)  # noqa: F821


def gen_gemm_a8w8_tune_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelId: int = 0,
    splitK: int = 0,
) -> torch.Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8_tune",
    fc_name="gemm_a8w8_tune",
    gen_fake=gen_gemm_a8w8_tune_fake_tensors,
)
def gemm_a8w8_tune(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelId: int = 0,
    splitK: int = 0,
) -> torch.Tensor: ...


def gen_gemm_a8w8_blockscale_tune_fake_tensors(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelId: int = 0,
    splitK: int = 0,
) -> torch.Tensor:
    return Out


@compile_ops(
    "module_gemm_a8w8_blockscale_tune",
    fc_name="gemm_a8w8_blockscale_tune",
    gen_fake=gen_gemm_a8w8_blockscale_tune_fake_tensors,
)
def gemm_a8w8_blockscale_tune(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelId: int = 0,
    splitK: int = 0,
) -> torch.Tensor: ...


@compile_ops(
    "module_gemm_a8w8_blockscale_cktile_tune",
    fc_name="gemm_a8w8_blockscale_cktile_tune",
    gen_fake=gen_gemm_a8w8_blockscale_tune_fake_tensors,
)
def gemm_a8w8_blockscale_cktile_tune(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelId: int = 0,
    splitK: int = 0,
    preshuffleB: bool = False,
) -> torch.Tensor: ...


@compile_ops(
    "module_gemm_a8w8_bpreshuffle_tune",
    fc_name="gemm_a8w8_bpreshuffle_tune",
    gen_fake=gen_gemm_a8w8_blockscale_tune_fake_tensors,
)
def gemm_a8w8_bpreshuffle_tune(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelId: int = 0,
    splitK: int = 0,
) -> torch.Tensor: ...


@compile_ops(
    "module_gemm_a8w8_blockscale_bpreshuffle_cktile_tune",
    fc_name="gemm_a8w8_blockscale_bpreshuffle_cktile_tune",
    gen_fake=gen_gemm_a8w8_blockscale_tune_fake_tensors,
)
def gemm_a8w8_blockscale_bpreshuffle_cktile_tune(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelId: int = 0,
    splitK: int = 0,
    preshuffleB: bool = True,
) -> torch.Tensor: ...


@compile_ops(
    "module_gemm_a8w8_blockscale_bpreshuffle_tune",
    fc_name="gemm_a8w8_blockscale_bpreshuffle_tune",
    gen_fake=gen_gemm_a8w8_blockscale_tune_fake_tensors,
)
def gemm_a8w8_blockscale_bpreshuffle_tune(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernelId: int = 0,
    splitK: int = 0,
) -> torch.Tensor: ...


@compile_ops(
    "module_gemm_a8w8_bpreshuffle_cktile_tune",
    fc_name="gemm_a8w8_bpreshuffle_cktile_tune",
)
def gemm_a8w8_bpreshuffle_cktile_tune(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor,
    kernelId: int,
    splitK: int = 0,
) -> Tensor: ...


# ---------------------------------------------------------------------------
# gfx1250 MXFP8 x MXFP8 ASM GEMM with e8m0 block scales.
# CSV selects kernel/split; misses use the .cu heuristic.
# ---------------------------------------------------------------------------
@compile_ops(
    "module_mxfp8fp4gemm_asm",
    fc_name="mxfp8_mxfp8_gemm_asm",
    ffi_type="ctypes",
)
def _mxfp8_mxfp8_gemm_asm(
    A: Tensor,  # A:[M, K]   mxfp8 e4m3 (preshuffled if a_preshuffle=1)
    B: Tensor,  # B:[N, K]   mxfp8 e4m3 (always preshuffled)
    ScaleA: Tensor,  # ScaleA:[M, K/32] e8m0 (shuffled)
    ScaleB: Tensor,  # ScaleB:[N, K/32] e8m0 (shuffled)
    out: Tensor,  # BF16 [M, N], or [splitk, M, N] for partial outputs
    kernelName: str | None = None,
    a_preshuffle: int = 1,
    splitk: int = 1,
) -> None:
    """Write compact BF16 [splitk,M,N] partials, or [M,N] for splitk=1.

    out must be contiguous; only its first splitk*M*N elements are written.
    Storage offsets are supported; padded row/plane strides are not.
    """


@compile_ops(
    "module_mxfp8fp4gemm_asm",
    fc_name="mxfp8fp4_gemm_validate",
    ffi_type="ctypes",
)
def _mxfp8fp4_gemm_validate(
    A: Tensor,
    B: Tensor,
    kernelName: str | None,
    b_intype: str,
    a_preshuffle: int,
    splitk: int,
) -> None:
    """Validate the native kernel/count selection before allocating partials."""


def _reduce_mxfp8_partials(partials: Tensor, out: Tensor | None = None) -> Tensor:
    """Reduce compact BF16 [splitk, M, N] partials from either ASM GEMM.

    ``out``: optional contiguous BF16 [M, N] destination.
    """
    import flydsl.expr as fx

    from .flydsl.kernels.gemm_a8w8_splitk_reduce_gfx1250 import (
        compile_gemm_a8w8_splitk_reduce,
    )
    from .flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

    splitk, M, N = partials.shape
    if out is None:
        out = torch.empty((M, N), dtype=partials.dtype, device=partials.device)
    _run_compiled(
        compile_gemm_a8w8_splitk_reduce(split_k=splitk, out_dtype_str="bf16"),
        ptr_arg(partials),
        ptr_arg(out),
        M * N,
        1,
        N,
        partials.stride(0) * partials.element_size(),
        fx.Stream(torch.cuda.current_stream(partials.device)),
    )
    return out


_MXFP8_GEMM_CONFIG_CACHE: dict = {}
_MXFP8_128_MIN_K = 8 * 128  # K128/PF8 prologue


def _mxfp8_config_int(value, name, minimum=1):
    """Parse a saved integer without truncation or overflow at the C++ ABI."""
    number = float(value)
    if (
        isinstance(value, bool)
        or not math.isfinite(number)
        or not number.is_integer()
        or not minimum <= number <= (1 << 31) - 1
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, 2147483647]")
    return int(number)


def _load_mxfp8_gemm_configs(tuned_file):
    try:
        table = pd.read_csv(tuned_file).drop_duplicates()
        missing = {*_MXFP8_GEMM_CONFIG_KEYS, "kernelName", "splitK"} - set(
            table.columns
        )
        if missing:
            raise ValueError(f"missing columns {sorted(missing)}")
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
        logger.warning(
            "Ignoring MXFP8 GEMM tuned CSV %r; using default dispatch: %s",
            tuned_file,
            exc,
        )
        return {}

    configs, duplicates = {}, set()
    for row in table.to_dict("records"):
        try:
            for name in ("gfx", "b_intype", "outdtype", "kernelName"):
                value = row[name]
                if not isinstance(value, str) or value.strip() in ("", "0"):
                    raise ValueError(f"{name} must be a nonempty string")
            if not row["gfx"].startswith("gfx"):
                raise ValueError(f"invalid gfx {row['gfx']!r}")
            if row["b_intype"] not in ("mxfp8", "mxfp4"):
                raise ValueError(f"invalid b_intype {row['b_intype']!r}")
            if row["outdtype"] not in (
                "torch.bfloat16",
                "torch.float16",
                "torch.float32",
            ):
                raise ValueError(f"invalid outdtype {row['outdtype']!r}")
            for name in ("M", "N", "K"):
                row[name] = _mxfp8_config_int(row[name], name)
            row["a_preshuffle"] = _mxfp8_config_int(
                row["a_preshuffle"], "a_preshuffle", minimum=0
            )
            if row["a_preshuffle"] not in (0, 1):
                raise ValueError("a_preshuffle must be 0 or 1")
            key = tuple(row[name] for name in _MXFP8_GEMM_CONFIG_KEYS)
            if key in configs:
                duplicates.add(key)
            configs[key] = row
        except (TypeError, ValueError, OverflowError) as exc:
            logger.warning("Skipping invalid MXFP8 GEMM row in %r: %s", tuned_file, exc)
    for key in duplicates:
        del configs[key]
        logger.warning(
            "Ignoring conflicting MXFP8 GEMM rows for %s in %r; using default dispatch",
            key,
            tuned_file,
        )
    groups = {}
    for (gfx, M, N, K, b_intype, apre, dtype), row in configs.items():
        groups.setdefault((gfx, b_intype, apre, dtype), {})[(M, N, K)] = row
    return groups


@functools.lru_cache(maxsize=8)
def _mxfp8_kernel_configs(asm_dir):
    manifest = Path(asm_dir) / "mxfp8fp4gemm" / "mxfp8fp4gemm.csv"
    return pd.read_csv(manifest).set_index("knl_name").to_dict("index")


def _normalize_mxfp8_splitk(splitk):
    """Accept integer-like counts without truncating floats at the C++ ABI."""
    message = "splitk must be a positive C++ int"
    if isinstance(splitk, bool):
        raise TypeError(message)
    try:
        splitk = operator.index(splitk)
    except TypeError as exc:
        raise TypeError(message) from exc
    if not 1 <= splitk <= (1 << 31) - 1:
        raise ValueError(message)
    return splitk


def _validate_mxfp8_splitk(M, N, K, splitk, kernel=None):
    """Match native splitk_is_valid; omit kernel-specific checks if kernel=None."""
    context = f"splitk={splitk} for M={M}, N={N}, K={K}"
    try:
        splitk = _normalize_mxfp8_splitk(splitk)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{context}: {exc}") from exc
    if splitk == 1:
        return
    if splitk & (splitk - 1):
        raise ValueError(f"{context}: splitk must be a power of two")
    if M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"{context}: M, N and K must be positive")
    if K % splitk:
        raise ValueError(f"{context}: splitk must divide K")
    part_k = K // splitk
    if part_k % 128:
        raise ValueError(f"{context}: K/splitk={part_k} must be a multiple of 128")
    if kernel is None:
        return
    tile_m, tile_n = int(kernel["tile_m"]), int(kernel["tile_n"])
    cluster_x, cluster_y = int(kernel["cluster_x"]), int(kernel["cluster_y"])
    b_intype = kernel["b_intype"]
    supports_splitk = (
        kernel["outtype"] == "bf16"
        and cluster_x == 4
        and b_intype in ("mxfp8", "mxfp4")
        and (
            (tile_m, tile_n) == (256, 256)
            and (cluster_y == 4 or (cluster_y == 2 and b_intype == "mxfp8"))
            or (tile_m, tile_n, cluster_y) == (64, 512, 1)
        )
    )
    label = f"{b_intype} {tile_m}x{tile_n}_{cluster_x}x{cluster_y}"
    if not supports_splitk:
        raise ValueError(f"{context}: {label} requires splitk=1")
    min_k = 768 if tile_m == 64 and b_intype == "mxfp4" else 512
    if part_k < min_k:
        raise ValueError(f"{context}: K/splitk={part_k} must be >= {min_k} for {label}")
    tiles = ((M + tile_m - 1) // tile_m) * ((N + tile_n - 1) // tile_n)
    if tiles * splitk > 256:
        raise ValueError(
            f"{context}: {label} needs splitk * tiles = {splitk} * {tiles} = "
            f"{tiles * splitk} work units, exceeding 256"
        )


def _validate_mxfp8_tuned_config(
    config, M, N, K, a_preshuffle, dtype, b_intype, *, gfx
):
    """Check the saved launch before allocating partials; match the native guards."""
    splitk = _mxfp8_config_int(config["splitK"], "splitK")
    asm_dir = get_mxfp8_asm_dir(gfx)
    kernel = _mxfp8_kernel_configs(asm_dir)[config["kernelName"]]
    if (
        dtype != dtypes.bf16
        or kernel["outtype"] != "bf16"
        or kernel["b_intype"] != b_intype
        or kernel["a_preshuffle"] != int(bool(a_preshuffle))
    ):
        raise ValueError("kernel does not match b_intype/a_preshuffle/outdtype")
    if not (Path(asm_dir) / "mxfp8fp4gemm" / kernel["co_name"]).is_file():
        raise ValueError(f"kernel code object is missing: {kernel['co_name']}")
    if M <= 0 or N <= 0 or K <= 0 or N % 16 or K % 128 or (a_preshuffle and M % 2):
        raise ValueError("shape does not satisfy the kernel alignment requirements")
    tile_m, tile_n = int(kernel["tile_m"]), int(kernel["tile_n"])
    cluster_x, cluster_y = int(kernel["cluster_x"]), int(kernel["cluster_y"])
    if (tile_m, tile_n) == (128, 128):
        # Both A layouts require full clusters for safe page-table prefetches.
        m_align, n_align = tile_m * cluster_y, tile_n * cluster_x
        if M % m_align or N % n_align or K < _MXFP8_128_MIN_K:
            raise ValueError(
                f"128x128 requires complete clusters: M%{m_align}==0, "
                f"N%{n_align}==0 and K>={_MXFP8_128_MIN_K}"
            )
    _validate_mxfp8_splitk(M, N, K, splitk, kernel)
    return dict(config, splitK=splitk)


@functools.lru_cache(maxsize=1024)
def get_mxfp8_gemm_config(
    M,
    N,
    K,
    a_preshuffle,
    dtype=dtypes.bf16,
    tuned_file=None,
    *,
    b_intype="mxfp8",
    splitk=None,
):
    """Try exact/fine/coarse M keys without padding inputs.

    Validate saved/actual shapes and explicit splits; skip unusable rows.
    Cross-file collisions follow the shared resolve-and-rerun policy.
    """
    if splitk is not None:
        splitk = _normalize_mxfp8_splitk(splitk)
        _validate_mxfp8_splitk(M, N, K, splitk)
    if tuned_file is None:
        try:
            tuned_file = get_mxfp8_config_file()
        except (OSError, UnicodeError, ValueError) as exc:
            # Preserve the shared merger's RuntimeError/rerun protocol.
            logger.warning(
                "Ignoring MXFP8 GEMM tuned config resolution; using default dispatch: %s",
                exc,
            )
            return None
    if tuned_file not in _MXFP8_GEMM_CONFIG_CACHE:
        _MXFP8_GEMM_CONFIG_CACHE[tuned_file] = _load_mxfp8_gemm_configs(tuned_file)
    gfx = get_gfx()
    configs = _MXFP8_GEMM_CONFIG_CACHE[tuned_file].get(
        (gfx, b_intype, int(bool(a_preshuffle)), str(dtype)), {}
    )
    tried_m = set()
    for gl in (None, 0, 1):
        if not configs:
            break
        try:
            lookup_m = M if gl is None else get_padded_m(M, N, K, gl)
        except (OSError, RuntimeError, OverflowError) as exc:
            logger.warning(
                "Cannot resolve MXFP8 GEMM padded M for M:%s N:%s K:%s; "
                "using default dispatch: %s",
                M,
                N,
                K,
                exc,
            )
            break
        if lookup_m in tried_m:
            continue
        tried_m.add(lookup_m)
        config = configs.get((lookup_m, N, K))
        if config is None:
            continue
        try:
            # Validate the saved shape even when the actual M is smaller.
            config = _validate_mxfp8_tuned_config(
                config, lookup_m, N, K, a_preshuffle, dtype, b_intype, gfx=gfx
            )
            if lookup_m != M:
                config = _validate_mxfp8_tuned_config(
                    config, M, N, K, a_preshuffle, dtype, b_intype, gfx=gfx
                )
            if splitk is not None:
                config = _validate_mxfp8_tuned_config(
                    dict(config, splitK=splitk),
                    M,
                    N,
                    K,
                    a_preshuffle,
                    dtype,
                    b_intype,
                    gfx=gfx,
                )
        except (
            OSError,
            UnicodeError,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
        ) as exc:
            logger.warning(
                "Ignoring unusable MXFP8 GEMM tuned row in %r with lookup M:%s "
                "for actual M:%s N:%s K:%s b_intype:%s a_preshuffle:%s "
                "(kernelName=%r, splitK=%r); trying remaining candidates "
                "before default dispatch: %s",
                tuned_file,
                lookup_m,
                M,
                N,
                K,
                b_intype,
                a_preshuffle,
                config.get("kernelName"),
                config.get("splitK"),
                exc,
            )
            continue
        if AITER_LOG_TUNED_CONFIG:
            logger.info(
                f"shape is M:{M}, N:{N}, K:{K}, b_intype:{b_intype}, "
                f"a_preshuffle:{a_preshuffle}, found lookup M:{lookup_m} in "
                f"{tuned_file}, kernel name is {config['kernelName']}, "
                f"splitK is {config['splitK']}!"
            )
        return config
    logger.info(
        f"shape is M:{M}, N:{N}, K:{K}, b_intype:{b_intype}, a_preshuffle:{a_preshuffle}, "
        f"not found usable exact/padded-M config in {tuned_file}, will use default config!"
    )
    return None


def _resolve_mxfp8_gemm_config(
    M,
    N,
    K,
    a_preshuffle,
    dtype=dtypes.bf16,
    kernelName="",
    splitk=None,
    *,
    b_intype="mxfp8",
):
    # Explicit kernels bypass tuning; an explicit split count overrides the CSV.
    if splitk is not None:
        splitk = _normalize_mxfp8_splitk(splitk)
        _validate_mxfp8_splitk(M, N, K, splitk)
    if not kernelName:
        config = get_mxfp8_gemm_config(
            M, N, K, a_preshuffle, dtype, b_intype=b_intype, splitk=splitk
        )
        if config is not None:
            kernelName = config["kernelName"]
            splitk = config["splitK"]
    return kernelName, 1 if splitk is None else splitk


def _gemm_a8w8_mxfp8_fake(
    A: Tensor,
    B: Tensor,
    ScaleA: Tensor,
    ScaleB: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    a_preshuffle: bool = True,
    kernelName: str = "",
    splitk: int | None = None,
) -> Tensor:
    return torch.empty((A.shape[0], B.shape[0]), dtype=dtype, device=A.device)


@mxfp8_compile_guard(mutates_args=[], gen_fake=_gemm_a8w8_mxfp8_fake)
def gemm_a8w8_mxfp8(
    A: Tensor,  # A:[M, K]   mxfp8 e4m3
    B: Tensor,  # B:[N, K]   mxfp8 e4m3
    ScaleA: Tensor,  # ScaleA:[M, K/32] e8m0
    ScaleB: Tensor,  # ScaleB:[N, K/32] e8m0
    dtype: torch.dtype = dtypes.bf16,
    a_preshuffle: bool = True,
    kernelName: str = "",
    splitk: int | None = None,
) -> Tensor:
    """gfx1250 MXFP8 x MXFP8 GEMM. Return BF16 [M,N] with e8m0 block scales.

    CSV lookup tries exact/padded M without padding inputs; unusable rows fall
    back to the native heuristic. Explicit kernels bypass CSV; kernel and split
    arguments override tuning. Without a saved or explicit split, use splitk=1.
    Split counts are literal powers of two, validated before partial allocation.
    For splitk>1, K/splitk is a multiple of 128 and >=512, with splitk*tiles <=256.
    The 128x128 kernels require splitk=1, K>=1024, and positive M/N multiples
    of 512 for both A layouts. BF16 partials use FP32 FlyDSL reduction, so their
    rounding can differ from splitk=1. Cross-file collisions require a rerun.
    """
    require_gfx1250_asm("gemm_a8w8_mxfp8")
    M = A.shape[0]
    N = B.shape[0]
    K = A.shape[1]
    if dtype != dtypes.bf16:
        raise NotImplementedError(
            f"gfx1250 a8w8 MXFP8 GEMM: unsupported output dtype {dtype}"
        )
    if K % 128 != 0:  # A (m/2,k/128) preshuffle
        raise NotImplementedError(
            f"gfx1250 a8w8 MXFP8 GEMM requires K%128==0, got K={K}"
        )
    if N % 16 != 0:  # B 16x16 preshuffle
        raise NotImplementedError(
            f"gfx1250 a8w8 MXFP8 GEMM requires N%16==0, got N={N}"
        )
    if M == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup and the preshuffle guard below, which is moot for M=0.
        return torch.empty((0, N), dtype=dtype, device=A.device)
    if a_preshuffle and M % 2 != 0:  # A (m/2,k/128) preshuffle
        raise NotImplementedError(
            f"gfx1250 a8w8 MXFP8 GEMM a_preshuffle requires M%2==0, got M={M}"
        )
    kernelName, splitk = _resolve_mxfp8_gemm_config(
        M, N, K, a_preshuffle, dtype, kernelName, splitk
    )
    if splitk > 1:
        _mxfp8fp4_gemm_validate(
            A, B, kernelName or None, "mxfp8", int(bool(a_preshuffle)), splitk
        )
    out = torch.empty(
        (splitk, M, N) if splitk > 1 else (M, N), dtype=dtype, device=A.device
    )
    _mxfp8_mxfp8_gemm_asm(
        A,
        B,
        ScaleA,
        ScaleB,
        out,
        kernelName if kernelName else None,
        int(bool(a_preshuffle)),
        splitk,
    )
    return _reduce_mxfp8_partials(out) if splitk > 1 else out


# ---------------------------------------------------------------------------
# gfx1250 MXFP8 (1x32 e8m0) bpreshuffle GEMM.
# FP8 A is row-major; FP8 B is 16x16 preshuffled. Their e8m0 scales are
# row-major A (M, K/32) and 32x4 shuffled B (N, K/32). gfx1250 uses FlyDSL
# tuned kernels or its heuristic fallback.
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _mxfp8_bpreshuffle_tuned_nk(tuned_file: str) -> frozenset:
    try:
        table = pd.read_csv(tuned_file)
    except (OSError, pd.errors.EmptyDataError):
        return frozenset()  # no tuned shapes on this install
    table = table[table["libtype"] == "flydsl"]
    return frozenset(zip(table["gfx"], table["cu_num"], table["N"], table["K"]))


def mxfp8_bpreshuffle_tuned(N: int, K: int) -> bool:
    """Whether this arch has tuned MXFP8 1x32 GEMM configs for (N, K)."""
    if not is_gfx1250_family(get_gfx()):
        return False
    tuned_file = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE
    return (get_gfx(), get_cu_num(), N, K) in _mxfp8_bpreshuffle_tuned_nk(tuned_file)


def _mxfp8_32_fallback_kernel_name(M: int, N: int, K: int) -> str | None:
    """The FlyDSL heuristic kernel for this shape, as its mxfp8_32 name."""
    ki = _flydsl_mxfp8_fallback_kernel(M, N, K, mx32=True)
    if ki is None:
        return None
    from .flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        COMPUTE_WMMA_NAME_PREFIX,
        MX32_COMPUTE_WMMA_NAME_PREFIX,
        MX32_WMMA_NAME_PREFIX,
        WMMA_NAME_PREFIX,
    )

    for mx128, mx32 in (
        (COMPUTE_WMMA_NAME_PREFIX, MX32_COMPUTE_WMMA_NAME_PREFIX),
        (WMMA_NAME_PREFIX, MX32_WMMA_NAME_PREFIX),
    ):
        if ki.name.startswith(mx128 + "_"):
            return mx32 + ki.name[len(mx128) :]
    return None


# The w_scale block of every gemm_a8w8_mxfp8_bpreshuffle row so far (gfx1250's
# 32x4-shuffled and gfx950's row-major scale alike), and of a table from before
# the w_scale_block key column.
_MXFP8_W_SCALE_BLOCK = "1x32"
# kernelName prefix of a gfx950 row (kernelId "bmm") that the batched GEMM
# serves at B = 1 (batched_gemm_a8w8_gfx950.BMM_MFMA_NAME_PREFIX, not imported
# here so loading this module does not import FlyDSL).
_BMM_MFMA_NAME_PREFIX = "flydsl_bmm_mxfp8_mfma"
_MXFP8_TUNED_KEYS = ["gfx", "cu_num", "M", "N", "K", "w_scale_block"]


@functools.lru_cache(maxsize=1)
def _load_mxfp8_bpreshuffle_tuned(tuned_file: str) -> dict:
    """{(gfx, cu_num, M, N, K, w_scale_block): row} of the mxfp8 tuned CSV."""
    try:
        df = pd.read_csv(tuned_file).drop_duplicates()
    except (OSError, pd.errors.EmptyDataError):
        return {}  # no tuned shapes on this install
    df = with_mxscale_w_scale_block(df, tuned_file, default=_MXFP8_W_SCALE_BLOCK)
    return df.set_index(_MXFP8_TUNED_KEYS).to_dict("index")


@functools.lru_cache(maxsize=1024)
def _get_mxfp8_bpreshuffle_config(
    M: int, N: int, K: int, w_scale_block: str = _MXFP8_W_SCALE_BLOCK
):
    """(libtype, kernelName, splitK) serving this shape and w_scale block.

    A FlyDSL tuned row wins (exact M, else a padded M, the walk
    get_CKGEMM_config makes); an untuned shape uses the FlyDSL heuristic.
    gfx950 rows are FlyDSL mxpsh, 8-wave, 4-wave or K-wave kernels, or (kernelId "bmm") the
    batched GEMM at B = 1; an untuned gfx950 shape runs the mxpsh heuristic
    tile.
    """
    tuned_file = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE
    warm_up_tuned_shape(tuned_file, N, K, w_scale_block=w_scale_block)
    gfx, cu_num = get_gfx(), get_cu_num()
    # A0 bring-up: reuse gfx1250 family tuned rows when strict has none.
    if base_gfx_arch(gfx) != gfx and gfx not in {
        key[0] for key in _load_mxfp8_bpreshuffle_tuned(tuned_file)
    }:
        gfx = base_gfx_arch(gfx)
    config, padded_m = find_padded_m_row(
        _load_mxfp8_bpreshuffle_tuned(tuned_file),
        lambda pm: (gfx, cu_num, pm, N, K, w_scale_block),
        M,
        N,
        K,
    )
    if config is not None and AITER_LOG_TUNED_CONFIG:
        logger.info(
            f"shape is M:{M}, N:{N}, K:{K}, w_scale {w_scale_block}, found padded_M: "
            f"{padded_m} tuned on cu_num = {cu_num} in {tuned_file}, kernel name is "
            f"{config['kernelName']}!"
        )
    if gfx == "gfx950":
        if config is not None and config["libtype"] == "flydsl":
            return "flydsl", str(config["kernelName"]), int(config["splitK"])
        from .flydsl.mxscale_preshuffle_kernels import pick_mxfp8_kernel_name_gfx950

        name = pick_mxfp8_kernel_name_gfx950(M, N, K)
        logger.warning(
            f"[gfx950] gemm_a8w8_mxfp8_bpreshuffle untuned M={M}, N={N}, K={K}, "
            f"w_scale {w_scale_block}; falling back to flydsl kernel '{name}'."
        )
        return "flydsl", name, 1 if name is None else int(name.rsplit("_sk", 1)[1])
    if config is not None and config["libtype"] == "flydsl":
        return "flydsl", str(config["kernelName"]), 1
    name = _mxfp8_32_fallback_kernel_name(M, N, K)
    if name is None:
        raise RuntimeError(
            f"gemm_a8w8_mxfp8_bpreshuffle: no FlyDSL kernel for M={M}, N={N}, K={K}"
        )
    logger.warning(
        f"[gfx1250] gemm_a8w8_mxfp8_bpreshuffle untuned M={M}, N={N}, K={K}; "
        f"falling back to flydsl kernel '{name}'."
    )
    return "flydsl", name, 1


def gemm_a8w8_mxfp8_bpreshuffle_fake(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    out: Tensor | None = None,
    a_scale_preshuffled: bool = False,
) -> Tensor:
    del a_scale_preshuffled
    if out is not None:
        return out
    return torch.empty(XQ.shape[0], WQ.shape[0], dtype=dtype, device=XQ.device)


@torch_compile_guard(gen_fake=gemm_a8w8_mxfp8_bpreshuffle_fake)
def gemm_a8w8_mxfp8_bpreshuffle(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
    out: Tensor | None = None,
    a_scale_preshuffled: bool = False,
) -> Tensor:
    """FP8 GEMM with 1x32 e8m0 scales; returns ``out`` or a new [M, N].

    XQ: [M, K] FP8 row-major. WQ: [N, K] FP8, 16x16 preshuffled.

    * gfx950: x_scale [M, K/32] and w_scale [N, K/32] e8m0, row-major and
      unshuffled. The w_scale block is read off its shape and served by
      flydsl.gemm_a8w8_mxfp8 (as the batched mxscale GEMM does), or by the
      batched GEMM at B = 1 where a tuned row (kernelId "bmm") picked it. The 32x32 and
      128x128 blocks go through gemm_a8w8_blockscale_bpreshuffle, whose tuned
      rows pick bmm or these kernels.
    * gfx1250: w_scale [N, K/32] is always 32x4 shuffled. x_scale is
      row-major [M, K/32] by default. With a_scale_preshuffled=True it must be
      32x4 shuffled [ceil(M/32)*32, K/32]. The tuned CSV selects the row-major
      A kernel; the opt-in variant adds ``_aspre`` to its kernelName.
    """
    M, K = XQ.shape
    N = WQ.shape[0]
    gfx = get_gfx()
    if a_scale_preshuffled and not is_gfx1250_family(gfx):
        raise ValueError("a_scale_preshuffled is supported only on gfx1250")
    if out is not None and (tuple(out.shape) != (M, N) or out.device != XQ.device):
        # every backend writes [M, N] through a raw address: a smaller or foreign
        # buffer would take stores outside it
        raise ValueError(
            f"gemm_a8w8_mxfp8_bpreshuffle: out {tuple(out.shape)} on {out.device}, "
            f"expected ({M}, {N}) on {XQ.device}"
        )
    Y = torch.empty(M, N, dtype=dtype, device=XQ.device) if out is None else out
    if M == 0:
        return Y
    # gfx950 reads the block off the row-major w_scale's shape (as
    # run_gemm_a8w8_mxfp8 does); gfx1250's 32x4-shuffled w_scale is 1x32 only.
    w_scale_block = _MXFP8_W_SCALE_BLOCK
    if gfx == "gfx950" and w_scale.dim() == 2:
        w_scale_block = mxscale_w_scale_block(tuple(w_scale.shape), N, K)
    _, kernel_name, _ = _get_mxfp8_bpreshuffle_config(M, N, K, w_scale_block)
    if gfx == "gfx950":
        is_bmm = kernel_name is not None and kernel_name.startswith(
            f"{_BMM_MFMA_NAME_PREFIX}_"
        )
        if kernel_name is None and Y.dtype == dtypes.bf16:
            # No tuned row and no mxpsh tile runs the shape (mxpsh needs K a
            # multiple of 128): the batched GEMM's heuristic, which takes any
            # K that 32 divides.
            is_bmm = True
        if is_bmm and Y.dtype != dtypes.bf16:
            # The gfx950 BMM writes bf16 only; let the mxpsh heuristic pick.
            kernel_name = None
        elif is_bmm:
            # A kernelId "bmm" row: the batched GEMM at B = 1 (tuned against
            # these kernels by the mxfp8 tuner), on the same row-major scales.
            from .flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8

            run_bmm_a8w8_mxfp8(
                XQ.view(M, 1, K),
                WQ.view(1, N, K),
                x_scale.view(M, 1, x_scale.shape[-1]),
                w_scale.view(1, *w_scale.shape),
                Y.view(M, 1, N),
                kernel_name=kernel_name,
            )
            return Y
        from .flydsl.gemm_a8w8_mxfp8 import run_gemm_a8w8_mxfp8

        return run_gemm_a8w8_mxfp8(XQ, WQ, x_scale, w_scale, Y, kernel_name)
    from .flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250,
    )

    return run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Y,
        kernel_name + ("_aspre" if a_scale_preshuffled else ""),
        a_scale_preshuffled=a_scale_preshuffled,
    )
