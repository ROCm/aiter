# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Run aiter's real host code on CPU, compiling every FlyDSL launch it reaches.

Inside :func:`dry_run`, tensors are FakeTensors on a logical ``cuda:0``, aiter's
device custom ops dispatch to their fakes, and ``COMPILE_ONLY=1`` makes each
``@flyc.jit`` call compile and persist its artifact instead of launching. The
host code that picks kernels, sizes buffers and derives compile-time
parameters is the runtime's own, so the cache keys it produces are the ones
the runtime will look up. Initializing CUDA or loading a FlyDSL engine
raises; a device named without its index still reaches HIP
(:func:`dry_run`).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock


class _Stream:
    """Stand-in for a ``torch.cuda`` stream; launches never happen."""

    cuda_stream = 0

    def __init__(self, device=None, priority=0):
        self.device = device


class _Event:
    """Stand-in for ``torch.cuda.Event``; nothing is ever recorded."""

    def __init__(self, *_args, **_kwargs):
        pass

    def record(self, _stream=None):
        pass

    def synchronize(self):
        pass


class _Device:
    """Stand-in for ``torch.cuda.device``: entering it selects nothing. A class,
    since torch tests ``isinstance(device, torch.cuda.device)``."""

    def __init__(self, device=None):
        self.idx = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


# Fake device addresses of FakeTensor storages: page-aligned, a guard page
# apart, from a base inside the 47-bit user address space.
_FAKE_ADDRESS_BASE = 1 << 44
_FAKE_PAGE = 1 << 12


class GpuRuntimeReached(RuntimeError):
    """Host code under :func:`dry_run` reached the GPU runtime."""


class OtherBackend(RuntimeError):
    """Host code under :func:`dry_run` reached Triton's driver, which the dry
    run does not carry out (a launch, unless ``skip_triton``)."""


def _forbid(*_args, **_kwargs):
    raise GpuRuntimeReached("FlyDSL AOT dry run reached the GPU runtime")


# The index items of basic indexing, which answers a view of its operand.
_VIEW_INDEX = (int, slice, type(None), type(Ellipsis))


class _TritonDriver:
    """Stand-in for Triton's active driver: answers the target queries that
    modules make at import (e.g. picking autotune configs per backend). A
    Triton launch is another backend's, which the dry run does not carry out."""

    def __init__(self, arch: str):
        from triton.backends.compiler import GPUTarget

        self._target = GPUTarget("hip", arch, 32 if arch.startswith("gfx1") else 64)

    def get_current_target(self):
        return self._target

    def get_current_device(self):
        return 0

    def __getattr__(self, name):
        raise OtherBackend(f"Triton {name} is outside the FlyDSL AOT dry run")


def _triton_driver_patches(arch: str) -> list:
    try:
        from triton.runtime.driver import driver
    except ImportError:
        return []
    return [(driver, "_active", _TritonDriver(arch))]


def _skip_triton_launch(*_args, **_kwargs):
    return None


def _triton_launch_patches() -> list:
    """A Triton launch (``kernel[grid](...)``, autotuned or not) does nothing:
    its outputs are FakeTensors whose shapes the caller made, and the FlyDSL
    launches after it in the same call are still reached."""
    try:
        from triton.runtime.autotuner import Autotuner
        from triton.runtime.jit import JITFunction
    except ImportError:
        return []
    return [
        (JITFunction, "run", _skip_triton_launch),
        (Autotuner, "run", _skip_triton_launch),
    ]


def _raw_stream_patches() -> list:
    # FlyDSL launchers that pass the raw stream handle take torch's query for
    # it as tensor_shim resolved it at import, not through torch.cuda; without
    # that query they fall back to torch.cuda.current_stream().
    from aiter.ops.flydsl.kernels import tensor_shim

    if tensor_shim._get_current_raw_stream is None:
        return []
    return [(tensor_shim, "_get_current_raw_stream", lambda _index: 0)]


def _torch_guard_modules() -> list:
    # After `import aiter`, jit/core.py registers aiter.jit.utils.torch_guard
    # as the top-level torch_guard, so both names are one module. Imported as
    # jit.core with aiter/ on sys.path (setup.py's AOT build,
    # aiter/utility/pretune.py, op_tests/cpp/mha/compile.py,
    # op_tests/tuning_tests/test_fast_tuning.py), core.py aliases
    # jit.utils.torch_guard instead while the op modules use
    # aiter.jit.utils.torch_guard: two copies, each decorating its own ops.
    modules = []
    for name in ("torch_guard", "aiter.jit.utils.torch_guard"):
        module = sys.modules.get(name)
        if module is not None and module not in modules:
            modules.append(module)
    return modules


def _register_stream_stub() -> None:
    import flydsl.expr as fx
    from flydsl.compiler import JitArgumentRegistry

    if JitArgumentRegistry.get(_Stream)[0] is None:
        JitArgumentRegistry.register(_Stream)(fx.Stream)


@contextmanager
def _mm_dtype_meta() -> Iterator[None]:
    """Backport mm's out_dtype meta support for older ROCm torch wheels.

    torch 2.9.1 exposes mm.dtype but registers meta_mm(a, b) for it, so
    an untuned GEMM's torch fallback fails even on FakeTensors. A temporary
    FakeTensor rule supplies the missing meta implementation; real GEMMs
    keep their original implementation.
    """
    import inspect

    import torch
    from torch._meta_registrations import meta_mm
    from torch._prims_common.wrappers import out_wrapper
    from torch._subclasses.fake_impls import op_implementations_dict
    from torch._subclasses.fake_tensor import (
        FakeTensorMode,
        in_kernel_invocation_manager,
    )
    from torch.utils._pytree import tree_flatten

    if (
        not hasattr(torch.ops.aten.mm, "dtype")
        or "out_dtype" in inspect.signature(meta_mm).parameters
    ):
        yield
        return

    @out_wrapper(exact_dtype=True)
    def meta_mm_dtype(a, b, out_dtype=None):
        # Match torch 2.10's meta_mm, including its shape/dtype checks.
        torch._check(a.dim() == 2, lambda: "a must be 2D")
        torch._check(b.dim() == 2, lambda: "b must be 2D")
        n, k = a.shape
        kb, p = b.shape
        torch._check(k == kb, lambda: "a and b must have same reduction dim")
        if out_dtype is not None:
            torch._check(
                out_dtype == a.dtype
                or (
                    out_dtype == torch.float32
                    and a.dtype in (torch.float16, torch.bfloat16)
                ),
                lambda: "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs",
            )
        return a.new_empty((n, p), dtype=a.dtype if out_dtype is None else out_dtype)

    def fake_mm_dtype(fake_mode, func, *args, **kwargs):
        with in_kernel_invocation_manager(fake_mode):
            result = meta_mm_dtype(*args, **kwargs)
        return fake_mode.wrap_meta_outputs_with_default_device_logic(
            result, func, tree_flatten((args, kwargs))[0], device=None
        )

    implementations = {
        torch.ops.aten.mm.dtype: fake_mm_dtype,
        torch.ops.aten.mm.dtype_out: fake_mm_dtype,
    }
    with mock.patch.dict(op_implementations_dict, implementations):
        try:
            FakeTensorMode.cache_clear()
            yield
        finally:
            # A cached fake result must not outlive the temporary fake rules.
            FakeTensorMode.cache_clear()


@contextmanager
def dry_run(
    arch: str,
    cu_num: int,
    name: str | None = None,
    *,
    python_ops: bool = False,
    skip_triton: bool = False,
    num_xcds: int | None = None,
    partitions: int = 1,
) -> Iterator[None]:
    """Make the current process look like an ``arch`` GPU with ``cu_num`` CUs
    and ``num_xcds`` XCDs (read through ``chip_info.get_num_xcds``; the count is
    a device property, not derivable from the arch, so it defaults to the known
    part with that arch and CU count).
    ``partitions`` is the compute partition count of the GPU. When it is more
    than 1, tuned lookups also use the rows of the full chip
    (``chip_info.get_tuned_cu_nums``).
    ``name`` is the device name host code reads, e.g. to pick a per-GPU-model
    tuning table; it defaults to ``arch``. With ``python_ops``, aiter's
    registered ops that have a Python body run it instead of their fake, so a
    replay can enter at a public op (e.g. ``gemm_a8w8_bpreshuffle``). With
    ``skip_triton``, Triton launches do nothing instead of raising
    :class:`OtherBackend`, so a call that runs a Triton op before its FlyDSL
    kernels reaches them.

    Inside, ``torch.cuda.is_available()`` answers False, as in a replay
    process whose GPUs are hidden, and initializing CUDA or loading a FlyDSL
    engine raises :class:`GpuRuntimeReached`. Code run inside names a device
    with its index (``"cuda:0"``): HIP itself resolves the index of
    ``.to("cuda")`` and ``torch.tensor(data, device="cuda")``."""
    import torch
    from flydsl.compiler.jit_executor import CompiledArtifact
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    from aiter.jit import core as jit_core
    from aiter.jit.utils import chip_info
    from aiter.jit.utils.build_targets import target_num_xcds
    from aiter.ops import moe_sorting_opus
    from aiter.utility import graph_alloc

    _register_stream_stub()
    stream = _Stream(torch.device("cuda", 0))
    properties = SimpleNamespace(
        name=name or arch, gcnArchName=arch, multi_processor_count=cu_num
    )
    real_data_ptr = torch.Tensor.data_ptr
    # The fake address range of each storage of this dry run, by storage
    # identity: (base, bytes reserved). Host code compares pointers and the
    # byte ranges they span (the gfx1250 TDM GEMM refuses an output that
    # overlaps its inputs), so each storage gets its own page-aligned range,
    # a guard page before the next. The address of the storage object itself
    # would put storages a few hundred bytes apart.
    storage_ranges: dict[int, tuple[int, int]] = {}
    next_base = _FAKE_ADDRESS_BASE

    def storage_base(storage) -> int:
        nonlocal next_base
        nbytes = storage.nbytes()
        base, reserved = storage_ranges.get(storage._cdata, (0, -1))
        if reserved < nbytes:
            # A new storage, or a larger one than the range of its identity
            # holds: a dead storage's identity reused, or this one resized.
            base = next_base
            pages = -(-nbytes // _FAKE_PAGE)
            next_base += (pages + 1) * _FAKE_PAGE
            storage_ranges[storage._cdata] = (base, nbytes)
        return base

    def data_ptr(tensor):
        if not isinstance(tensor, FakeTensor):
            return real_data_ptr(tensor)
        if tensor.numel() == 0:
            return 0
        # Views keep their storage's address, so host code comparing pointers
        # sees aliasing; the address is never dereferenced.
        return (
            storage_base(tensor.untyped_storage())
            + tensor.storage_offset() * tensor.element_size()
        )

    real_getitem = torch.Tensor.__getitem__
    real_setitem = torch.Tensor.__setitem__
    real_contiguous = torch.Tensor.contiguous

    # A handful of torch's Tensor methods take a device guard in their own
    # binding, before the call reaches the dispatcher and the fake with it.
    # With the GPUs hidden that guard initializes HIP and raises, so the ones
    # a replay's host code reaches stand in below. Every other op is bound
    # straight to the dispatcher and needs nothing.

    def getitem(tensor, index):
        """``tensor[index]``. Basic indexing is replayed on a meta tensor of
        the same layout and taken again of this one, so the view keeps the
        storage and offset ``data_ptr`` reads."""
        if not isinstance(tensor, FakeTensor) or tensor.device.type != "cuda":
            return real_getitem(tensor, index)
        items = index if isinstance(index, tuple) else (index,)
        if all(isinstance(item, _VIEW_INDEX) for item in items):
            layout = torch.empty_strided(
                tensor.shape, tensor.stride(), dtype=tensor.dtype, device="meta"
            )
            view = real_getitem(layout, index)
            return tensor.as_strided(
                view.shape,
                view.stride(),
                tensor.storage_offset() + view.storage_offset(),
            )
        if all(item is None or isinstance(item, torch.Tensor) for item in items):
            # Advanced indexing copies; it is this op, which dispatches
            # without the guard.
            return torch.ops.aten.index(tensor, list(items))
        return real_getitem(tensor, index)

    def setitem(tensor, index, value):
        """``tensor[index] = value``. Under basic indexing it is a copy into
        the view ``getitem`` answers (e.g. a padded MXFP4 scale's real part),
        through the op, as ``Tensor.copy_``'s binding takes the guard too."""
        if not isinstance(tensor, FakeTensor) or tensor.device.type != "cuda":
            return real_setitem(tensor, index, value)
        items = index if isinstance(index, tuple) else (index,)
        if not all(isinstance(item, _VIEW_INDEX) for item in items):
            return real_setitem(tensor, index, value)
        view = getitem(tensor, index)
        if isinstance(value, torch.Tensor):
            torch.ops.aten.copy_(view, value)
        else:
            torch.ops.aten.fill_(view, value)

    def contiguous(tensor, memory_format=torch.contiguous_format):
        """``tensor.contiguous()``, whose binding takes the guard only on the
        copy it answers an operand of another layout with."""
        if not isinstance(tensor, FakeTensor) or tensor.device.type != "cuda":
            return real_contiguous(tensor, memory_format=memory_format)
        return torch.ops.aten.contiguous(tensor, memory_format=memory_format)

    convert, tensor_cls, _, _ = jit_core._pybind_develop_hooks()
    cached = (
        chip_info.get_gfx,
        chip_info.get_gfx_custom_op_core,
        chip_info.get_gfx_runtime,
        chip_info.get_cu_num,
        chip_info.get_cu_num_device,
        chip_info.get_tuned_cu_nums,
        moe_sorting_opus._kept_workspace_bytes,
    )

    # Varlen caches its CU count by device. A replay can import it for the
    # first time inside the context, so look it up again when leaving.
    def clear_varlen_cus():
        fmha = sys.modules.get("aiter.ops.flydsl.fmha_kernels")
        if fmha is not None:
            fmha._varlen_cus.cache_clear()

    env = {
        "COMPILE_ONLY": "1",
        "FLYDSL_GPU_ARCH": arch,
        "GPU_ARCHS": arch,
        "CU_NUM": str(cu_num),
    }
    env["AITER_NUM_XCDS"] = str(num_xcds or target_num_xcds(arch, cu_num))
    with ExitStack() as stack:
        stack.enter_context(mock.patch.dict(os.environ, env))
        clear_varlen_cus()
        stack.callback(clear_varlen_cus)
        for function in cached:
            function.cache_clear()
            stack.callback(function.cache_clear)
        for owner, attribute, value in (
            (torch.cuda, "_lazy_init", _forbid),
            # FakeTensorMode asks it as it is entered, as it moves a tensor to
            # a device and as it makes its first CUDA tensor; HIP's answer
            # would open the driver.
            (torch.cuda, "is_available", lambda: False),
            # Without a GPU an engine loads its kernels with nothing but a
            # printed HIP error, so this is what makes the dry run fail.
            (CompiledArtifact, "_ensure_engine", _forbid),
            (torch.cuda, "current_stream", lambda *_a, **_k: stream),
            # TDM GEMM allocates split-K scratch under torch.cuda.stream().
            # A FakeTensor allocation needs no switch to a real device stream.
            (torch.cuda, "stream", lambda *_a, **_k: nullcontext()),
            (torch.cuda, "Stream", _Stream),
            (torch.cuda, "Event", _Event),
            (torch.cuda, "current_device", lambda: 0),
            # tensor_shim picks a launcher by this one.
            (torch._C, "_cuda_getDevice", lambda: 0),
            (torch.cuda, "device", _Device),
            (torch.cuda, "get_device_properties", lambda *_a, **_k: properties),
            (torch.cuda, "synchronize", lambda *_a, **_k: None),
            # Scratch buffers that outlive a graph capture come from a MemPool
            # of their own; a FakeTensor needs none.
            (torch.cuda, "use_mem_pool", lambda *_a, **_k: nullcontext()),
            (torch.cuda, "is_current_stream_capturing", lambda: False),
            (graph_alloc, "_persistent_pool", lambda _index: None),
            # A replay never captures: every cached scratch buffer is built
            # eagerly, and asking HIP which capture a stream is in would reach
            # the GPU runtime.
            (graph_alloc, "_capture_id", lambda _stream: None),
            (torch.Tensor, "data_ptr", data_ptr),
            (torch.Tensor, "__getitem__", getitem),
            (torch.Tensor, "__setitem__", setitem),
            (torch.Tensor, "contiguous", contiguous),
            (torch.Tensor, "record_stream", lambda *_a, **_k: None),
            (chip_info, "_detect_native", lambda: [arch]),
            (chip_info, "_dry_run_partitions", partitions),
            (
                jit_core,
                "_pybind_develop_hooks_cache",
                (convert, tensor_cls, lambda _index: 0, lambda: 0),
            ),
            # Only host code of a C++ module runs, which any arch's build has.
            # Rebuilding one for this arch would pull it from under replays of
            # other archs that share it.
            (jit_core, "_needs_arch_rebuild", lambda _md_name: False),
            *_raw_stream_patches(),
            *_triton_driver_patches(arch),
            *(_triton_launch_patches() if skip_triton else ()),
        ):
            stack.enter_context(mock.patch.object(owner, attribute, value))
        for module in _torch_guard_modules():
            previous = module.run_host_scalar_ops_for_real(True)
            stack.callback(module.run_host_scalar_ops_for_real, previous)
            if python_ops:
                previous = module.run_python_ops_for_real(True)
                stack.callback(module.run_python_ops_for_real, previous)
        stack.enter_context(_mm_dtype_meta())
        stack.enter_context(FakeTensorMode(allow_non_fake_inputs=True))
        yield
