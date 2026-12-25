# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Historical post/reduce with its independent raw11 GPU interface.

Only the captured BF16/4-stream/H5120 tile1024 domain is selected here.
Unsupported operands retain the historical native validation/fallback. The
current stream and addresses are reread for every call, including capture.
"""

from __future__ import annotations

import ctypes
import fcntl
from functools import cache, lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx

from .kernels.mhc_post_raw11_contract import build_post_raw11_contract
from .kernels.tensor_shim import _run_compiled, current_raw_stream

RAW11_NAMES = ("out", "x", "residual", "post_layer_mix", "comb_res_mix",
               "m", "hidden_size", "x_stride", "residual_stride",
               "sub_hidden_size", "pre_mix")
RAW11_OFFSETS = (0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 64)
RAW11_SIZES = (8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 8)
_UNTIMED_OBSERVER = None


@cache
def _limits_library():
    source = Path(__file__).resolve().parents[3] / "csrc/flydsl_post_contract_device.cpp"
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    directory = Path("/tmp/aiter-flydsl-post-contract-host") / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "limits.so"
    with (directory / "build.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not library.is_file():
            temporary = directory / f"limits.{os.getpid()}.so"
            command = [shutil.which("hipcc") or "/opt/rocm/bin/hipcc", "--offload-host-only", "-std=c++17",
                       "-shared", "-fPIC", str(source), "-o", str(temporary)]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError("Post host-only attribute build failed: " + result.stderr[-8000:])
            temporary.replace(library)
    library_object = ctypes.CDLL(str(library))
    function = library_object.mhc_post_contract_limits
    function.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3
    function.restype = ctypes.c_int
    return library_object


@cache
def device_limits(device):
    cu, threads, shared = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    status = _limits_library().mhc_post_contract_limits(
        device, ctypes.byref(cu), ctypes.byref(threads), ctypes.byref(shared))
    if status or cu.value <= 0 or threads.value <= 0 or shared.value <= 0:
        raise RuntimeError(f"Historical post device limits failed: {status}")
    return cu.value, threads.value, shared.value


@lru_cache(maxsize=2048)
def pick_kblocks(m, hidden_size, cu_count, max_threads, max_shared, reduce_mode=0):
    """Original integer ratio score, LDS bound and tie toward more kblocks."""
    tile, block = 1024, 128
    wgs = max_threads // block
    if reduce_mode:
        wgs = min(wgs, max_shared // (14 * tile * 2))
    wgs = max(1, wgs)
    target = max(1, cu_count * wgs // m) if m > 0 else 1
    nblocks = hidden_size // tile
    best, best_score = 1, None
    for k in range(1, nblocks + 1):
        if nblocks % k:
            continue
        score = k * 1024 // target if k >= target else target * 1024 // k
        if best_score is None or score <= best_score:
            best, best_score = k, score
    return best


def _byte_span(tensor):
    if tensor.numel() == 0:
        return (0, 0)
    extent = 1 + sum((size - 1) * stride for size, stride in
                     zip(tensor.shape, tensor.stride()))
    address = tensor.data_ptr()
    return address, address + extent * tensor.element_size()


def _overlap(left, right):
    a, b = _byte_span(left), _byte_span(right)
    return a[0] < b[1] and b[0] < a[1]


def _operand_metadata_generic(out, x, residual, post, comb, pre, reduce_mode):
    tensors = (out, x, residual, post, comb) + ((pre,) if pre is not None else ())
    if any(type(t).__name__ == "FakeTensor" or not t.is_cuda for t in tensors):
        return False
    if residual.ndim != 3 or tuple(residual.shape[1:]) != (4, 5120):
        return False
    m, _, hidden = residual.shape
    device = residual.device
    if any(t.device != device for t in tensors):
        return False
    if any(t.dtype != torch.bfloat16 for t in (out, x, residual)):
        return False
    if tuple(x.shape) != (m, hidden) or x.stride(1) != 1:
        return False
    if residual.stride(2) != 1 or residual.stride(1) != hidden:
        return False
    if tuple(out.shape) != ((m, hidden) if reduce_mode else (m, 4, hidden)) or not out.is_contiguous():
        return False
    if post.dtype != torch.float32 or tuple(post.shape) not in ((m, 4), (m, 4, 1)) or not post.is_contiguous():
        return False
    if comb.dtype != torch.float32 or tuple(comb.shape) != (m, 4, 4) or not comb.is_contiguous():
        return False
    if reduce_mode == 1 and (pre is None or pre.dtype != torch.float32 or
                             tuple(pre.shape) != (m, 4) or not pre.is_contiguous()):
        return False
    x_stride, residual_stride = x.stride(0), residual.stride(0)
    # These are live per-call values, also for views, memory reuse and capture.
    addresses = (tuple(t.data_ptr() for t in (out, x, residual, post, comb)) +
                 (pre.data_ptr() if pre is not None else 0,)) if m else (0,) * 6
    if reduce_mode and m:
        out_begin = addresses[0]
        out_end = out_begin + m * hidden * 2
        extents = (((m - 1) * x_stride + hidden) * 2,
                   ((m - 1) * residual_stride + 4 * hidden) * 2,
                   m * 4 * 4, m * 16 * 4)
        if pre is not None:
            extents += (m * 4 * 4,)
        for begin, extent in zip(addresses[1:], extents):
            if out_begin < begin + extent and begin < out_end:
                return False
    if m and (any(address % 16 for address in addresses[:3]) or
              any(address % 4 for address in addresses[3:])):
        return False
    return m, hidden, device, x_stride, residual_stride, addresses


@cache
def _metadata_library():
    from torch.utils.cpp_extension import load

    source = Path(__file__).resolve().parents[3] / "csrc/flydsl_post_contract_metadata.cpp"
    abi = str(torch._C._GLIBCXX_USE_CXX11_ABI)
    fingerprint = hashlib.sha256(source.read_bytes() + torch.__version__.encode() + abi.encode()).hexdigest()
    directory = Path("/tmp/aiter-flydsl-post-metadata") / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    old_jobs = os.environ.get("MAX_JOBS")
    os.environ["MAX_JOBS"] = "1"
    try:
        return load(name="aiter_post_metadata_" + fingerprint[:16], sources=[str(source)],
                    extra_cflags=["-O3", "-std=c++17"], with_cuda=False,
                    build_directory=str(directory), verbose=False)
    finally:
        if old_jobs is None:
            os.environ.pop("MAX_JOBS", None)
        else:
            os.environ["MAX_JOBS"] = old_jobs


def _operand_metadata(out, x, residual, post, comb, pre, reduce_mode):
    # Tensor subclasses retain the existing Python validation. Metadata is
    # read from the current ordinary tensors on every call, including capture.
    tensor_type = torch.Tensor
    if (type(out) is not tensor_type or type(x) is not tensor_type or
            type(residual) is not tensor_type or type(post) is not tensor_type or
            type(comb) is not tensor_type or
            (pre is not None and type(pre) is not tensor_type)):
        return _operand_metadata_generic(out, x, residual, post, comb, pre, reduce_mode)
    if residual.device.type != "cuda":
        return False
    metadata = _metadata_library().operand_metadata(out, x, residual, post, comb, pre, reduce_mode)
    if metadata is False:
        return False
    m, hidden, device_index, x_stride, residual_stride, addresses = metadata
    return m, hidden, residual.device, x_stride, residual_stride, addresses



def _supported_operands(out, x, residual, post, comb, pre, reduce_mode):
    return bool(_operand_metadata(out, x, residual, post, comb, pre, reduce_mode))


@lru_cache(maxsize=1024)
def _pointers(addresses):
    pointers = [flyc.from_c_void_p(fx.BFloat16, address, assumed_align=16)
                for address in addresses[:3]]
    pointers += [flyc.from_c_void_p(fx.Float32, address or None, assumed_align=4)
                 for address in addresses[3:]]
    return tuple(pointers)


@lru_cache(maxsize=128)
def _stream(raw):
    return fx.Stream(raw)


def set_untimed_argument_observer(observer):
    """This is disabled throughout every measured public call."""
    global _UNTIMED_OBSERVER
    if observer is not None and _UNTIMED_OBSERVER is not None:
        raise RuntimeError("A post observer is already installed")
    _UNTIMED_OBSERVER = observer


def _launch_post_metadata(metadata, store_nt, reduce_mode):
    m, hidden, device, x_stride, residual_stride, addresses = metadata
    if m == 0:
        return
    if torch.cuda.current_device() != device.index:
        with torch.cuda.device(device):
            _launch_post_metadata(metadata, store_nt, reduce_mode)
        return
    limits = device_limits(device.index)
    kblocks = pick_kblocks(m, hidden, *limits, reduce_mode)
    subhidden = hidden // kblocks
    use_nt = m > 8 * limits[0] if store_nt < 0 else store_nt != 0
    launcher = build_post_raw11_contract(device.index, use_nt, reduce_mode, subhidden == 1024)
    pointers = _pointers(addresses)
    ordered = (*pointers[:5], m, hidden, x_stride, residual_stride, subhidden, pointers[5])
    raw_stream = current_raw_stream(device)
    if _UNTIMED_OBSERVER is not None:
        _UNTIMED_OBSERVER(launcher, RAW11_NAMES, ordered, raw_stream,
                          {"kblocks": kblocks, "store_nt": use_nt, "reduce_mode": reduce_mode,
                           "device_limits": limits, "addresses": addresses})
    _run_compiled(launcher, *ordered, _stream(raw_stream))


def launch_post_raw11(out, x, residual, post_layer_mix, comb_res_mix,
                       pre_mix=None, store_nt=-1, reduce_mode=0):
    m, _, hidden = residual.shape
    if m == 0:
        return
    addresses = tuple(t.data_ptr() for t in (out, x, residual, post_layer_mix, comb_res_mix)) + (
        pre_mix.data_ptr() if pre_mix is not None else 0,)
    metadata = m, hidden, residual.device, x.stride(0), residual.stride(0), addresses
    _launch_post_metadata(metadata, store_nt, reduce_mode)


def try_post_contract(out, x, residual, post_layer_mix, comb_res_mix,
                        store_nt=-1, reduce=False, pre_mix=None):
    mode = (1 if pre_mix is not None else 2) if reduce else 0
    metadata = _operand_metadata(out, x, residual, post_layer_mix, comb_res_mix, pre_mix, mode)
    if metadata is False:
        return False
    _launch_post_metadata(metadata, store_nt, mode)
    return True
