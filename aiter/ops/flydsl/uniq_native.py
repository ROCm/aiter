# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native queue submission for the validated unique-communication profile."""

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


_cco_owner = None
_replay_library = None


def preload_sdma_cco():
    """Load the optional, ABI-matched CCO build before its Python extension.

    The bundled build preserves MORI's original behavior unless an explicit
    engine policy is selected. An experimental private CCO build takes priority.
    Loading no GPU context here keeps compilation and device ownership separate.
    """
    global _cco_owner
    if _cco_owner is not None:
        return True
    arch = os.environ.get("MORI_GPU_ARCHS", os.environ.get("FLYDSL_GPU_ARCH", ""))
    if sys.platform != "linux" or "gfx1250" not in arch or os.environ.get("UNIQ_PRIVATE_CCO"):
        return False
    path = Path(__file__).with_name("_uniq_native") / "libmori_cco.so"
    if not path.is_file():
        return False
    if "mori.cco.cco" in sys.modules:
        # Do not replace an already initialized CCO implementation or context.
        return False
    _cco_owner = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    return True


def _library():
    global _replay_library
    if _replay_library is not None:
        return _replay_library
    source = Path(__file__).with_name("kernels") / "uniq_comm/overlap_replay.cpp"
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    directory = Path(tempfile.gettempdir()) / f"aiter_uniq_replay_{key}"
    directory.mkdir(exist_ok=True)
    output = directory / "overlap_replay.so"
    if not output.is_file():
        temporary = directory / f"overlap_replay_{os.getpid()}.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
            "-D__HIP_PLATFORM_AMD__", "-I/opt/rocm/include", str(source),
            "-L/opt/rocm/lib", "-lamdhip64", "-Wl,-rpath,/opt/rocm/lib",
            "-o", str(temporary)], check=True)
        temporary.replace(output)
    lib = ctypes.CDLL(str(output))
    lib.uniq_chain_create.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    lib.uniq_chain_create.restype = ctypes.c_void_p
    lib.uniq_chain_replay.argtypes = [ctypes.c_void_p]
    lib.uniq_chain_replay.restype = ctypes.c_int
    lib.uniq_chain_destroy.argtypes = [ctypes.c_void_p]
    lib.uniq_chain_destroy.restype = ctypes.c_int
    lib.uniq_fused_chain_create.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                          ctypes.POINTER(ctypes.c_void_p)]
    lib.uniq_fused_chain_create.restype = ctypes.c_void_p
    lib.uniq_fused_chain_replay.argtypes = [ctypes.c_void_p]
    lib.uniq_fused_chain_replay.restype = ctypes.c_int
    lib.uniq_fused_chain_destroy.argtypes = [ctypes.c_void_p]
    lib.uniq_fused_chain_destroy.restype = ctypes.c_int
    _replay_library = lib
    return lib


class NativeReplayChain:
    """Retain graph and tensor owners while replaying two actual masked queues."""

    def __init__(self, main, shared, dispatch, layers):
        if not layers or any(len(layer["graphs"]) != 5 or layer.get("fused_shared_dispatch")
                             for layer in layers):
            raise ValueError("Independent queue replay requires five unfused stage graphs per layer")
        self.layers = layers
        self.library = _library()
        handles = [graph.raw_cuda_graph_exec() for layer in layers for graph in layer["graphs"]]
        self._handles = (ctypes.c_void_p * len(handles))(*handles)
        self.handle = self.library.uniq_chain_create(
            ctypes.c_void_p(main.cuda_stream), shared.handle, dispatch.handle,
            len(layers), self._handles)
        if not self.handle:
            raise RuntimeError("Independent unique-comm graph submission initialization failed")

    def replay(self):
        if not self.handle:
            raise RuntimeError("The independent replay chain has been closed")
        status = self.library.uniq_chain_replay(self.handle)
        if status:
            raise RuntimeError(f"Independent unique-comm replay failed: {status}")

    def close(self):
        if self.handle:
            status = self.library.uniq_chain_destroy(self.handle)
            self.handle = None
            if status:
                raise RuntimeError(f"Independent unique-comm event destruction failed: {status}")
        self.layers = None


class NativeFusedReplayChain:
    """Submit quant, shared/dispatch, routed work and combine on one real queue."""

    def __init__(self, main, layers):
        if not layers or any(len(layer["graphs"]) != 4 or not layer.get("fused_shared_dispatch")
                             for layer in layers):
            raise ValueError("Fused replay requires four ordered stage graphs per layer")
        self.layers = layers
        self.library = _library()
        handles = [graph.raw_cuda_graph_exec() for layer in layers for graph in layer["graphs"]]
        self._handles = (ctypes.c_void_p * len(handles))(*handles)
        self.handle = self.library.uniq_fused_chain_create(
            ctypes.c_void_p(main.cuda_stream), len(layers), self._handles)
        if not self.handle:
            raise RuntimeError("Fused unique-comm graph submission initialization failed")

    def replay(self):
        if not self.handle:
            raise RuntimeError("The fused replay chain has been closed")
        status = self.library.uniq_fused_chain_replay(self.handle)
        if status:
            raise RuntimeError(f"Fused unique-comm replay failed: {status}")

    def close(self):
        if self.handle:
            status = self.library.uniq_fused_chain_destroy(self.handle)
            self.handle = None
            if status:
                raise RuntimeError(f"Fused unique-comm replay destruction failed: {status}")
        self.layers = None
