# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Waits that `aiter::s_wait_all_loadcnt` emits before a raw `s_barrier`.

Targets without a hardware async load copy global memory to LDS with a load and
an LDS store. A raw `s_barrier` does not wait for that store, so the helper has
to. gfx942 and gfx950 load into LDS with one instruction and keep one combined
`vmcnt` wait. The tests compile a small kernel for both kinds of target and read
the assembly between the copy to LDS and the barrier.

It runs no kernel and needs no GPU. It needs `hipcc`, which AITER's JIT also
uses, and fails if `hipcc` is missing or cannot compile for a target.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

INCLUDE = Path(__file__).resolve().parents[1] / "csrc" / "include"
ROCM = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
HIPCC = shutil.which("hipcc") or str(ROCM / "bin" / "hipcc")

SOURCE = """
#include "aiter_opus_plus.h"
#define PROBE(NAME, LOAD_CNT, ASYNC_LOAD_CNT)                            \\
    extern "C" __global__ void NAME(const float* src, float* dst)        \\
    {                                                                    \\
        __shared__ float lds[512];                                       \\
        opus::gmem<float> g{src};                                        \\
        const int i = threadIdx.x;                                       \\
        g._async_load<1>((OPUS_LDS_ADDR void*)(lds + i), i * 4);         \\
        aiter::s_wait_all_loadcnt(opus::number<LOAD_CNT>{},              \\
                                  opus::number<ASYNC_LOAD_CNT>{});       \\
        __builtin_amdgcn_s_barrier();                                    \\
        dst[i] = lds[i ^ 1];                                             \\
    }
PROBE(async_0, -1, 0)
PROBE(async_1, -1, 1)
PROBE(load_0, 0, -1)
PROBE(no_wait, -1, -1)
"""

# target -> the instruction that waits until all LDS stores are done
LDS_WAIT = {
    "gfx90a": r"s_waitcnt .*lgkmcnt\(0\)",
    "gfx1100": r"s_waitcnt .*lgkmcnt\(0\)",
    "gfx1151": r"s_waitcnt .*lgkmcnt\(0\)",
    "gfx1201": r"s_wait_(loadcnt_|storecnt_)?dscnt 0x0",
}

# targets whose buffer load writes to LDS itself: vmcnt counts both queues
COMBINED = {"async_0": 0, "async_1": 1, "load_0": 0, "no_wait": 0}


def compile_probes(target, folder):
    src, asm = folder / "probe.hip", folder / "probe.s"
    src.write_text(SOURCE)
    cmd = [HIPCC, f"--offload-arch={target}", "--cuda-device-only", "-nogpulib"]
    cmd += ["-S", "-O3", "-std=c++20", f"-I{INCLUDE}", str(src), "-o", str(asm)]
    done = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, f"{' '.join(cmd)}\n{done.stderr[-2000:]}"
    return asm.read_text()


def waits_before_barrier(asm, kernel, copy=("ds_store", "ds_write")):
    code = rf"^{kernel}:(.*?)^\s*s_endpgm"
    body = re.search(code, asm, re.MULTILINE | re.DOTALL)
    assert body, f"no kernel {kernel} in the assembly"
    lines = [x.split(";")[0].strip() for x in body[1].splitlines()]
    barrier = [i for i, x in enumerate(lines) if x.startswith("s_barrier")]
    assert barrier, f"{kernel}: no barrier"
    stores = [i for i, x in enumerate(lines[: barrier[0]]) if x.startswith(copy)]
    assert stores, f"{kernel}: no {copy} before the barrier"
    return [x for x in lines[stores[-1] : barrier[0]] if x.startswith("s_wait")]


@pytest.mark.parametrize("target", list(LDS_WAIT))
def test_waits_between_emulated_async_load_and_barrier(target, tmp_path):
    asm = compile_probes(target, tmp_path)
    kernels = ("async_0", "async_1", "load_0", "no_wait")
    waits = {k: waits_before_barrier(asm, k) for k in kernels}
    lds = {k: any(re.match(LDS_WAIT[target], x) for x in waits[k]) for k in kernels}
    wrong = []
    # Any async count >= 0 drains the LDS stores: they are not counted per call.
    wrong += [f"{k}: no LDS wait" for k in ("async_0", "async_1") if not lds[k]]
    # A negative count emits no wait for its queue. The value that the load wait
    # encodes is not checked here.
    if lds["load_0"] or not waits["load_0"]:
        wrong.append("load_0: no wait, or an LDS wait")
    if waits["no_wait"]:
        wrong.append("no_wait: a wait although both counts are negative")
    assert not wrong, f"{target}: {wrong}, waits before the barrier: {waits}"


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_combined_wait_of_hardware_async_load(target, tmp_path):
    asm = compile_probes(target, tmp_path)
    waits = {k: waits_before_barrier(asm, k, ("buffer_load",)) for k in COMBINED}
    assert waits == {k: [f"s_waitcnt vmcnt({n})"] for k, n in COMBINED.items()}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
