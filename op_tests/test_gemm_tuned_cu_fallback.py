# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The C++ CK GEMM dispatch of a compute partition uses the full-chip rows.

ROC_GLOBAL_CU_MASK gives the GPU fewer CUs than its tuned rows, as a
partition does. aiter publishes the fallback from that CU count to the
full-chip CU count when it loads the module. Then the dispatch must launch
the kernel that the full chip launches, not the heuristic kernel.
"""

import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a HIP device"
)

M, N, K = 1, 1280, 8192
CU_MASK = "0-255:0xffffffff"

CHILD = r"""
import json, sys
import torch
from aiter.jit.utils import chip_info
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_ck

full_cu, fallback, m, n, k = json.loads(sys.argv[1])
props = torch.cuda.get_device_properties(0)
gfx = props.gcnArchName.split(":")[0]
cu_num = props.multi_processor_count
published = [(gfx, cu_num, full_cu)] if fallback else []
chip_info.get_tuned_cu_fallbacks = lambda: published

torch.manual_seed(0)
x = torch.randint(-4, 5, (m, k), dtype=torch.int8, device="cuda")
w = torch.randint(-4, 5, (n, k), dtype=torch.int8, device="cuda")
x_scale = torch.rand(m, 1, device="cuda")
w_scale = torch.rand(1, n, device="cuda")
y = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
gemm_a8w8_ck(x, w, x_scale, w_scale, y, None, 0)
kernels = []
for _ in range(5):  # the ROCm profiler can lose all events of a session
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        gemm_a8w8_ck(x, w, x_scale, w_scale, y, None, 0)
        torch.cuda.synchronize()
    kernels = sorted(
        {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
    )
    if kernels:
        break
assert kernels, "the profiler recorded no kernel"
ref = (x.float() @ w.float().T) * x_scale * w_scale
torch.testing.assert_close(y.float(), ref, rtol=1e-2, atol=1e-2)
print(json.dumps({"cu_num": cu_num, "kernels": kernels}))
"""


def run_child(full_cu, mask, fallback):
    env = dict(os.environ)
    env.pop("ROC_GLOBAL_CU_MASK", None)
    if mask:
        env["ROC_GLOBAL_CU_MASK"] = CU_MASK
    args = json.dumps([full_cu, fallback, M, N, K])
    proc = subprocess.run(
        [sys.executable, "-c", CHILD, args],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def has_tuned_row(gfx, cu_num):
    from aiter.jit.core import AITER_CONFIGS

    df = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_FILE)
    rows = df[
        (df["gfx"] == gfx)
        & (df["cu_num"] == cu_num)
        & (df["M"] == M)
        & (df["N"] == N)
        & (df["K"] == K)
    ]
    return not rows.empty


def test_partition_dispatch_launches_full_chip_kernel():
    props = torch.cuda.get_device_properties(0)
    gfx = props.gcnArchName.split(":")[0]
    full_cu = props.multi_processor_count
    if not has_tuned_row(gfx, full_cu):
        pytest.skip(f"no row for {M}x{N}x{K} on {gfx} with {full_cu} CUs")
    full = run_child(full_cu, mask=False, fallback=False)
    partition = run_child(full_cu, mask=True, fallback=False)
    if partition["cu_num"] >= full_cu:
        pytest.skip("ROC_GLOBAL_CU_MASK does not lower the CU count")
    assert partition["kernels"] != full["kernels"]
    fallback = run_child(full_cu, mask=True, fallback=True)
    assert fallback["cu_num"] == partition["cu_num"]
    assert fallback["kernels"] == full["kernels"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
