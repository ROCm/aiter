# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import subprocess
import sys

import torch

from aiter.ops.triton.utils.common_utils import (
    max_addressable_bytes,
    needs_int64_offsets,
)


def run_in_subprocess(child_code: str, timeout: int = 180):
    """Run a test body that can fault the GPU in a fresh Python subprocess.

    A GPU memory fault aborts the whole process, so no try/except in pytest
    can catch it. HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 prevents multi-GB GPU
    coredump files when the host has the coredump tool installed (verified
    env var name on ROCm 7.2.0 via
    `strings libhsa-runtime64.so | grep coredump`)."""
    env = dict(os.environ)
    env["HSA_DISABLE_COREDUMP_ON_EXCEPTION"] = "1"
    return subprocess.run(
        [sys.executable, "-c", child_code],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def is_gpu_memory_fault(rc: int, stderr: str) -> bool:
    """Detect HSA GPU memory-fault death.

    Empirically on ROCm 7.2.0 / MI300X the signal is SIGABRT (-6); on
    ROCm 7.x with different coredump-tool config it can be SIGPIPE (-13).
    Match on (process killed by ANY signal) AND (HSA fault keyword in
    stderr) -- both conditions must hold to avoid false positives from
    unrelated SIGPIPE / SIGABRT.
    """
    killed_by_signal = (rc < 0) or (128 <= rc < 256)
    if not killed_by_signal:
        return False
    msg = stderr.lower()
    return "memory access fault" in msg or "hsa_status_error_memory_fault" in msg


def assert_no_gpu_memory_fault(result, fault_message: str):
    """Assert that a child from `run_in_subprocess` exited cleanly.

    `fault_message` describes the bug that a GPU memory fault indicates."""
    stderr_tail = result.stderr[-2048:]
    assert not is_gpu_memory_fault(
        result.returncode, result.stderr
    ), f"{fault_message} (rc={result.returncode}):\n{stderr_tail}"
    assert (
        result.returncode == 0
    ), f"child failed (rc={result.returncode}):\n{stderr_tail}"


def test_max_addressable_bytes():
    def meta(*shape):
        return torch.empty(*shape, dtype=torch.uint8, device="meta")

    c = meta(47233, 64, 584)
    assert max_addressable_bytes(c) == c.nelement() < 2**31 - 1

    v = meta(1435968 * 47232 + 64 * 584).as_strided((47233, 64, 584), (1435968, 584, 1))
    assert v.nelement() == c.nelement()
    assert max_addressable_bytes(v) == 67823677952 >= 2**31 - 1


def test_needs_int64_offsets():
    def meta(shape, dtype=torch.bfloat16, stride=None):
        if stride is None:
            return torch.empty(shape, dtype=dtype, device="meta")
        span = 1 + sum((n - 1) * s for n, s in zip(shape, stride))
        t = torch.empty(span, dtype=dtype, device="meta")
        return t.as_strided(shape, stride)

    # Bytes decide, not elements: this bf16 tensor has fewer than 2**31 elements
    # but spans more than 2**31 - 1 bytes.
    small, large = meta((2**30 - 1,)), meta((2**30 + 1,))
    assert large.nelement() < 2**31 - 1
    assert not needs_int64_offsets(small)
    assert needs_int64_offsets(large)

    # A small tensor with a large stride, such as ALiBi slopes of shape (3, 1).
    alibi = meta((3, 1), torch.float32, (2**30, 1))
    assert needs_int64_offsets(small, alibi)
    assert not needs_int64_offsets(small, alibi[:1])

    # One large tensor in the set is sufficient. None is skipped.
    assert needs_int64_offsets(None, small, None, large)
    assert not needs_int64_offsets(None, small, None)
    assert not needs_int64_offsets()
