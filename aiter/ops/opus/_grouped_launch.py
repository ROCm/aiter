# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host-side launch helpers shared by the grouped OPUS GEMM launchers."""

import torch


def _traced(t: torch.Tensor) -> bool:
    """torch.compile / FakeTensor / meta tracing: the op records its call, no kernel runs."""
    return (
        torch.compiler.is_compiling()
        or t.is_meta
        or getattr(t, "fake_mode", None) is not None
    )


def _run_on_device_of(t: torch.Tensor, op, *args) -> None:
    """op(*args) with the device of t current (the launcher uses its current stream)."""
    if _traced(t):
        op(*args)
        return
    with torch.cuda.device(t.device):
        op(*args)
