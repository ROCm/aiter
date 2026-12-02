# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A ck2stages MoE kernel named for an arch the device lacks must not abort.

A module built for GPU_ARCHS="gfx942;gfx950" holds kernels that only gfx950's
table has, compiled for gfx950 only. Asked for one of them by name, a gfx942
device used to launch it anyway and HIP aborted the process (`Cannot find
Symbol`). moe_dispatch() now treats it like an unknown name: a warning, then
the device's heuristic kernel.

The call runs in a child process, because the failure this guards against
aborts the process. Only a module that carries the gfx950 table can show it,
e.g. a prebuilt `gfx942;gfx950` wheel. On a build for gfx942 alone the name is
unknown, and the test checks the same fallback.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

CODEGEN = Path(__file__).resolve().parents[1] / "csrc" / "ck_gemm_moe_2stages_codegen"
sys.path.insert(0, str(CODEGEN))
from gemm_moe_ck2stages_common import get_gemm2_kernels_list

_ARCH = (
    torch.cuda.get_device_properties(0).gcnArchName
    if torch.cuda.is_available() and torch.version.hip
    else ""
)
_GFX942 = "gfx942" in _ARCH

TOKENS, EXPERTS, TOPK, MODEL_DIM, INTER_DIM = 16, 8, 2, 896, 320


def _stage2_kernels(arch):
    # BF16, unquantized, routed weight in stage 2: the default a16w16 module.
    _, kernels = get_gemm2_kernels_list(
        "B16", "B16", "B16", False, 0, True, False, arch=arch
    )
    return {kernel.name: kernel for kernel in kernels.values()}


def _gfx950_only_by_block_m():
    """One stage-2 kernel per block_m that gfx950's table has and gfx942's lacks."""
    gfx942 = _stage2_kernels("gfx942")
    by_block_m = {}
    for name, kernel in sorted(_stage2_kernels("gfx950").items()):
        if name not in gfx942:
            by_block_m.setdefault(kernel.MPerBlock, name)
    return sorted(by_block_m.items())


GFX950_ONLY = _gfx950_only_by_block_m()


def _child(kernel_name, block_m):
    """Run stage 2 with kernel_name on the current device; print its cosine."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe_bf16_asm import moe_sorting_ck
    from aiter.ops.moe_op import ck_moe_stage2_fwd
    from aiter.ops.shuffle import shuffle_weight

    torch.manual_seed(0)
    dev = torch.device("cuda")
    bf16 = torch.bfloat16
    w1 = torch.empty(EXPERTS, 2 * INTER_DIM, MODEL_DIM, device=dev, dtype=bf16)
    w2 = torch.randn(EXPERTS, MODEL_DIM, INTER_DIM, device=dev, dtype=bf16) * 0.02
    inter = torch.randn(TOKENS, TOPK, INTER_DIM, device=dev, dtype=bf16)
    weights, ids = torch.softmax(torch.randn(TOKENS, EXPERTS, device=dev), -1).topk(
        TOPK, -1
    )
    ids, weights = ids.to(torch.int32), weights.to(torch.float32)
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid, _ = moe_sorting_ck(
        ids, weights, EXPERTS, MODEL_DIM, bf16, block_size=block_m
    )
    w2_shuffled = shuffle_weight(w2, (16, 16))
    w2_shuffled.is_shuffled = True
    out = torch.zeros(TOKENS, MODEL_DIM, device=dev, dtype=bf16)
    ck_moe_stage2_fwd(
        inter,
        w1,
        w2_shuffled,
        sorted_ids,
        sorted_expert_ids,
        num_valid,
        out,
        TOPK,
        kernelName=kernel_name,
        block_m=block_m,
        sorted_weights=sorted_weights,
        quant_type=QuantType.No,
        activation=ActivationType.Silu,
    )
    torch.cuda.synchronize()
    expected = torch.zeros(TOKENS, MODEL_DIM, device=dev, dtype=torch.float32)
    for token in range(TOKENS):
        for k in range(TOPK):
            expert = ids[token, k].item()
            expected[token] += weights[token, k] * (
                inter[token, k].float() @ w2[expert].float().T
            )
    cosine = torch.nn.functional.cosine_similarity(
        out.float().flatten(), expected.flatten(), dim=0
    ).item()
    print(f"COSINE {cosine:.6f}")


@pytest.mark.skipif(not _GFX942, reason="Needs a gfx942 device")
@pytest.mark.parametrize(
    "block_m,kernel_name", GFX950_ONLY, ids=[f"block_m{m}" for m, _ in GFX950_ONLY]
)
def test_gfx950_only_kernel_name_falls_back_on_gfx942(block_m, kernel_name):
    run = subprocess.run(
        [sys.executable, __file__, kernel_name, str(block_m)],
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    log = run.stdout + run.stderr
    assert run.returncode == 0, log[-3000:]
    # The kernel was refused, not run: the warning names it.
    assert f"ck kernel {kernel_name} is not built for gfx942" in log or (
        f"ck kernel not found: {kernel_name}" in log
    ), log[-3000:]
    cosine = float(log.split("COSINE ")[1].split()[0])
    assert cosine > 0.999, log[-3000:]


def test_the_codegen_has_gfx950_only_stage2_kernels():
    # Without these the test above checks nothing.
    assert GFX950_ONLY


if __name__ == "__main__":
    _child(sys.argv[1], int(sys.argv[2]))
