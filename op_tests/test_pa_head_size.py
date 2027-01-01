# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Paged attention must reject head sizes its kernels only partly cover.

Checks the launchers' compile() without building a kernel, so no GPU is needed.
"""

import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from csrc.cpp_itfs.pa import pa, pa_ragged, pa_v1

LAUNCHERS = {
    "paged_attention_ragged": (pa_ragged, {}),
    "paged_attention_v1": (
        pa_v1,
        {"alibi_enabled": False, "logits_soft_cap_enabled": False},
    ),
    "paged_attention_rocm": (pa, {"alibi_enabled": "false"}),
}

BF16, FP16, FP8 = "__hip_bfloat16", "_Float16", "uint8_t"

# (head_size, kv_dtype, output dims computed, dims used in Q x K)
REJECTED = [
    (32, BF16, 0, 32),
    (80, BF16, 64, 64),
    (80, FP8, 64, 64),
    (96, BF16, 64, 96),
    (96, FP16, 64, 96),
    (96, FP8, 64, 64),
    (112, BF16, 64, 96),
    (120, BF16, 64, 96),
    (160, BF16, 128, 128),
    (192, FP8, 192, 128),
    (320, BF16, 320, 288),
]
ACCEPTED = [
    (64, BF16),
    (64, FP8),
    (128, BF16),
    (128, FP16),
    (128, FP8),
    (192, BF16),
    (256, BF16),
    (256, FP8),
]


def _compile(op_name, head_size, kv_dtype):
    """Run the launcher's compile() with the kernel build replaced by a stub."""
    module, extra = LAUNCHERS[op_name]
    with patch.object(module, "compile_template_op") as build:
        module.compile(
            gqa_ratio=1,
            head_size=head_size,
            npar_loops=1,
            dtype=BF16 if kv_dtype == FP8 else kv_dtype,
            kv_dtype=kv_dtype,
            fp8_kv_dtype="fp8_e4m3" if kv_dtype == FP8 else "auto",
            out_dtype=BF16,
            block_size=16,
            **extra,
        )
    return build


@pytest.mark.parametrize("op_name", LAUNCHERS)
@pytest.mark.parametrize("head_size, kv_dtype, out_dims, qk_dims", REJECTED)
def test_partly_covered_head_size_is_rejected(
    op_name, head_size, kv_dtype, out_dims, qk_dims
):
    with pytest.raises(ValueError) as error:
        _compile(op_name, head_size, kv_dtype)
    message = str(error.value)
    assert message.startswith(f"{op_name}: head size {head_size} is not supported")
    assert f"{out_dims} of {head_size} output dims" in message
    assert f"{qk_dims} of {head_size} dims in Q x K" in message
    assert "unified_attention" in message


@pytest.mark.parametrize("op_name", LAUNCHERS)
@pytest.mark.parametrize("head_size, kv_dtype", ACCEPTED)
def test_covered_head_size_reaches_the_build(op_name, head_size, kv_dtype):
    _compile(op_name, head_size, kv_dtype).assert_called_once()


if __name__ == "__main__":
    # CI runs this file as a script (.github/scripts/aiter_test.sh).
    sys.exit(pytest.main([__file__, "-q"]))
