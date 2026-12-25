# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check gfx1150 Dao-AI FA2 and FA3 dispatch separately from the numerical op tests."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "mode", ["groups", "missing", "override", "autotune", "other_cu"]
)
def test_dao_ai_prefill_dispatch(mode, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires ROCm")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1150":
        pytest.skip("requires gfx1150")

    from aiter.ops.triton.utils.config_utils import get_config_cu_num

    if get_config_cu_num() not in (12, 16):
        pytest.skip("requires 12 or 16 CU")

    # Dao-AI reads the environment at import and caches JSON entries by group.
    env = os.environ.copy()
    env["FLASH_ATTENTION_TRITON_AMD_AUTOTUNE"] = "1" if mode == "autotune" else "0"
    env.pop("FLASH_ATTENTION_FWD_TRITON_AMD_CONFIG_JSON", None)
    if mode == "other_cu":
        env["CU_NUM"] = "8"
    subprocess.run([sys.executable, __file__, mode, str(tmp_path)], env=env, check=True)


def _check_dispatch(mode, tmp_path):
    import torch

    table = Path("gfx1150/triton/attention/mha_v3/DEFAULT.json")
    checkout = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(checkout))
    root = checkout / "aiter/ops/triton/configs"
    groups = json.loads((root / table).read_text())
    if mode == "override":
        os.environ["FLASH_ATTENTION_FWD_TRITON_AMD_CONFIG_JSON"] = json.dumps(
            groups["mid_head_bf16"]
        )

    from aiter.ops.triton._triton_kernels.attention.dao_ai import fwd_prefill
    from aiter.ops.triton.attention import mha, mha_v3
    from aiter.ops.triton.utils import config_utils

    cases = {
        "small_head_unaligned": (1, 1537, 1537, 24, 64, torch.float16),
        "mid_head_bf16": (1, 4095, 256, 12, 128, torch.bfloat16),
        "large_head": (2, 256, 256, 8, 160, torch.float16),
        "mid_head_self_bf16": (1, 256, 256, 20, 128, torch.bfloat16),
    }
    if mode == "missing":
        path = tmp_path / table
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps({k: v for k, v in groups.items() if k != "small_head_unaligned"})
        )
        config_utils.AITER_TRITON_CONFIGS_PATH = str(tmp_path)

    launches = []

    def record(*args, **kwargs):
        launches.append(kwargs)

    # Observe real launches from the public wrapper without replacing the kernel.
    fwd_prefill.attn_fwd.fn.add_pre_run_hook(record)
    names = cases if mode in ("groups", "missing") else ["small_head_unaligned"]
    for name in names:
        batch, sq, sk, heads, dim, dtype = cases[name]
        q, k, v = (
            torch.randn(batch, length, heads, dim, device="cuda", dtype=dtype)
            for length in (sq, sk, sk)
        )
        expected = groups[name]
        if mode == "override":
            expected = groups["mid_head_bf16"]
        elif mode in ("autotune", "other_cu") or (
            mode == "missing" and name == "small_head_unaligned"
        ):
            expected = fwd_prefill.fwd_prefill_autotune_configs[0].all_kwargs()
        wanted = {key: expected[key] for key in groups[name]}
        for wrapper, options in (
            (mha.flash_attn_func, {"implementation": "dao_ai"}),
            (mha_v3.flash_attn_func, {}),
        ):
            launches.clear()
            wrapper(q, k, v, causal=False, **options)
            torch.cuda.synchronize()
            assert launches, (wrapper.__module__, name)
            actual = {key: launches[-1][key] for key in wanted}
            assert actual == wanted, (wrapper.__module__, name, actual, wanted)


if __name__ == "__main__":
    _check_dispatch(sys.argv[1], Path(sys.argv[2]))
