# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Observe gfx1201 dense FP8 launches without changing the autotuner."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "mode", ["default", "missing", "missing_long", "override", "autotune"]
)
def test_dense_fp8_dispatch(mode, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires ROCm")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")

    # Dao-AI reads the environment at import and caches the config file.
    env = os.environ.copy()
    env["FLASH_ATTENTION_TRITON_AMD_AUTOTUNE"] = "1" if mode == "autotune" else "0"
    env.pop("FLASH_ATTENTION_FWD_TRITON_AMD_CONFIG_JSON", None)
    subprocess.run([sys.executable, __file__, mode, str(tmp_path)], env=env, check=True)


def _check_dispatch(mode, tmp_path):
    import torch

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    table = Path("gfx1201/triton/attention/mha_v3/DEFAULT.json")
    configs = json.loads((root / "aiter/ops/triton/configs" / table).read_text())
    tuned = configs["dense_fp8"]
    long_tile = configs["dense_fp8_long"]
    if mode == "override":
        override = dict(tuned, num_stages=tuned["num_stages"] + 1)
        os.environ["FLASH_ATTENTION_FWD_TRITON_AMD_CONFIG_JSON"] = json.dumps(override)

    from aiter.ops.triton._triton_kernels.attention.dao_ai import fwd_prefill
    from aiter.ops.triton.attention import mha_v3
    from aiter.ops.triton.utils import config_utils

    if mode in ("missing", "missing_long"):
        del configs["dense_fp8" if mode == "missing" else "dense_fp8_long"]
        path = tmp_path / table
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(configs))
        config_utils.AITER_TRITON_CONFIGS_PATH = str(tmp_path)

    launches = []

    def record(*args, **kwargs):
        launches.append({key: kwargs[key] for key in tuned})

    fwd_prefill.attn_fwd.fn.add_pre_run_hook(record)
    default = fwd_prefill.fwd_prefill_autotune_configs[0].all_kwargs()
    stock = {key: default[key] for key in tuned}
    if mode == "override":
        assert stock == override
    if mode == "default":
        assert stock != tuned

    def check(length, kv_length, dim, expected, causal=False, heads=32):
        q, k, v = (
            torch.randn(1, n, heads, dim, device="cuda", dtype=torch.bfloat16)
            for n in (length, kv_length, kv_length)
        )
        launches.clear()
        mha_v3.flash_attn_fp8_func(q, k, v, causal=causal)
        torch.cuda.synchronize()
        assert launches and launches[-1] == expected

    check(1024, 1024, 64, tuned if mode in ("default", "missing_long") else stock)
    check(
        4097, 4097, 128, long_tile if mode in ("default", "missing") else stock, heads=8
    )
    if mode == "default":
        check(256, 77, 64, tuned, heads=20)
        check(128, 77, 64, stock, heads=8)
        check(1024, 1024, 96, tuned, heads=8)
        check(4096, 4096, 128, tuned, heads=16)
        check(4096, 4096, 128, stock, heads=8)
        check(4097, 4096, 128, stock, heads=8)
        check(2048, 2048, 72, stock, heads=5)
        check(2048, 2048, 72, stock, heads=16)
        check(2048, 2112, 128, tuned)
        check(2048, 2113, 128, stock)
        check(1024, 1024, 64, stock, causal=True)


if __name__ == "__main__":
    _check_dispatch(sys.argv[1], Path(sys.argv[2]))
