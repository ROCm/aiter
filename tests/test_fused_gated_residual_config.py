# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-side dispatch checks for fused indexed gated residual normalization."""

import itertools
import json
from unittest.mock import Mock

import pytest
from conftest import requires_built_aiter

requires_built_aiter()


@pytest.fixture
def op():
    from aiter.ops.triton._triton_kernels.fusions import (
        fused_indexed_gated_residual_layernorm_adaln as module,
    )

    module._LUTS.clear()
    yield module
    module._LUTS.clear()


def use_table(op, monkeypatch, arch):
    from aiter.ops.triton.utils.config_utils import resolve_config_dir

    directory = resolve_config_dir(
        "fusions",
        "FUSED_INDEXED_GATED_RESIDUAL_LAYERNORM_ADALN",
        arch=arch,
        cu_num=None,
    )
    monkeypatch.setattr(op, "resolve_config_dir", lambda *_: directory)
    return op.load_config_json(f"{directory}/DEFAULT.json", required=False)


def test_width_and_row_cutoffs(op, monkeypatch):
    table = use_table(op, monkeypatch, "gfx1201")
    # Only two exact widths above 2048 have small-M overrides.
    widths = (
        512,
        513,
        1024,
        1025,
        2047,
        2048,
        2049,
        3071,
        3072,
        3073,
        4095,
        4096,
        4097,
    )
    for m, n in itertools.product((252, 253, 256, 257), widths):
        if 253 <= m <= 256 and (513 <= n <= 2048 or n in (3072, 4096)):
            bound = next(b for b in (1024, 2048, 3072, 4096) if n <= b)
            key = f"N_LEQ_{bound}.M_LEQ_256"
        else:
            bound = next(b for b in (512, 2048, 4096, 5376) if n <= b)
            key = f"N_LEQ_{bound}"
        assert op._get_config(m, n, 16, False, True, False) == table[key], (m, n)


@pytest.mark.parametrize(
    "arch,first,next_width", [("gfx1151", 4096, 3072), ("gfx1201", 8192, 3071)]
)
def test_precision_and_modes_at_same_shape(op, monkeypatch, arch, first, next_width):
    table = use_table(op, monkeypatch, arch)
    bucket = "N_LEQ_2048.M_LEQ_16384"
    special = bucket + ".RESBITS_GEQ_32.LAYERSCALE_GEQ_1.RMS_GEQ_1.ROUND_LEQ_0"
    for m, n in itertools.product((first - 1, first, 16384, 16385), (2047, 2048, 2049)):
        for bits, vector, rms, rounding in itertools.product(
            (16, 32), (False, True), (False, True), (False, True)
        ):
            key = "N_LEQ_2048" if n <= 2048 else f"N_LEQ_{next_width}"
            if first <= m <= 16384 and n == 2048:
                if bits == 32 and vector and rms and not rounding:
                    key = special
                elif arch == "gfx1151":
                    key = bucket
            got = op._get_config(m, n, bits, vector, rms, rounding)
            assert got == table[key], (m, n, bits, vector, rms, rounding)


def test_shared_intervals_and_caller_mutation(op, monkeypatch):
    table = use_table(op, monkeypatch, "gfx1201")
    expected = table["N_LEQ_2048"].copy()
    select = Mock(wraps=op.select_leq_config)
    monkeypatch.setattr(op, "select_leq_config", select)
    first = op._get_config(320, 2048, 32, True, True, False)
    select.reset_mock()
    first.pop("BLOCK_M")
    assert op._get_config(320, 2048, 32, True, True, False) == expected
    for m in range(320, 1345):
        n = 1025 + m % 1024
        assert op._get_config(m, n, 32, True, True, False) == expected
    assert op._get_config(320, 2048, 32, True, True, False) == expected
    assert (
        op._get_config(253, 3072, 16, False, False, True)
        == table["N_LEQ_3072.M_LEQ_256"]
    )
    select.assert_not_called()


def test_interval_table_and_reload(op, monkeypatch, tmp_path):
    monkeypatch.setattr(op, "resolve_config_dir", lambda *_: str(tmp_path))
    path = tmp_path / "DEFAULT.json"
    # Cross 1024 distinct intervals and revisit the first one.
    table = {f"M_LEQ_{i}": {"value": i} for i in range(1, 34)}
    table.update({f"N_GEQ_{i}": {"value": -i} for i in range(2, 35)})
    table["any"] = {"value": 0}
    path.write_text(json.dumps(table))
    for m, n in itertools.product(range(1, 34), repeat=2):
        got = op._get_config(m, n, 16, True, False, False)
        assert got["value"] == (m if n == 1 else -n)
    assert op._get_config(1, 1, 16, True, False, False)["value"] == 1

    path.write_text(json.dumps({"N_GEQ_3": {"value": 4}, "any": {"value": 5}}))
    op.load_config_json.cache_clear()
    assert op._get_config(1, 1, 16, True, False, False)["value"] == 5
    assert op._get_config(1, 3, 16, True, False, False)["value"] == 4


def test_cu_tree_and_fallback_after_reload(op, monkeypatch, tmp_path):
    from aiter.ops.triton.utils import config_utils

    monkeypatch.setattr(config_utils, "AITER_TRITON_CONFIGS_PATH", str(tmp_path))
    monkeypatch.setattr(op.arch_info, "get_arch", lambda: "gfx1201")
    monkeypatch.setattr(config_utils, "_CU_NUM_READ", True)
    family = "triton/fusions/fused_indexed_gated_residual_layernorm_adaln"
    for directory, value in (("gfx1201", 1), ("gfx1201/64cu", 2)):
        path = tmp_path / directory / family / "DEFAULT.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"any": {"value": value}}))
    for cu, expected in ((64, 2), (32, 1), (64, 2)):
        monkeypatch.setattr(config_utils, "_CU_NUM", cu)
        assert op._get_config(1, 1, 16, False, False, False)["value"] == expected
    path.unlink()
    op.load_config_json.cache_clear()
    assert op._get_config(1, 1, 16, False, False, False)["value"] == 1
