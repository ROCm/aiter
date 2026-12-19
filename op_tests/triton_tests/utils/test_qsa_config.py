# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU-side dispatch checks for the packaged gfx942/80-CU QSA config."""

import pytest

from aiter.ops.triton.utils import config_utils, qsa_config_utils
from op_tests.triton_tests.utils.qsa_test_utils import qsa_config_device


@pytest.fixture
def _packaged_config(monkeypatch):
    with qsa_config_device(monkeypatch):
        folder = config_utils.resolve_config_dir("attention", "QSA", backend="triton")
        assert "/gfx942/80cu/" in folder
        yield config_utils.load_config_json(f"{folder}/QSA-GQA-BF16.json")


@pytest.mark.parametrize("heads", [8, 4])
@pytest.mark.parametrize(
    "rows,bucket",
    [
        (1, "N_LEQ_1"),
        (2, "N_LEQ_5"),
        (5, "N_LEQ_5"),
        (6, "N_LEQ_8"),
        (8, "N_LEQ_8"),
        (9, "N_LEQ_10"),
        (10, "N_LEQ_10"),
        (11, "N_LEQ_20"),
        (20, "N_LEQ_20"),
        (21, "N_LEQ_40"),
        (40, "N_LEQ_40"),
        (41, "N_LEQ_256"),
        (128, "N_LEQ_256"),
    ],
)
def test_qsa_bf16_config_bucket_boundaries(heads, rows, bucket, _packaged_config):
    actual = qsa_config_utils.get_qsa_gqa_config(rows, heads, 1, 256, 2051, 1)
    assert actual == _packaged_config["tiles"][bucket]


@pytest.mark.parametrize(
    "rows,bucket",
    [
        (1, "N_LEQ_5"),
        (2, "N_LEQ_5"),
        (3, "N_LEQ_8"),
        (4, "N_LEQ_8"),
        (5, "N_LEQ_10"),
        (6, "N_LEQ_20"),
        (10, "N_LEQ_20"),
        (11, "N_LEQ_40"),
        (20, "N_LEQ_40"),
        (21, "N_LEQ_256"),
        (128, "N_LEQ_256"),
    ],
)
def test_qsa_bf16_config_counts_kv_heads(rows, bucket, _packaged_config):
    actual = qsa_config_utils.get_qsa_gqa_config(rows, 16, 2, 256, 2051, 1)
    assert actual == _packaged_config["tiles"][bucket]


@pytest.mark.parametrize("page_size", [1, 16, 64])
@pytest.mark.parametrize("heads,kv_heads", [(16, 2), (8, 1), (4, 1)])
def test_qsa_bf16_config_supported_pages(page_size, heads, kv_heads, _packaged_config):
    actual = qsa_config_utils.get_qsa_gqa_config(
        8, heads, kv_heads, 256, 2051, page_size
    )
    bucket = "N_LEQ_20" if kv_heads == 2 else "N_LEQ_8"
    assert actual == _packaged_config["tiles"][bucket]


@pytest.mark.parametrize(
    "change",
    [
        {"rows": 129},
        {"query_heads": 12},
        {"kv_heads": 2},
        {"head_dim": 128},
        {"topk": 2048},
        {"page_size": 8},
    ],
)
def test_qsa_bf16_config_excluded_shapes(change, _packaged_config):
    shape = {
        "rows": 8,
        "query_heads": 8,
        "kv_heads": 1,
        "head_dim": 256,
        "topk": 2051,
        "page_size": 1,
    }
    shape.update(change)
    assert qsa_config_utils.get_qsa_gqa_config(**shape) is None


@pytest.mark.parametrize(
    "arch,cu_count", [("gfx942", 304), ("gfx942", None), ("gfx950", 256)]
)
def test_qsa_bf16_config_missing_device_tree(monkeypatch, arch, cu_count):
    with qsa_config_device(monkeypatch, arch, cu_count):
        assert qsa_config_utils.get_qsa_gqa_config(8, 8, 1, 256, 2051, 1) is None


def test_qsa_cu_tree_preserves_original_defaults(monkeypatch):
    with qsa_config_device(monkeypatch):
        folder = config_utils.resolve_config_dir("attention", "QSA", backend="triton")
        cu_default = config_utils.load_config_json(f"{folder}/DEFAULT.json")
    with qsa_config_device(monkeypatch, cu_count=None):
        folder = config_utils.resolve_config_dir("attention", "QSA", backend="triton")
        plain_default = config_utils.load_config_json(f"{folder}/DEFAULT.json")
    assert cu_default == plain_default
