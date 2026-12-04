# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTP act_dtype "auto" with a16_max_tokens None: the a16w4 range comes from the
small-M tuned table (a16w4 only where its bf16 rows beat its fp4 ones). Host-only: the
table lookup with the device key fixed, no kernel built."""

from __future__ import annotations

import csv

import pytest

mtp = pytest.importorskip("aiter.ops.flydsl.mega_moe_tp")

KEY = {"gfx": "gfx950", "cu_num": 256}
FIELDS = "gfx,cu_num,model_dim,inter_dim,experts,topk,tp,comm_mode,act,tot,mt,nc,ar2,nsk,xd,sm,us"


def _layer(monkeypatch, path, comm_mode="ar", comm_dtype="bf16", experts=129, topk=5):
    monkeypatch.setattr(mtp, "device_key", lambda device=None: dict(KEY))
    monkeypatch.setattr(
        type(mtp.AITER_CONFIGS),
        "AITER_CONFIG_MEGA_MOE_TP_SM_FILE",
        property(lambda self: str(path)),
    )
    layer = object.__new__(mtp.MegaMoeTP)
    layer.cfg = mtp.MegaMoeTPConfig(
        rank=0,
        world_size=4,
        model_dim=6144,
        inter_dim=768,
        experts=experts,
        topk=topk,
        max_local_tokens=64,
        comm_mode=comm_mode,
        comm_dtype=comm_dtype,
        act_dtype="auto",
    )
    return layer


def _write(path, rows):
    with open(path, "w", newline="") as f:
        f.write(FIELDS + "\n")
        f.writelines(
            f"gfx950,256,6144,768,129,5,4,{mode},{act},{tot},1,0,0,,,,{us}\n"
            for mode, act, tot, us in rows
        )


def test_shipped_table_m3_runs_a4w4_everywhere(monkeypatch):
    """MiniMax-M3.1 TP4 (128 + shared experts, top-4 + shared): the shipped table's fp4 rows
    are faster at every tuned batch (ar 8 tokens: 44.0 vs 51.8 us), so no a16w4 batch.
    """
    path = mtp.AITER_CONFIGS.AITER_CONFIG_MEGA_MOE_TP_SM_FILE
    with open(path) as f:
        have = any(
            r["model_dim"] == "6144" and r["experts"] == "129" and r["act"] == "bf16"
            for r in csv.DictReader(f)
        )
    if not have:
        pytest.skip("the shipped table has no M3.1 bf16 rows")
    for mode in ("ar", "ag_rs"):
        assert _layer(monkeypatch, path, mode)._a16_tuned_max(None) == 0


def test_bf16_faster_prefix(monkeypatch, tmp_path):
    """a16w4 up to the last tuned batch of the leading run where bf16 wins."""
    path = tmp_path / "sm.csv"
    _write(
        path,
        [
            ("ar", "fp4", 8, 50.0),
            ("ar", "bf16", 8, 40.0),
            ("ar", "fp4", 16, 60.0),
            ("ar", "bf16", 16, 55.0),
            ("ar", "fp4", 32, 70.0),
            ("ar", "bf16", 32, 80.0),
            ("ar", "fp4", 64, 90.0),
            ("ar", "bf16", 64, 85.0),  # after a loss: not taken
        ],
    )
    assert _layer(monkeypatch, path)._a16_tuned_max(None) == 17


def test_bf16_comm_rows_first(monkeypatch, tmp_path):
    """bf16 comm reads each format's <mode>_bf16 rows first, as its engine does, and falls
    back to the <mode> rows per format."""
    path = tmp_path / "sm.csv"
    _write(
        path,
        [
            ("ar", "fp4", 8, 50.0),
            ("ar", "bf16", 8, 40.0),
            ("ar_bf16", "fp4", 8, 40.0),
            ("ar_bf16", "bf16", 8, 50.0),
        ],
    )
    assert _layer(monkeypatch, path)._a16_tuned_max(None) == 0
    assert _layer(monkeypatch, path, comm_dtype="fp8")._a16_tuned_max(None) == 9
    # ar_bf16 holds fp4 rows only: bf16 from ar (40.0) against ar_bf16 fp4 (45.0)
    path2 = tmp_path / "sm2.csv"
    _write(
        path2,
        [
            ("ar", "fp4", 8, 50.0),
            ("ar", "bf16", 8, 40.0),
            ("ar_bf16", "fp4", 8, 45.0),
        ],
    )
    assert _layer(monkeypatch, path2)._a16_tuned_max(None) == 9


def test_no_rows_keeps_256(monkeypatch, tmp_path):
    path = tmp_path / "sm.csv"
    _write(path, [("ar", "fp4", 8, 50.0)])
    assert _layer(monkeypatch, path)._a16_tuned_max(None) == 256
