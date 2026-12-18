# SPDX-License-Identifier: MIT
"""CPU checks for the single-copy layout and the cluster permutation."""

import csv
from pathlib import Path

import pytest
import torch

from aiter.ops.flydsl.iod_gemm import SHAPES, coords, kernel_for, slots
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import compute_kernel_k_pair
from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
    _resolved_wmma_config,
    is_compute_wmma_kernel_name,
)


@pytest.mark.parametrize("n,k", sorted(SHAPES))
def test_placement(n, k):
    pages = ((n + 2047) // 2048) * k // 1024
    phases = torch.randint(0, 2, (pages,), generator=torch.Generator().manual_seed(31))
    g = slots(n, k, phases)
    assert int(g.max()) < pages * 128
    assert g.unique().numel() == g.numel()
    home = (g ^ (g >> 3) ^ (g >> 6) ^ phases[g >> 7]) & 1
    assert (home == ((torch.arange(n // 64)[:, None] // 16) & 1)).all()
    assert (g.reshape(-1, 4, k // 256).diff(dim=1) == 2).all()
    assert (g.reshape(-1, 4 if k == 16384 else 2).diff(dim=1) == 16).all()


def test_short_k_prefetch():
    # Each 512-K copy reads two 256-K panels with one common phase.
    # A new copy must recompute its own half even on a page crossing.
    n, k = 8192, 1536
    g = slots(n, k, [1, 1, 0, 1, 0, 0])
    for m in (16, 32):
        tag = kernel_for(m, n, k, "")
        cfg = dict(_resolved_wmma_config(tag, m, True, True))
        assert cfg["tile_k"] == 512
        assert cfg["num_buffers"] * cfg["tile_k"] == k
        assert cfg["tile_m"] == m and cfg["tile_n"] == 64
        pairs = g.reshape(n // 64, cfg["num_buffers"], 2)
        assert (pairs[:, :, 1] - pairs[:, :, 0] == 16).all()
        assert (pairs[:, 0, 0] % 2 != pairs[:, 2, 0] % 2).any()


@pytest.mark.parametrize(
    "width,group", [(7, 1), (14, 2), (224, 32), (2, 1), (8, 1), (32, 4), (512, 8)]
)
def test_cluster_map(width, group):
    for rows in (1, 3, 8, 16):
        for rot in range(8):
            seen = set()
            for i in range(width * rows):
                r, c = coords(
                    i, rows, width, group, rot, lambda pred, a, b: a if pred else b
                )
                assert 0 <= r < rows and 0 <= c < width
                if i < (rows * (width // (2 * group) * (2 * group)) & -8):
                    assert c // group % 2 == ((i + rot) & 7) >> 2
                seen.add((r, c))
            assert len(seen) == rows * width


def test_dsv4_profiles():
    root = Path(__file__).resolve().parents[2]
    table = (
        root / "aiter/configs/model_configs/dsv4_a8w8_mxfp8_bpreshuffle_tuned_gemm.csv"
    )
    seen = set()
    with table.open() as f:
        for row in csv.DictReader(f):
            if row["gfx"] != "gfx1250" or row["w_scale_block"] != "1x32":
                continue
            m, n, k = (int(row[t]) for t in "MNK")
            tag = kernel_for(m, n, k, row["kernelName"])
            cfg = dict(_resolved_wmma_config(tag, m, True, True))
            tn, tk = cfg["tile_n"], cfg["tile_k"]
            if is_compute_wmma_kernel_name(tag):
                tk *= compute_kernel_k_pair(cfg["num_buffers"], tn, cfg["tile_m"])
                assert tn in (128, 256) and tk == 256
            else:
                assert tk == 256 or (tn <= 64 and tk in (512, 1024))
            assert k % (tk * cfg["split_k"]) == 0
            assert 1024 % (tn * cfg["cluster_n"]) == 0
            assert n % (tn * cfg["cluster_n"] * cfg["persistent_n_tiles"]) == 0
            seen.add((m, n, k))
    assert seen == {(1 << i, n, k) for i in range(4, 16) for n, k in SHAPES}
