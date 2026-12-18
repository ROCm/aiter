# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Integration coverage for OPUS COs and gfx950 MXFP8 bpreshuffle kernels."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aiter.ops.opus import (
    gemm_a16w16_opus,
    gemm_op_a16w16,
    opus_bmm,
    opus_gemm,
)
from aiter.ops.opus._arch import GFX950, GFX1250, SUPPORTED_OPUS_ARCHES
from aiter.ops.opus.launch_plan import _get_cached_a16w16_launch_plan
from csrc.opus_gemm.opus_gemm_common import (
    _INT32_MAX,
    CO_KERNELS_JSON,
    DEFAULT_COMPILED_KIDS_BY_NAMESPACE,
    GFX950_MXFP8_CO_KERNELS_JSON,
    GFX1250_4WAVE_CO_KIDS,
    GFX1250_SPLITK_FUSE_KIDS,
    OPUS_KERNEL_TAGS_BY_ARCH_FAMILY,
    _load_co_kernels,
    a8w8_mxscale_bpreshuffle_supports_shape,
    bpreshuffle_workspace_bytes,
    co_image_path,
    get_kernel_instance,
    gfx950_mxfp8_co_kernels_declared,
    gfx1250_4wave_co_kernels_list,
    group_kids,
    kernel_needs_external_workspace,
)


def _co_plan(kid: int, **overrides):
    arguments = {
        "arch": GFX1250,
        "M": 128,
        "N": 128,
        "K": 4096,
        "batch": 1,
        "cu_num": 256,
        "has_bias": False,
        "input_dtype": torch.bfloat16,
        "output_dtype": torch.bfloat16,
        "kid": kid,
        "split_k": 0,
    }
    arguments.update(overrides)
    return _get_cached_a16w16_launch_plan(**arguments)


def _co_test_root() -> Path:
    # CO symbols are cached per process in the host launcher. Run baseline and
    # named candidates in separate pytest processes, never switch mid-process.
    return Path(os.environ.get("OPUS_TEST_CO_ROOT", str(Path(CO_KERNELS_JSON).parent)))


def _co_test_profile_dirs(root: Path) -> list[tuple[Path, str]]:
    """Image directories plus their relative layout for combined/direct roots."""
    if (root / "build_info.json").is_file():
        return [(root, "")]
    return [
        (root / name, name)
        for name in (GFX1250, f"{GFX1250}-strict")
        if (root / name / "build_info.json").is_file()
    ]


def _runtime_arch() -> str | None:
    if torch.version.hip is None or not torch.cuda.is_available():
        return None
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return str(properties.gcnArchName).split(":", 1)[0].lower()


def _representative_kids(kids) -> tuple[int, ...]:
    ordered = sorted(kids)
    representatives = (ordered[0], ordered[len(ordered) // 2], ordered[-1])
    return tuple(dict.fromkeys(representatives))


def _gfx1250_workspace_representatives() -> tuple[int, ...]:
    by_tag = {}
    for kid in sorted(group_kids("SPLITK_KIDS", GFX1250, cu_num=256)):
        instance = get_kernel_instance(GFX1250, "a16w16", kid, cu_num=256)
        if instance is not None:
            by_tag.setdefault(instance.kernel_tag, kid)
    return tuple(by_tag.values())


_CO_ROUTE_KIDS = _representative_kids(GFX1250_4WAVE_CO_KIDS)

# test_gfx950_shipped_table_runs_its_padded_m_range sweeps every OPUS row of the
# tuned mxscale table; it is opt-in, for use after a retune.
_TABLE_SWEEP = os.environ.get("AITER_TEST_OPUS_TABLE_SWEEP") == "1"


def _shipped_mxscale_rows() -> dict[tuple[int, int], list[dict]]:
    """The gfx950 128 x 128 rows of the table the GEMM reads
    (AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE when set, else the
    shipped file), by (N, K), for each (N, K) with an OPUS row."""
    from aiter.jit.core import AITER_CONFIGS

    path = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE
    by_nk: dict[tuple[int, int], list[dict]] = {}
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            if row["gfx"] == GFX950 and row["w_scale_block"] == "128x128":
                by_nk.setdefault((int(row["N"]), int(row["K"])), []).append(row)
    return {
        nk: rows
        for nk, rows in sorted(by_nk.items())
        if any(row["libtype"] == "opus" for row in rows)
    }


@pytest.fixture(scope="module")
def _gfx1250_device() -> torch.device:
    arch = _runtime_arch()
    if arch != GFX1250:
        pytest.skip(f"requires gfx1250 hardware, got {arch!r}")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture(scope="module")
def _gfx950_device() -> torch.device:
    import aiter
    from aiter.jit.core import get_user_jit_dir

    arch = _runtime_arch()
    if arch != GFX950:
        pytest.skip(f"requires gfx950 hardware, got {arch!r}")
    device = torch.device("cuda", torch.cuda.current_device())
    # Request the CO and JIT kernels exercised below for fresh caches.
    # Build in a subprocess because
    # importing the tuner binds its registry to the current device architecture.
    # Match the parent package and JIT directory when CI installs a wheel.
    aiter_package_root = str(Path(aiter.__file__).resolve().parents[1])
    opus_dir = str(Path(__file__).resolve().parents[1] / "csrc" / "opus_gemm")
    cu_num = torch.cuda.get_device_properties(device).multi_processor_count
    kids = {0, 2, 3, 4, 9, 2566, 3547, 6979, 7504, 7918, 7987, 7991, 7997, 8279}
    if _TABLE_SWEEP:
        # A process cannot load a rebuilt module, so the table's kids go in now.
        kids |= {
            int(row["kernelId"])
            for rows in _shipped_mxscale_rows().values()
            for row in rows
            if row["libtype"] == "opus" and int(row["cu_num"]) == cu_num
        }
    build = """
import sys
sys.path.insert(0, sys.argv[3])
sys.path.insert(0, sys.argv[1])
from opus_gemm_tune import _ensure_kids_compiled
_ensure_kids_compiled(tuple(map(int, sys.argv[4].split(","))), family="a8w8_blockscale_bpreshuffle",
                      gfx="gfx950", cu_num=int(sys.argv[2]))
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            build,
            opus_dir,
            str(cu_num),
            aiter_package_root,
            ",".join(map(str, sorted(kids))),
        ],
        check=True,
        env={**os.environ, "AITER_JIT_DIR": get_user_jit_dir()},
    )
    return device


def _gfx950_mxscale_co_inputs(M, N, K, device):
    X = torch.ones((M, K), device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
    # Keep the rejection reproducer safe even with the old STATIC_N=1536 CO.
    storage_n = max(N, 1536)
    W_storage = torch.ones((storage_n, K), device=device, dtype=torch.float32).to(
        torch.float8_e4m3fn
    )
    W = W_storage[:N]
    x_scale = torch.full((K // 128, M), 127, device=device, dtype=torch.uint8).T.view(
        torch.float8_e8m0fnu
    )
    w_scale_storage = torch.full(
        (storage_n // 128, K // 128), 127, device=device, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    w_scale = w_scale_storage[: N // 128]
    backing = torch.full(
        (M * storage_n + 4096,), -7.0, device=device, dtype=torch.bfloat16
    )
    Y = backing[: M * N].view(M, N)
    return X, W, x_scale, w_scale, Y, backing


@pytest.mark.parametrize(
    ("kid", "shape"),
    (
        (0, (256, 1024, 128)),  # Original out-of-bounds write reproducer.
        (3, (10240, 1536, 7168)),  # Grouped-M tile order.
    ),
)
def test_gfx950_mxscale_co_accepts_supported_shape(kid, shape, _gfx950_device):
    M, N, K = shape
    X, W, x_scale, w_scale, Y, backing = _gfx950_mxscale_co_inputs(
        M, N, K, _gfx950_device
    )
    actual = opus_gemm(
        X,
        W,
        Y,
        family="a8w8_blockscale_bpreshuffle",
        kid=kid,
        layout="bpreshuffle",
        x_scale=x_scale,
        w_scale=w_scale,
    )
    torch.cuda.synchronize(_gfx950_device)
    assert actual is Y
    # FP8 inputs are one and E8M0 scales are one, so every dot product is K.
    assert (Y == K).all().item(), f"incorrect output for kid={kid}, shape={shape}"
    assert (backing[M * N :] == -7.0).all().item(), "CO modified output canary"


# a8w8_blockscale_mxfp8 (plain-B NT / NN / TT / TN) COs. Eight kids per direction (NT 0-7,
# NN 8-15, TT 16-23, TN 24-31): 256x256, 256x128, 256x256 GroupM 4 / 8 / 16 and 256x128
# GroupM 4 / 8 / 16. Every kid takes any M, N and K >= 1 and reads its operands in
# place.
_MXFP8_FIRST_KID = {"NT": 0, "NN": 8, "TT": 16, "TN": 24}
_MXFP8_DIRECTIONS = tuple(_MXFP8_FIRST_KID)


def _gfx950_mxfp8_inputs(direction, M, N, K, device):
    """Plain operands of C = A @ B stored as `direction` (first letter A, second B, BLAS
    op), their scales with ceil(K / 128) K groups and ceil(N / 128) N groups, and the
    reference.

    Each operand is the head of a buffer that continues with FP8 NaN bytes, so a kernel
    that used anything past the operand (K rows past one stored [K, M] / [K, N], bytes
    past the last row of one stored [M, K] / [N, K]) would return NaN. Within a
    K-contiguous operand the bytes past K of a row are the next row's values.
    """
    gen = torch.Generator(device=device).manual_seed(M + 7 * N + 13 * K)
    k_groups, n_groups = -(-K // 128), -(-N // 128)
    a = torch.randn(M, K, device=device, generator=gen).to(torch.float8_e4m3fn)
    b = torch.randn(K, N, device=device, generator=gen).to(torch.float8_e4m3fn)
    # E8M0 exponents around 2^0: A [M, K/128], B [K/128, N/128].
    sa = torch.randint(
        124, 131, (M, k_groups), device=device, generator=gen, dtype=torch.uint8
    )
    sb = torch.randint(
        124, 131, (k_groups, n_groups), device=device, generator=gen, dtype=torch.uint8
    )
    scale_a = torch.exp2(sa.float() - 127).repeat_interleave(128, dim=1)[:, :K]
    scale_b = (
        torch.exp2(sb.float() - 127)
        .repeat_interleave(128, dim=0)[:K]
        .repeat_interleave(128, dim=1)[:, :N]
    )
    ref = (a.float() * scale_a) @ (b.float() * scale_b)

    def stored(operand):  # row-major copy followed by 4096 NaN bytes
        rows, cols = operand.shape
        backing = torch.full(
            (rows * cols + 4096,), 0x7F, device=device, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        backing[: rows * cols] = operand.reshape(-1)
        return backing[: rows * cols].view(rows, cols)

    xq = stored(a) if direction[0] == "N" else stored(a.t()).t()
    if direction[1] == "N":
        wq, w_scale = stored(b).t(), sb.contiguous().t()  # storage [K, N]
    else:
        wq, w_scale = stored(b.t()), sb.t().contiguous()  # storage [N, K]
    x_scale = sa.t().contiguous().t()  # column-major bytes, strides (1, M)
    return xq, wq, x_scale, w_scale, ref


def _gfx950_mxfp8_check(Y, ref, what):
    assert Y.shape == ref.shape and Y.dtype == torch.bfloat16, what
    assert not torch.isnan(Y).any().item(), f"{what}: NaN (read past an operand)"
    err = (Y.float() - ref).abs().max().item()
    assert err <= 2e-2 * ref.abs().max().item(), f"{what}: max err {err}"


def _gfx950_mxfp8_guarded_out(M, N, device, pitch=None):
    """A [M, N] output (rows `pitch` apart) inside a buffer of -7 canaries."""
    pitch = N if pitch is None else pitch
    backing = torch.full((M * pitch + 256,), -7.0, device=device, dtype=torch.bfloat16)
    out = backing[: M * pitch].view(M, pitch)[:, :N]
    return backing, out


def _gfx950_mxfp8_canaries_intact(backing, out):
    M, N = out.shape
    pitch = out.stride(0) if M > 1 else N
    body = backing[: M * pitch].view(M, pitch)
    return (body[:, N:] == -7.0).all().item() and (
        backing[M * pitch :] == -7.0
    ).all().item()


# (kid within the direction, shape). Aligned shapes: 256x256 crosses the 64-column scale
# panel (K / 128 = 65); 256x128 takes N an odd multiple of 128; GroupM 4 / 8 / 16 runs a
# partial last group (17 M tiles) with K = 256 (two K tiles, which only the prologue
# copies) and K = 1024 (the main loop copies K tile i + 2). Ragged shapes, on every kid:
# overlapping M tiles and halves (M = 1023, 300, 130), a tile of M < 128, partial N
# tiles on either side of 128 columns, K with a partial last tile, K below 16 and a
# single row, column and element.
_MXFP8_KID_SHAPES = (
    ((0,), (512, 512, 8320)),
    ((1,), (512, 384, 256)),
    ((2, 3, 4, 5, 6, 7), (4352, 768, 256)),
    ((2, 3, 4, 5, 6, 7), (4352, 768, 1024)),
    (range(8), (1023, 700, 1025)),
    (range(8), (300, 300, 300)),
    (range(8), (130, 250, 700)),
    (range(8), (7, 100, 2049)),
    (range(8), (255, 130, 15)),
    (range(8), (1, 300, 640)),
    (range(8), (300, 1, 641)),
    (range(8), (1, 1, 1)),
)
_MXFP8_KID_CASES = tuple(
    (direction, kid, shape)
    for kids, shape in _MXFP8_KID_SHAPES
    for direction in _MXFP8_DIRECTIONS
    for kid in kids
)


def _gfx950_mxfp8_run_kid(xq, wq, x_scale, w_scale, kid, Y=None):
    if Y is None:
        Y = torch.empty(
            xq.shape[0], wq.shape[0], device=xq.device, dtype=torch.bfloat16
        )
    return opus_gemm(
        xq,
        wq,
        Y,
        family="a8w8_blockscale_mxfp8",
        kid=kid,
        layout="plain",
        x_scale=x_scale,
        w_scale=w_scale,
    )


@pytest.mark.parametrize(("direction", "kid", "shape"), _MXFP8_KID_CASES)
def test_gfx950_mxfp8_direction_co_matches_reference(
    direction, kid, shape, _gfx950_device
):
    # The exact-kid path: every kid runs every shape, aligned or not.
    xq, wq, x_scale, w_scale, ref = _gfx950_mxfp8_inputs(
        direction, *shape, _gfx950_device
    )
    backing, out = _gfx950_mxfp8_guarded_out(*ref.shape, _gfx950_device)
    Y = _gfx950_mxfp8_run_kid(
        xq, wq, x_scale, w_scale, _MXFP8_FIRST_KID[direction] + kid, out
    )
    torch.cuda.synchronize(_gfx950_device)
    _gfx950_mxfp8_check(Y, ref, f"{direction} kid {kid} {shape}")
    assert _gfx950_mxfp8_canaries_intact(backing, out), "wrote past the output"


@pytest.mark.parametrize(
    ("direction", "other_kid"), (("NT", 8), ("NN", 16), ("TT", 8), ("TN", 8))
)
def test_gfx950_mxfp8_direction_co_rejects_other_layout(
    direction, other_kid, _gfx950_device
):
    # Another direction's launcher must reject these operand strides before launch.
    xq, wq, x_scale, w_scale, _ = _gfx950_mxfp8_inputs(
        direction, 256, 256, 128, _gfx950_device
    )
    with pytest.raises(RuntimeError, match="CO expects XQ strides"):
        _gfx950_mxfp8_run_kid(xq, wq, x_scale, w_scale, other_kid)


# gemm_a8w8_blockscale_opus picks the kid by shape (see
# test_gfx950_mxfp8_direction_kid_pick for the rule). M, N and K each over a run of
# sizes around the tile, half-tile, 16-row and K-tile edges, the other two fixed.
_MXFP8_API_SHAPES = (
    (512, 512, 8320),
    (4352, 1024, 256),
    (16384, 256, 256),
    (1023, 1023, 1023),
    (4095, 257, 513),
    (17, 129, 300),
    (100, 200, 5),
    *((m, 200, 300) for m in (1, 2, 15, 16, 17, 127, 128, 129, 255, 256, 257, 271)),
    *((50, n, 300) for n in (1, 7, 8, 9, 15, 16, 17, 127, 128, 129, 255, 256, 257)),
    *((50, 200, k) for k in (1, 2, 15, 16, 17, 127, 128, 129, 255, 256, 257, 385)),
    (37, 256, 8321),  # a partial 16-row scaleA group in a refilled scale panel
)


@pytest.mark.parametrize("direction", _MXFP8_DIRECTIONS)
@pytest.mark.parametrize("shape", _MXFP8_API_SHAPES)
def test_gfx950_mxfp8_direction_api_matches_reference(direction, shape, _gfx950_device):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    xq, wq, x_scale, w_scale, ref = _gfx950_mxfp8_inputs(
        direction, *shape, _gfx950_device
    )
    backing, out = _gfx950_mxfp8_guarded_out(*ref.shape, _gfx950_device)
    Y = gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, out=out)
    torch.cuda.synchronize(_gfx950_device)
    assert Y is out
    _gfx950_mxfp8_check(Y, ref, f"{direction} {shape}")
    assert _gfx950_mxfp8_canaries_intact(backing, out), "wrote past the output"
    # Without out: a fresh contiguous [M, N].
    Y = gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale)
    torch.cuda.synchronize(_gfx950_device)
    assert Y.is_contiguous()
    _gfx950_mxfp8_check(Y, ref, f"{direction} {shape}")


def test_gfx950_mxfp8_direction_api_reads_operands_in_place(
    _gfx950_device, monkeypatch
):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus, gemm_op_a8w8

    # No padded copy of any operand: the launcher gets the caller's tensors, for a
    # shape with ragged M, N and K.
    xq, wq, x_scale, w_scale, ref = _gfx950_mxfp8_inputs(
        "NT", 1023, 1023, 1023, _gfx950_device
    )
    out = torch.empty(1023, 1023, device=_gfx950_device, dtype=torch.bfloat16)
    launched = []
    launch = gemm_op_a8w8._opus_gemm_a8w8_blockscale_mxfp8_launch_raw

    def spy(*tensors_and_kid):
        launched.append(tensors_and_kid[:5])
        return launch(*tensors_and_kid)

    monkeypatch.setattr(
        gemm_op_a8w8, "_opus_gemm_a8w8_blockscale_mxfp8_launch_raw", spy
    )
    gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, out=out)
    torch.cuda.synchronize(_gfx950_device)
    assert len(launched) == 1
    for passed, given in zip(launched[0], (xq, wq, x_scale, w_scale, out)):
        assert passed is given
    _gfx950_mxfp8_check(out, ref, "NT 1023^3")


def test_gfx950_mxfp8_direction_api_explicit_kid_and_out(_gfx950_device):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    xq, wq, x_scale, w_scale, ref = _gfx950_mxfp8_inputs(
        "TT", 512, 384, 256, _gfx950_device
    )
    out = torch.full(
        (512, 384), float("nan"), device=_gfx950_device, dtype=torch.bfloat16
    )
    Y = gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, kernelId=17, out=out)
    torch.cuda.synchronize(_gfx950_device)
    assert Y is out
    _gfx950_mxfp8_check(Y, ref, "TT kid 17")
    # Any kid of the layout runs any M: 256x256 (kid 16) on M = 272.
    xq, wq, x_scale, w_scale, ref = _gfx950_mxfp8_inputs(
        "TT", 272, 256, 256, _gfx950_device
    )
    Y = gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, kernelId=16)
    torch.cuda.synchronize(_gfx950_device)
    _gfx950_mxfp8_check(Y, ref, "TT kid 16, M = 272")
    # A kid of another layout, and a kid that does not exist.
    with pytest.raises(ValueError, match="kernelId 9 is a NN kernel"):
        gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, kernelId=9)
    with pytest.raises(ValueError, match="kernelId 99 is not"):
        gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, kernelId=99)


@pytest.mark.parametrize("direction", _MXFP8_DIRECTIONS)
def test_gfx950_mxfp8_direction_api_contiguous_column_major_x_scale(
    direction, _gfx950_device
):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    # x_scale as per_group_quant_hip(transpose_scale=True) emits it: column-major
    # bytes ([K/128, M] row-major) in a contiguous [M, K/128] tensor. Four columns of
    # distinct scales, so reading them row-major fails the reference. M = 500 has a
    # partial last 16-row group.
    M, N, K = 500, 384, 512
    xq, wq, x_scale, w_scale, ref = _gfx950_mxfp8_inputs(
        direction, M, N, K, _gfx950_device
    )
    x_scale = x_scale.t().contiguous().view(M, K // 128)
    assert x_scale.is_contiguous() and x_scale.stride() == (K // 128, 1)
    Y = gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale)
    torch.cuda.synchronize(_gfx950_device)
    _gfx950_mxfp8_check(Y, ref, direction)


# A single row or column is stored both ways at once (the bytes are the same), so every
# direction's kids take it: (M, N, K) by explicit kid of each direction.
@pytest.mark.parametrize("first_kid", sorted(_MXFP8_FIRST_KID.values()))
@pytest.mark.parametrize("shape", ((1, 128, 1), (64, 1, 1), (1, 1, 1), (1, 1, 300)))
def test_gfx950_mxfp8_direction_api_single_row_or_column(
    first_kid, shape, _gfx950_device
):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    M, N, K = shape
    gen = torch.Generator(device=_gfx950_device).manual_seed(M + 7 * N + 13 * K)
    a = torch.randn(M, K, device=_gfx950_device, generator=gen).to(torch.float8_e4m3fn)
    b = torch.randn(N, K, device=_gfx950_device, generator=gen).to(torch.float8_e4m3fn)

    def ones(*size):
        return torch.full(size, 127, device=_gfx950_device, dtype=torch.uint8)

    k_groups = -(-K // 128)
    Y = gemm_a8w8_blockscale_opus(
        a, b, ones(M, k_groups), ones(1, k_groups), kernelId=first_kid
    )
    torch.cuda.synchronize(_gfx950_device)
    _gfx950_mxfp8_check(Y, a.float() @ b.float().t(), f"kid {first_kid} {shape}")


# An operand may be a view of a wider buffer: the rows of a [M, K] / [N, K] one, or the
# K rows of a [K, M] / [K, N] one, `extra` bytes further apart than packed, here with
# FP8 NaN in every byte the view leaves out. The output rows are as much further apart.
# A pitch that is a multiple of 128 is the aligned layout a caller would choose.
@pytest.mark.parametrize("direction", _MXFP8_DIRECTIONS)
@pytest.mark.parametrize(
    ("shape", "extra"),
    (
        ((512, 384, 1000), 24),
        ((512, 384, 1000), 3),
        ((272, 512, 1025), 127),
        ((300, 200, 1000), 1),
        ((17, 129, 300), 1000),
        ((1023, 700, 513), 7),
        ((64, 64, 64), 64),
    ),
)
def test_gfx950_mxfp8_direction_api_pitched_views(
    direction, shape, extra, _gfx950_device
):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    M, N, K = shape
    xq, wq, x_scale, w_scale, ref = _gfx950_mxfp8_inputs(
        direction, M, N, K, _gfx950_device
    )

    def wide(operand, k_contiguous):  # operand: logical [R, K]
        R = operand.shape[0]
        rows, cols = (R, K) if k_contiguous else (K, R)
        backing = torch.full(
            (rows, cols + extra), 0x7F, device=_gfx950_device, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        backing[:, :cols] = operand if k_contiguous else operand.t()
        view = backing[:, :cols]
        return view if k_contiguous else view.t()

    xq = wide(xq, direction[0] == "N")
    wq = wide(wq, direction[1] == "T")
    backing, out = _gfx950_mxfp8_guarded_out(M, N, _gfx950_device, pitch=N + extra)
    Y = gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, out=out)
    torch.cuda.synchronize(_gfx950_device)
    _gfx950_mxfp8_check(Y, ref, f"{direction} {shape} extra {extra}")
    assert _gfx950_mxfp8_canaries_intact(backing, out), "wrote between output rows"


def test_gfx950_mxfp8_direction_api_rejects_bad_layouts_and_shapes(_gfx950_device):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    def fp8(*size):
        return torch.zeros(size, device=_gfx950_device, dtype=torch.float8_e4m3fn)

    def ones(*size):
        return torch.full(size, 127, device=_gfx950_device, dtype=torch.uint8)

    xq, wq, x_scale, w_scale = fp8(256, 128), fp8(256, 128), ones(256, 1), ones(2, 1)
    # Neither row- nor column-major A (every other column).
    with pytest.raises(ValueError, match="serves NT / NN / TT / TN storage"):
        gemm_a8w8_blockscale_opus(fp8(256, 256)[:, ::2], wq, x_scale, w_scale)
    # XQ and WQ of different K, also below 16.
    with pytest.raises(ValueError, match="but WQ is"):
        gemm_a8w8_blockscale_opus(fp8(16, 8), fp8(128, 12), ones(16, 1), ones(1, 1))
    # out of another shape, and out with strided columns, for an M that is a multiple
    # of the tile and for one that is not.
    out = torch.empty(256, 128, device=_gfx950_device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out must be"):
        gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, out=out)
    for M in (256, 250):
        out = torch.empty(M, 512, device=_gfx950_device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="out must have contiguous rows"):
            gemm_a8w8_blockscale_opus(
                fp8(M, 128), wq, ones(M, 1), w_scale, out=out[:, ::2]
            )
    # Scales of the wrong shape are rejected by the launcher.
    with pytest.raises(RuntimeError, match="CO expects E8M0 scales"):
        gemm_a8w8_blockscale_opus(xq, wq, ones(256, 2), w_scale)


@pytest.mark.parametrize(
    "shape", ((0, 128, 128), (16, 0, 128), (16, 128, 0), (0, 0, 0))
)
def test_gfx950_mxfp8_direction_api_empty_product(shape, _gfx950_device):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    # An empty product launches nothing: an empty output, or zeros for K = 0.
    M, N, K = shape
    xq = torch.empty(M, K, device=_gfx950_device, dtype=torch.float8_e4m3fn)
    wq = torch.empty(N, K, device=_gfx950_device, dtype=torch.float8_e4m3fn)
    x_scale = torch.empty(M, -(-K // 128), device=_gfx950_device, dtype=torch.uint8)
    w_scale = torch.empty(
        -(-N // 128), -(-K // 128), device=_gfx950_device, dtype=torch.uint8
    )
    Y = gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale)
    assert Y.shape == (M, N) and Y.dtype == torch.bfloat16
    assert not Y.any().item()
    out = torch.full((M, N), 3.0, device=_gfx950_device, dtype=torch.bfloat16)
    assert gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, out=out) is out
    assert not out.any().item()
    # The exact-kid path too.
    out.fill_(3.0)
    _gfx950_mxfp8_run_kid(xq, wq, x_scale, w_scale, 0, out)
    assert not out.any().item()


# The pick by shape (kid within the direction; _select_mxfp8_direction_kid): 256x128
# while its tiles do not outnumber the 256 CUs, GroupM for a tall and narrow grid.
@pytest.mark.parametrize(
    ("shape", "kid"),
    (
        ((512, 512, 1024), 1),  # 8 tiles: 256x128
        ((2048, 4096, 1024), 1),  # 256 tiles of 256x128, 32 wide: no GroupM
        ((2048, 7168, 1024), 0),  # 448 > 256: 256x256
        ((2048, 4224, 1024), 0),  # 264 > 256: 256x256
        ((272, 384, 1024), 1),  # 2 M tiles of 3
        ((1023, 1023, 1023), 6),  # ragged: 4 M tiles of 8: 256x128 GroupM 8
        ((4095, 4095, 4095), 0),  # ragged: 512 > 256
        ((16384, 256, 1024), 6),  # 64 M tiles of 2: 256x128 GroupM 8
        ((16384, 1024, 1024), 2),  # 64 M tiles of 4 256x256: GroupM 4
        ((32768, 512, 1024), 3),  # 128 M tiles of 2 256x256: GroupM 8
        ((16384, 8192, 1024), 0),  # 32 N tiles: no GroupM
    ),
)
def test_gfx950_mxfp8_direction_kid_pick(shape, kid, _gfx950_device):
    from aiter.ops.opus.gemm_op_a8w8 import (
        _device_arch_and_cu,
        _select_mxfp8_direction_kid,
    )

    arch, cu_num = _device_arch_and_cu(_gfx950_device)
    if cu_num != 256:
        pytest.skip("the expected kids are for 256 CUs")
    for direction, first_kid in _MXFP8_FIRST_KID.items():
        picked = _select_mxfp8_direction_kid(direction, *shape, arch, cu_num)
        assert picked == first_kid + kid, f"{direction} {shape}: kid {picked}"


# A, B and the output may each be 4 GiB or larger. Each (M, N, K) puts one operand
# just past 4 GiB along K or along M / N, so both storages of it are covered: one view
# per tile when it is K-contiguous, one per K tile when it is stored [K, M] / [K, N].
# The sizes are ragged: M tiles overlap, the last N tile and the last K tile are
# partial. The last shape's 8.5 GiB output is also past 4 GiB.
_MXFP8_DIRECTION_4GIB_SHAPES = (
    (66061, 256, 65521),  # A, long K
    (1048571, 255, 4224),  # A, long M
    (256, 66061, 65521),  # B, long K
    (4352, 1048571, 4224),  # B, long N; output 8.5 GiB
)


@pytest.mark.parametrize("direction", _MXFP8_DIRECTIONS)
@pytest.mark.parametrize("shape", _MXFP8_DIRECTION_4GIB_SHAPES)
def test_gfx950_mxfp8_direction_api_4gib_operands(direction, shape, _gfx950_device):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    if torch.cuda.mem_get_info(_gfx950_device)[0] < 48 << 30:
        pytest.skip("needs 48 GiB of free GPU memory")
    M, N, K = shape
    assert max(M * K, N * K) > 1 << 32
    gen = torch.Generator(device=_gfx950_device).manual_seed(M + 7 * N + 13 * K)

    def fp8(rows, cols):  # built in row chunks
        out = torch.empty(rows, cols, device=_gfx950_device, dtype=torch.float8_e4m3fn)
        for r in range(0, rows, 4096):
            out[r : r + 4096] = torch.randn(
                min(4096, rows - r), cols, device=_gfx950_device, generator=gen
            ).to(torch.float8_e4m3fn)
        return out

    k_groups, n_groups = -(-K // 128), -(-N // 128)
    a, b = fp8(M, K), fp8(K, N)
    sa = torch.randint(
        124, 131, (M, k_groups), device=_gfx950_device, generator=gen, dtype=torch.uint8
    )
    sb = torch.randint(
        124,
        131,
        (k_groups, n_groups),
        device=_gfx950_device,
        generator=gen,
        dtype=torch.uint8,
    )
    xq = a if direction[0] == "N" else a.t().contiguous().t()
    if direction[1] == "N":
        wq, w_scale = b.t(), sb.t()
    else:
        wq, w_scale = b.t().contiguous(), sb.t().contiguous()
    Y = torch.full((M, N), float("nan"), device=_gfx950_device, dtype=torch.bfloat16)
    gemm_a8w8_blockscale_opus(xq, wq, sa.t().contiguous().t(), w_scale, out=Y)
    torch.cuda.synchronize(_gfx950_device)
    # Every element against the reference, in row chunks.
    bf = (
        b.float()
        * torch.exp2(sb.float() - 127)
        .repeat_interleave(128, dim=0)[:K]
        .repeat_interleave(128, dim=1)[:, :N]
    )
    step = max(1, (256 << 20) // max(K, N))
    for r in range(0, M, step):
        scale_a = torch.exp2(sa[r : r + step].float() - 127).repeat_interleave(
            128, dim=1
        )[:, :K]
        ref = (a[r : r + step].float() * scale_a) @ bf
        err = (Y[r : r + step].float() - ref).abs().max().item()
        assert (
            err <= 2e-2 * ref.abs().max().item()
        ), f"{direction} {shape}: rows {r}..{r + step} max err {err}"


@pytest.mark.parametrize(("direction", "kid"), (("NT", 0), ("TT", 17)))
def test_gfx950_mxfp8_direction_api_rejects_view_past_2gib(
    direction, kid, _gfx950_device
):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    def ones(*size):
        return torch.full(size, 127, device=_gfx950_device, dtype=torch.uint8)

    # What one view of A spans must stay below 2**31 bytes: the 256 rows of a tile of
    # an A stored [M, K] (256 * pitch), 128 K rows of one stored [K, M]. Here the
    # pitch is 2**24, of a two-row view of a wider buffer, so the tensors stay small;
    # the pick and the launcher both go by the pitch, not by K or M.
    pitch = 1 << 24
    backing = torch.zeros(2, pitch, device=_gfx950_device, dtype=torch.float8_e4m3fn)
    wq = torch.zeros(128, 128, device=_gfx950_device, dtype=torch.float8_e4m3fn)
    if direction[0] == "N":
        xq = backing[:, :128]  # [M = 2, K = 128], rows 2**24 apart
        scales = (ones(2, 1), ones(1, 1))
    else:
        xq, wq = backing[:, :128].t(), wq[:, :2]  # [M = 128, K = 2], K rows 2**24 apart
        scales = (ones(128, 1), ones(1, 1))
    with pytest.raises(ValueError, match=f"no {direction} MXFP8 kernel supports"):
        gemm_a8w8_blockscale_opus(xq, wq, *scales)
    with pytest.raises(ValueError, match=rf"kernelId {kid} \({direction}\) does not"):
        gemm_a8w8_blockscale_opus(xq, wq, *scales, kernelId=kid)
    # The launcher checks the same extents for a caller that skips the API.
    with pytest.raises(RuntimeError, match="CO tensor extent exceeds pipeline limits"):
        _gfx950_mxfp8_run_kid(xq, wq, *scales, kid)


def test_gfx950_mxfp8_direction_api_single_row_other_storage(_gfx950_device):
    from aiter.ops.opus import gemm_a8w8_blockscale_opus

    # One row of A and of B is NT, NN, TT and TN at once. As NT / NN / TT the K pitch
    # of 2**24 - 3 is past what a tile may span; as TN (K rows 1 apart) it runs.
    K = (1 << 24) - 3
    gen = torch.Generator(device=_gfx950_device).manual_seed(K)
    a = torch.randn(1, K, device=_gfx950_device, generator=gen).to(torch.float8_e4m3fn)
    b = torch.randn(1, K, device=_gfx950_device, generator=gen).to(torch.float8_e4m3fn)
    ones = torch.full((1, -(-K // 128)), 127, device=_gfx950_device, dtype=torch.uint8)
    Y = gemm_a8w8_blockscale_opus(a, b, ones, ones)
    torch.cuda.synchronize(_gfx950_device)
    _gfx950_mxfp8_check(Y, a.float() @ b.float().t(), f"(1, 1, {K})")
    with pytest.raises(ValueError, match=r"kernelId 0 \(NT\) does not support"):
        gemm_a8w8_blockscale_opus(a, b, ones, ones, kernelId=0)


# What the kernels address or count in 32 bits (mxfp8_view_extents), by the first kid
# of a direction (256x256) and its 256x128 one. No GPU: the pick and the generated
# launcher apply the same list.
@pytest.mark.parametrize(
    ("direction", "kid", "shape", "strides", "supported"),
    (
        # scaleB [N/128, K/128] of 2**32 bytes.
        ("NT", 0, (2, 4194177, 16777089), {}, False),
        # K past INT32_MAX - 127 (the K tiles are counted in int), and at the bound.
        ("TN", 0, (2, 3, 1 << 31), {}, False),
        ("TN", 0, (2, 3, (1 << 31) - 255), {}, False),
        ("TN", 0, (1, 3, (1 << 31) - 256), {}, True),
        # A stored [M, K]: one view spans the 256 rows of a tile.
        ("NT", 0, (130, 2, 257), {"stride_a": 16647159}, False),
        ("NT", 0, (130, 2, 257), {"stride_a": 8388607}, False),
        ("NT", 0, (130, 2, 257), {"stride_a": 8388606}, True),
        # A stored [K, M]: 128 K rows.
        ("TT", 0, (2, 2, 257), {"stride_a": 16777212}, True),
        ("TT", 0, (2, 2, 257), {"stride_a": 16777213}, False),
        # B stored [N, K]: the B_N rows of a tile, 256 or 128.
        ("NT", 0, (2, 130, 257), {"stride_b": 8388607}, False),
        ("NT", 1, (2, 130, 257), {"stride_b": 16777212}, True),
        ("NT", 1, (2, 130, 257), {"stride_b": 16777213}, False),
        # 256 rows of the output.
        ("NT", 1, (8193, 1000, 2), {"stride_c": 4210751}, True),
        ("NT", 0, (8193, 1000, 2), {"stride_c": 4210751}, False),
    ),
)
def test_gfx950_mxfp8_direction_extent_bounds(
    direction, kid, shape, strides, supported
):
    instance = get_kernel_instance(
        GFX950, "a8w8_blockscale_mxfp8", _MXFP8_FIRST_KID[direction] + kid, cu_num=256
    )
    assert (
        a8w8_mxscale_bpreshuffle_supports_shape(instance, *shape, **strides)
        is supported
    )


def test_gfx950_mxfp8_direction_kid_pick_falls_back_with_its_group_m():
    from aiter.ops.opus.gemm_op_a8w8 import _select_mxfp8_direction_kid

    # 33 M tiles of 8 (256x128): more than 256 CUs, so 256x256 GroupM 4 (kid 2). With
    # output rows 4210751 apart no 256x256 kid supports the shape, and 256x128 takes
    # the GroupM of its own grid, 8 (kid 6), not the 4 of the width it replaces.
    shape = (8193, 1000, 2)
    for direction, first_kid in _MXFP8_FIRST_KID.items():
        pick = [
            _select_mxfp8_direction_kid(
                direction, *shape, GFX950, 256, None, None, stride_c
            )
            for stride_c in (None, 4210751)
        ]
        assert pick == [first_kid + 2, first_kid + 6], f"{direction}: {pick}"


def test_gfx950_mxfp8_shipped_co_images_match_build_info():
    # The .co images in the tree are the ones build_info.json records (rebuild both with
    # the command in gen_co/README.md; the build is reproducible bit for bit), one per
    # declared kid, without register spills or scratch.
    image_dir = (
        Path(GFX950_MXFP8_CO_KERNELS_JSON).parent / "gfx950" / "a8w8_blockscale_mxfp8"
    )
    build_info = json.loads((image_dir / "build_info.json").read_text())
    declared = {
        kid: entry["symbol"] for kid, entry in gfx950_mxfp8_co_kernels_declared.items()
    }
    assert len(declared) == 32
    assert {
        entry["kid"]: entry["symbol"] for entry in build_info["kernels"]
    } == declared
    for entry in build_info["kernels"]:
        assert entry["status"] == "ready" and entry["undefined_symbols"] == []
        assert entry["kernarg_segment_size"] == 96
        assert entry["vgpr_spill_count"] == entry["sgpr_spill_count"] == 0
        assert entry["private_segment_fixed_size"] == 0
        flags = gfx950_mxfp8_co_kernels_declared[entry["kid"]]["device_flags"]
        assert entry["device_flags"][: len(flags)] == flags
        assert (
            entry["co_sha256"]
            == hashlib.sha256((image_dir / entry["image"]).read_bytes()).hexdigest()
        ), entry["image"]
    assert sorted(path.name for path in image_dir.glob("*.co")) == sorted(
        entry["image"] for entry in build_info["kernels"]
    )


@pytest.fixture
def _mxscale_csv(tmp_path, monkeypatch):
    from aiter.jit.core import AITER_CONFIGS
    from aiter.ops import gemm_op_a8w8 as op

    path = tmp_path / "mxscale.csv"
    monkeypatch.setenv(
        "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE", str(path)
    )

    def clear():
        AITER_CONFIGS.get_config_file.cache_clear()
        op._load_mxscale_bpreshuffle_tuned.cache_clear()
        op._mxscale_bpreshuffle_tuned_nk.cache_clear()
        op.get_mxscale_bpreshuffle_config.cache_clear()
        op._MXSCALE_UNTUNED_REPORTED.clear()

    def write(shape, kid, cu_num):
        instance = get_kernel_instance(
            GFX950, "a8w8_blockscale_bpreshuffle", kid, cu_num=cu_num
        )
        row = {
            "gfx": GFX950,
            "cu_num": cu_num,
            "M": shape[0],
            "N": shape[1],
            "K": shape[2],
            "w_scale_block": "128x128",
            "libtype": "opus",
            "kernelId": kid,
            "splitK": 1,
            "us": 1.0,
            "kernelName": instance.name,
            "tflops": 1.0,
            "bw": 1.0,
            "errRatio": 0.001,
        }
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, row.keys())
            writer.writeheader()
            writer.writerow(row)
        clear()

    clear()
    yield write
    clear()


@pytest.mark.parametrize(
    ("case", "shape", "kid", "expected_backend"),
    (
        ("jit", (1344, 768, 7168), 3547, "opus"),
        ("co", (10240, 1536, 7168), 3, "opus"),
        ("padded_m", (10239, 1536, 7168), 3, "opus"),
        ("padded_m_opus", (1343, 768, 7168), 3547, "opus"),
        ("fp16", (256, 1024, 256), 0, "mxpsh"),
    ),
)
def test_gfx950_mxscale_production_csv_dispatch(
    case, shape, kid, expected_backend, _gfx950_device, _mxscale_csv, monkeypatch
):
    from aiter import dtypes
    from aiter.ops import gemm_op_a8w8 as op
    from aiter.ops import opus
    from aiter.ops.flydsl import batched_gemm_a8w8, mxscale_preshuffle_kernels
    from aiter.test_common import checkAllclose
    from csrc.gemm_a8w8_mxfp8_bpreshuffle.gemm_a8w8_mxfp8_bpreshuffle_tune import (
        generate_data,
        run_torch,
    )

    m, n, k = shape
    # A padded-M lookup: the row is tuned at the next M the table rounds to, and
    # its kernel runs the real M.
    csv_shape = ({"padded_m": 10240, "padded_m_opus": 1344}.get(case, m), n, k)
    cu_num = torch.cuda.get_device_properties(_gfx950_device).multi_processor_count
    _mxscale_csv(csv_shape, kid, cu_num)
    # Exercise the real CSV loader and padded-M lookup, without replacing it.
    config = op.get_mxscale_bpreshuffle_config(m, n, k, "128x128")
    assert config["kernelId"] == kid

    calls = []
    original_opus = opus.opus_gemm
    original_bmm = batched_gemm_a8w8.run_bmm_a8w8_mxfp8
    original_mxpsh = mxscale_preshuffle_kernels.run_gemm_a8w8_mxfp8_gfx950

    def capture_opus(*args, **kwargs):
        calls.append(("opus", kwargs["kid"]))
        return original_opus(*args, **kwargs)

    def capture_bmm(*args, **kwargs):
        calls.append(("bmm", kwargs.get("kernel_name")))
        return original_bmm(*args, **kwargs)

    def capture_mxpsh(*args, **kwargs):
        calls.append(("mxpsh", args[5]))
        return original_mxpsh(*args, **kwargs)

    monkeypatch.setattr(opus, "opus_gemm", capture_opus)
    monkeypatch.setattr(batched_gemm_a8w8, "run_bmm_a8w8_mxfp8", capture_bmm)
    monkeypatch.setattr(
        mxscale_preshuffle_kernels, "run_gemm_a8w8_mxfp8_gfx950", capture_mxpsh
    )
    data = generate_data(
        m, n, k, seed=0, w_scale_block="128x128", device=_gfx950_device
    )
    dtype = dtypes.fp16 if case == "fp16" else dtypes.bf16
    backing = torch.full((m * n + 4096,), -7.0, dtype=dtype, device=_gfx950_device)
    output = backing[: m * n].view(m, n)
    actual = op.gemm_a8w8_blockscale_bpreshuffle(
        data["x"],
        data["weight_shuffle"],
        data["x_scale"],
        data["w_scale"],
        dtype=dtype,
        out=output,
    )
    torch.cuda.synchronize(_gfx950_device)
    assert actual.data_ptr() == output.data_ptr()
    assert actual.dtype == dtype
    assert calls == [(expected_backend, kid if expected_backend == "opus" else None)]
    reference = run_torch(data["x_deq"], data["w_deq"]).to(dtype)
    error = checkAllclose(reference, actual, printLog=False, catastrophic_check=True)
    assert error <= 0.05, (case, shape, error)
    assert (
        (backing[m * n :] == -7.0).all().item()
    ), "production dispatch modified canary"


def _run_gfx1250_co_case(kid: int, device: torch.device | None = None) -> None:
    instance = gfx1250_4wave_co_kernels_list[kid]
    if device is None:
        arch = _runtime_arch()
        if arch != GFX1250:
            raise RuntimeError(f"requires gfx1250 hardware, got {arch!r}")
        device = torch.device("cuda", torch.cuda.current_device())

    M = instance.B_M * instance.cluster_wg_m + 1
    N = instance.B_N * instance.cluster_wg_n + 1
    K = instance.B_K * instance.num_slots + 1
    context = (
        f"kid={kid}, symbol={instance.name}, tag={instance.kernel_tag}, "
        f"tile=({instance.B_M},{instance.B_N},{instance.B_K}), "
        f"cluster=({instance.cluster_wg_m},{instance.cluster_wg_n}), "
        f"shape=({M},{N},{K})"
    )

    # A0 bring-up runtimes may not provide working GPU RNG/reference kernels.
    # This explicit mode keeps the same shapes and strong checks with CPU data
    # generation/golden; the selected CO still executes on the real device.
    cpu_reference = os.environ.get("OPUS_CO_CPU_REFERENCE") == "1"
    random_device = "cpu" if cpu_reference else device
    generator = torch.Generator(device=random_device).manual_seed(kid)
    A_source = torch.randn(
        (M, K), device=random_device, dtype=torch.bfloat16, generator=generator
    )
    B_source = torch.randn(
        (N, K), device=random_device, dtype=torch.bfloat16, generator=generator
    )
    A, B = A_source.to(device), B_source.to(device)
    Y = torch.full((M, N), float("nan"), device=device, dtype=torch.bfloat16)

    actual = opus_gemm(A, B, Y, family="a16w16", kid=kid, split_k=0)
    torch.cuda.synchronize(device)
    assert actual is Y, context
    checked = actual.cpu() if cpu_reference else actual
    assert torch.isfinite(checked).all().item(), context

    reference = A_source.float() @ B_source.float().T
    try:
        torch.testing.assert_close(checked.float(), reference, rtol=0.03, atol=0.5)
    except AssertionError as error:
        raise AssertionError(f"{context}\n{error}") from error


def _run_gfx1250_co_override_case(available_kid: int, missing_kid: int) -> None:
    override_root = Path(os.environ["OPUS_GEN_CO_DIR"])
    missing_instance = gfx1250_4wave_co_kernels_list[missing_kid]
    missing_images = [
        override_root / directory / f"{missing_instance.name}.co"
        for directory in (GFX1250, f"{GFX1250}-strict", "")
    ]
    try:
        _run_gfx1250_co_case(missing_kid)
    except RuntimeError as error:
        if not any(str(path) in str(error) for path in missing_images):
            raise AssertionError(
                f"override lookup did not report a selected missing-image path {missing_images}: {error}"
            ) from error
    else:
        raise AssertionError(
            f"override lookup unexpectedly found a missing image {missing_images}"
        )

    _run_gfx1250_co_case(available_kid)


def test_co_manifest_uses_supported_architecture_keys():
    document = json.loads(Path(CO_KERNELS_JSON).read_text())
    manifest_arches = {key for key in document if not key.startswith("_")}

    assert GFX1250 in manifest_arches
    assert manifest_arches <= SUPPORTED_OPUS_ARCHES


def test_gfx1250_co_registry_and_launch_contract():
    assert len(gfx1250_4wave_co_kernels_list) == 221
    assert GFX1250_4WAVE_CO_KIDS == frozenset(gfx1250_4wave_co_kernels_list)
    assert min(GFX1250_4WAVE_CO_KIDS) == 496
    assert max(GFX1250_4WAVE_CO_KIDS) == 716
    assert GFX1250_4WAVE_CO_KIDS <= group_kids("NON_SPLITK_KIDS", GFX1250, cu_num=256)
    assert GFX1250_4WAVE_CO_KIDS <= DEFAULT_COMPILED_KIDS_BY_NAMESPACE[(GFX1250, 256)]
    assert GFX1250_4WAVE_CO_KIDS.isdisjoint(
        group_kids("SPLITK_KIDS", GFX1250, cu_num=256)
    )
    assert GFX1250_4WAVE_CO_KIDS.isdisjoint(
        group_kids("BIAS_AWARE_KIDS", GFX1250, cu_num=256)
    )
    assert {
        "a16w16_4wave_co",
        "a16w16_4wave_wl_co",
        "a16w16_4wave_wlr_co",
    } <= OPUS_KERNEL_TAGS_BY_ARCH_FAMILY[GFX1250]["a16w16"]

    kid = min(GFX1250_4WAVE_CO_KIDS)
    assert (
        get_kernel_instance(GFX1250, "a16w16", kid, torch.bfloat16, cu_num=256)
        == gfx1250_4wave_co_kernels_list[kid]
    )
    assert (
        get_kernel_instance(GFX1250, "a16w16", kid, torch.float32, cu_num=256) is None
    )
    assert not kernel_needs_external_workspace(GFX1250, "a16w16", kid, cu_num=256)

    for split_k in (0, 1):
        plan = _co_plan(kid, split_k=split_k)
        assert plan.resolved_kid == kid
        assert plan.abi_split_k == split_k
        assert plan.workspace_spec is None

    with pytest.raises(ValueError, match="does not support split-K"):
        _co_plan(kid, split_k=2)
    with pytest.raises(ValueError, match="does not support output dtype"):
        _co_plan(kid, output_dtype=torch.float32)
    with pytest.raises(ValueError, match="does not support bias"):
        _co_plan(kid, has_bias=True)


# Registry/artifact checks own exhaustive identity coverage. The route itself is
# kid-independent, so cover both entries/split modes with representative ids.
@pytest.mark.parametrize(
    ("kid", "split_k", "entry"),
    (
        (_CO_ROUTE_KIDS[0], 0, "opus_bmm"),
        (_CO_ROUTE_KIDS[1], 1, "opus_bmm"),
        (_CO_ROUTE_KIDS[2], 0, "gemm_a16w16_opus"),
        (_CO_ROUTE_KIDS[0], 1, "gemm_a16w16_opus"),
    ),
)
def test_gfx1250_co_bmm_reaches_exact_launch(kid, split_k, entry, monkeypatch):
    from aiter.ops.opus import dispatch

    calls = []

    def capture(XQ, WQ, Y, bias, workspace, launched_kid, launch_split_k):
        calls.append((XQ, WQ, Y, bias, workspace, launched_kid, launch_split_k))

    monkeypatch.setattr(dispatch, "_device_arch_and_cu", lambda _: (GFX1250, 256))
    monkeypatch.setattr(gemm_op_a16w16, "_device_arch_and_cu", lambda _: (GFX1250, 256))
    monkeypatch.setattr(gemm_op_a16w16, "_opus_gemm_a16w16_launch_raw", capture)
    A = torch.empty((2, 64, 512), device="meta", dtype=torch.bfloat16)
    B = torch.empty((2, 64, 512), device="meta", dtype=torch.bfloat16)
    Y = torch.empty((2, 64, 64), device="meta", dtype=torch.bfloat16)

    if entry == "opus_bmm":
        actual = opus_bmm(A, B, Y, family="a16w16", kid=kid, split_k=split_k)
    else:
        actual = gemm_a16w16_opus(A, B, kernelId=kid, splitK=split_k, out=Y)

    assert actual is Y
    assert len(calls) == 1
    XQ, WQ, output, bias, workspace, launched_kid, launch_split_k = calls[0]
    assert XQ is A and WQ is B and output is Y
    assert bias is None and workspace is None
    assert (launched_kid, launch_split_k) == (kid, split_k)


@pytest.mark.parametrize(
    "kid",
    _gfx1250_workspace_representatives(),
)
def test_gfx1250_workspace_kids_reject_bmm(kid):
    with pytest.raises(ValueError, match="workspace kids require batch=1"):
        _co_plan(kid, M=1, batch=2)


def test_gfx1250_co_assets_and_host_only_codegen(tmp_path, monkeypatch):
    symbols_by_kid = {
        kid: instance.name for kid, instance in gfx1250_4wave_co_kernels_list.items()
    }
    assert len(set(symbols_by_kid.values())) == 221

    for instance in gfx1250_4wave_co_kernels_list.values():
        image = Path(co_image_path(CO_KERNELS_JSON, instance))
        with image.open("rb") as stream:
            assert stream.read(4) == b"\x7fELF"
        assert instance.splitk_workspace_dtype is None

    image_dir = Path(CO_KERNELS_JSON).parent / GFX1250
    build_info = json.loads((image_dir / "build_info.json").read_text())
    assert len(build_info["kernels"]) == 221
    assert {entry["kernarg_segment_size"] for entry in build_info["kernels"]} == {64}
    assert {
        entry["kid"]: entry["symbol"] for entry in build_info["kernels"]
    } == symbols_by_kid
    assert {image.stem for image in image_dir.glob("*.co")} == set(
        symbols_by_kid.values()
    )

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "csrc" / "opus_gemm")
    )
    from codegen.gen_instances_gfx1250 import (
        KARGS_NAME_MAP,
        TRAITS_HEADER_MAP,
        TRAITS_NAME_MAP,
        gen_4wave_co_instance,
    )

    instance = next(iter(gfx1250_4wave_co_kernels_list.values()))
    codegen = SimpleNamespace(
        impl_path=str(tmp_path),
        _host_instantiations=[],
        _device_instantiations=[],
    )
    gen_4wave_co_instance(
        codegen,
        instance,
        traits_header=TRAITS_HEADER_MAP[instance.kernel_tag],
        traits_name=TRAITS_NAME_MAP[instance.kernel_tag],
        kargs_name=KARGS_NAME_MAP[instance.kernel_tag],
    )
    generated = (tmp_path / f"{instance.name}.cuh").read_text()
    assert "opus_co_launch_gfx1250<Traits>" in generated
    assert "aiter_tensor_t &workspace" not in generated
    assert "splitK == 0 || splitK == 1" in generated
    assert len(codegen._host_instantiations) == 1
    assert codegen._device_instantiations == []


def test_gfx1250_named_co_assets_and_placement():
    root = (
        _co_test_root()
        if os.environ.get("OPUS_TEST_CO_ROOT")
        else Path(CO_KERNELS_JSON).parent / "named_reg"
    )
    profiles = _co_test_profile_dirs(root)
    assert profiles, f"no CO build_info found under combined/direct root {root}"
    symbols = {kid: k.name for kid, k in gfx1250_4wave_co_kernels_list.items()}
    for image_dir, _ in profiles:
        build_info = json.loads((image_dir / "build_info.json").read_text())
        assert {
            entry["kid"]: entry["symbol"] for entry in build_info["kernels"]
        } == symbols
        for entry in build_info["kernels"]:
            assert entry["pinning_mode"] == "named-register"
            assert entry["kernarg_segment_size"] == 64
            assert entry["ir_read_register"] > 0 and entry["ir_write_register"] > 0
            assert entry["named_vgpr_tuples"]
            assert entry["wmma_placement_checked"]
            assert entry["wmma_dst_in_named_bank"] == entry["dis_wmma"] > 0
            assert entry["vgpr_spill_count"] == entry["sgpr_spill_count"] == 0
            assert (
                entry["co_sha256"]
                == hashlib.sha256(
                    (image_dir / f"{entry['symbol']}.co").read_bytes()
                ).hexdigest()
            )


@pytest.mark.parametrize(
    "kid",
    sorted(gfx1250_4wave_co_kernels_list),
    ids=lambda kid: f"kid-{kid}",
)
def test_gfx1250_co_kernel_matches_torch(kid, _gfx1250_device, monkeypatch):
    monkeypatch.setenv("OPUS_GEN_CO_DIR", str(_co_test_root()))
    _run_gfx1250_co_case(kid, _gfx1250_device)


@pytest.mark.parametrize("kid", (543, 544, 596, 612, 715, 716))
@pytest.mark.parametrize("case", ("tiny", "one_step", "ring_tail", "steady_tail"))
@pytest.mark.parametrize("split_k", (0, 1))
@pytest.mark.parametrize("pad", (0, 8))
def test_gfx1250_named_co_bmm_and_graph(
    kid, case, split_k, pad, _gfx1250_device, monkeypatch
):
    """Named tuples must survive ring loops and reinitialize on every launch.

    Cover all three CO families, wave layouts, distinct batches, padded source
    rows and both no-split spellings. Poisoning Y before each graph replay catches
    missed stores as well as an accumulator that carries over from a prior run.
    """
    monkeypatch.setenv("OPUS_GEN_CO_DIR", str(_co_test_root()))
    instance = gfx1250_4wave_co_kernels_list[kid]
    if case == "tiny":
        M = N = K = 1
    else:
        M = instance.B_M * instance.cluster_wg_m + 1
        N = instance.B_N * instance.cluster_wg_n + 1
        K = {
            "one_step": instance.B_K - 1,
            "ring_tail": instance.B_K * instance.num_slots + 1,
            "steady_tail": instance.B_K * (2 * instance.num_slots + 1) + 1,
        }[case]
    context = f"kid={kid}, case={case}, split_k={split_k}, pad={pad}, M/N/K={M}/{N}/{K}"
    cpu_reference = os.environ.get("OPUS_CO_CPU_REFERENCE") == "1"
    random_device = "cpu" if cpu_reference else _gfx1250_device
    generator = torch.Generator(device=random_device).manual_seed(kid + K)
    A_source = torch.randn(
        (2, M, K + pad),
        device=random_device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    B_source = torch.randn(
        (2, N, K + pad),
        device=random_device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    # Transfer the complete padded buffers before slicing, preserving source
    # row and batch strides even in CPU-golden mode.
    A = A_source.to(_gfx1250_device)[..., :K]
    B = B_source.to(_gfx1250_device)[..., :K]
    Y = torch.full(
        (2, M, N), float("nan"), device=_gfx1250_device, dtype=torch.bfloat16
    )
    reference = A_source[..., :K].float() @ B_source[..., :K].float().transpose(-1, -2)

    for _ in range(3):
        actual = opus_bmm(A, B, Y, kid=kid, split_k=split_k)
    torch.cuda.synchronize(_gfx1250_device)
    assert actual is Y, context
    checked = Y.cpu() if cpu_reference else Y
    assert torch.isfinite(checked).all().item(), context
    torch.testing.assert_close(
        checked.float(), reference, rtol=0.03, atol=0.5, msg=context
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        opus_bmm(A, B, Y, kid=kid, split_k=split_k)
    for _ in range(3):
        Y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(_gfx1250_device)
        checked = Y.cpu() if cpu_reference else Y
        assert torch.isfinite(checked).all().item(), context
        torch.testing.assert_close(
            checked.float(), reference, rtol=0.03, atol=0.5, msg=context
        )


def test_gfx1250_co_dir_override_matches_torch(_gfx1250_device, tmp_path):
    kid = max(gfx1250_4wave_co_kernels_list)
    missing_kid = min(gfx1250_4wave_co_kernels_list)
    instance = gfx1250_4wave_co_kernels_list[kid]
    override_root = tmp_path / "co-root"
    profiles = _co_test_profile_dirs(_co_test_root())
    assert profiles, f"no images under {_co_test_root()}"
    for source_dir, relative in profiles:
        override_image_dir = override_root / relative
        override_image_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            source_dir / f"{instance.name}.co",
            override_image_dir / f"{instance.name}.co",
        )

    environment = os.environ.copy()
    environment["OPUS_GEN_CO_DIR"] = str(override_root)
    command = (
        "from op_tests.test_opus_co_integration import "
        "_run_gfx1250_co_override_case; "
        f"_run_gfx1250_co_override_case({kid}, {missing_kid})"
    )
    completed = subprocess.run(
        [sys.executable, "-c", command],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_gfx1250_co_loader_handles_missing_assets(tmp_path, capsys):
    assert _load_co_kernels(tmp_path / "missing.json") == {}

    document = json.loads(Path(CO_KERNELS_JSON).read_text())
    document[GFX1250] = document[GFX1250][:1]
    manifest = tmp_path / "co_kernels_gfx1250.json"
    manifest.write_text(json.dumps(document))

    assert _load_co_kernels(manifest) == {}
    assert "1 pre-compiled (.co) kid(s) dropped" in capsys.readouterr().err
    assert len(_load_co_kernels(manifest, require_image=False)) == 1


@pytest.mark.parametrize("duplicate", ["kid", "name"])
def test_gfx1250_co_loader_rejects_duplicate_identity(tmp_path, duplicate):
    document = json.loads(Path(CO_KERNELS_JSON).read_text())
    first = document[GFX1250][0]
    second = json.loads(json.dumps(first))
    if duplicate == "name":
        second["kid"] += 1
    document[GFX1250] = [first, second]
    manifest = tmp_path / "co_kernels_gfx1250.json"
    manifest.write_text(json.dumps(document))

    expected = "duplicate co kid" if duplicate == "kid" else "same symbol"
    with pytest.raises(AssertionError, match=expected):
        _load_co_kernels(manifest, require_image=False)


def test_gfx1250_tuner_selects_co_without_split_k(monkeypatch):
    from aiter.ops.opus import _arch

    # Candidate selection needs gfx1250's local table, independent of the host.
    monkeypatch.setattr(_arch, "_device_arch_and_cu", lambda _: (GFX1250, 256))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "csrc" / "opus_gemm")
    )
    from opus_gemm_tune import (
        _gfx1250_select_candidates,
        candidate_splitK,
        kid_rejects_shape,
    )

    selected = _gfx1250_select_candidates(64, 128, 4096, 256)
    assert selected & GFX1250_4WAVE_CO_KIDS
    assert selected.isdisjoint(GFX1250_SPLITK_FUSE_KIDS)

    instance = gfx1250_4wave_co_kernels_list[min(GFX1250_4WAVE_CO_KIDS)]
    assert candidate_splitK(64, 128, 4096, 1, 256, instance) == [0]
    assert not kid_rejects_shape(instance, 65, 129, 4097, 256)


@pytest.mark.parametrize(
    "n,supported", [(262016, True), (262144, False), (262272, False)]
)
def test_gfx950_bpreshuffle_workspace_bound(n, supported):
    instance = get_kernel_instance(
        "gfx950", "a8w8_blockscale_bpreshuffle", 7991, cu_num=256
    )
    assert bpreshuffle_workspace_bytes(instance, 1024, n, 512) == 16 * 1024 * n
    assert a8w8_mxscale_bpreshuffle_supports_shape(instance, 1024, n, 512) is supported


@pytest.mark.parametrize(
    "kid,m,k",
    [
        (7997, 16, 768),
        (7997, 16, 896),
        (7997, 16, 1024),
        (7997, 32, 1024),
        (7997, 33, 1024),
        (8279, 32, 1024),
        (8279, 32, 1152),
        (8279, 32, 1536),
        (8279, 32, 1664),
        (8279, 33, 1536),
        (7987, 16, 2048),
        (7987, 16, 2176),
        (7991, 16, 6144),
        (7991, 33, 6144),
    ],
)
def test_gfx950_staged_b_capacity_matches_torch(kid, m, k, _gfx950_device):
    from aiter.ops.shuffle import shuffle_weight

    device = _gfx950_device
    generator = torch.Generator(device=device).manual_seed(kid + m + k)
    x = (torch.randint(0, 2, (m, k), device=device, generator=generator) * 2 - 1).to(
        torch.float32
    ) * 0.125
    w = (torch.randint(0, 2, (128, k), device=device, generator=generator) * 2 - 1).to(
        torch.float32
    ) * 0.25
    a_exp = torch.randint(-1, 2, (m, k // 128), device=device, generator=generator)
    b_exp = torch.randint(-1, 2, (1, k // 128), device=device, generator=generator)
    a_scale = torch.exp2(a_exp.float()).repeat_interleave(128, 1)
    b_scale = (
        torch.exp2(b_exp.float()).repeat_interleave(128, 0).repeat_interleave(128, 1)
    )
    reference = ((x * a_scale) @ (w * b_scale).T).to(torch.bfloat16)
    y = torch.full((m, 128), float("nan"), device=device, dtype=torch.bfloat16)
    actual = opus_gemm(
        x.to(torch.float8_e4m3fn),
        shuffle_weight(w.to(torch.float8_e4m3fn), layout=(16, 16)),
        y,
        family="a8w8_blockscale_bpreshuffle",
        layout="bpreshuffle",
        kid=kid,
        x_scale=(a_exp.T.contiguous() + 127).to(torch.uint8).T,
        w_scale=(b_exp + 127).to(torch.uint8),
    )
    assert actual is y
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


# fp32 elements one step of _exact_mxscale_case holds (1 GiB), so that an operand
# past 2 GiB costs its own bytes rather than several fp32 copies of itself.
_EXACT_CASE_CHUNK = 1 << 28


def _exact_mxscale_case(m, n, k, seed, device):
    """Operands whose GEMM is exact in fp32 (signs times powers of two), each in a
    backing buffer with poison behind it: fp8 A, shuffled B, the column-major 1 x 128
    x_scale bytes, the 128 x 128 w_scale bytes, Y, Y's backing and the reference."""
    from aiter.ops.shuffle import shuffle_weight

    generator = torch.Generator(device=device).manual_seed(seed)
    groups = k // 128
    fp8 = torch.float8_e4m3fn
    m_step = max(1, _EXACT_CASE_CHUNK // max(k, n))  # bounds a @ b.T as well
    n_step = max(128, _EXACT_CASE_CHUNK // k // 128 * 128)

    def signs(out, magnitude, step):
        for at in range(0, out.shape[0], step):
            rows = out[at : at + step]
            bits = torch.randint(
                0, 2, rows.shape, device=device, generator=generator, dtype=torch.int8
            )
            rows.copy_(((bits.float() * 2 - 1) * magnitude).to(fp8))

    def scaled(values, exponents):
        """fp32 values (rows x K) times 2**exponents (rows x groups), per 128 K."""
        rows = values.shape[0]
        scale = torch.exp2(exponents.float())[:, :, None]
        return (values.float().view(rows, groups, 128) * scale).view(rows, k)

    x_backing = torch.empty((m * k + 4096,), device=device, dtype=fp8)
    x_backing[m * k :] = torch.full((4096,), 448.0, device=device).to(fp8)
    x = x_backing[: m * k].view(m, k)
    signs(x, 0.125, m_step)
    w = torch.empty((n, k), device=device, dtype=fp8)
    signs(w, 0.25, n_step)
    a_exp = torch.randint(-1, 2, (m, groups), device=device, generator=generator)
    b_exp = torch.randint(-1, 2, (n // 128, groups), device=device, generator=generator)

    reference = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    for row in range(0, m, m_step):
        a = scaled(x[row : row + m_step], a_exp[row : row + m_step])
        for col in range(0, n, n_step):
            b = scaled(
                w[col : col + n_step],
                b_exp[col // 128 : (col + n_step) // 128].repeat_interleave(128, 0),
            )
            reference[row : row + m_step, col : col + n_step] = (a @ b.T).to(
                torch.bfloat16
            )
            del b
        del a

    scale_backing = torch.full(
        (m * groups + 4096,), 187, device=device, dtype=torch.uint8
    )
    scale_backing[: m * groups] = (a_exp.T.contiguous() + 127).to(torch.uint8).flatten()
    y_backing = torch.full(
        (m * n + 4096,), float("nan"), device=device, dtype=torch.bfloat16
    )
    y_backing[m * n :] = -7.0
    return (
        x,
        shuffle_weight(w, layout=(16, 16)),
        scale_backing[: m * groups],
        (b_exp + 127).to(torch.uint8),
        y_backing[: m * n].view(m, n),
        y_backing,
        reference,
    )


@pytest.mark.parametrize(
    "kid,n,k",
    [
        (0, 256, 384),  # 4wave_pin_agpr CO: an x_scale of three bytes at M = 1
        (0, 256, 2176),  # ... and a second scale panel
        (3, 512, 384),  # 4wave_pin_agpr CO, grouped-M tile order
        (4, 256, 2176),
        (9, 256, 384),  # b_vgpr CO, short-K kernel
        (9, 256, 2176),  # b_vgpr CO, normal kernel
        (2566, 256, 384),  # m_repeat
        (2566, 256, 2048),
        (6979, 128, 768),  # direct_b, 4-row scale vectors
        (6979, 128, 2304),
        (7918, 128, 384),  # direct_b, 16-row scale vectors
        (7918, 128, 1536),
    ],
)
@pytest.mark.parametrize("m", (1, 2, 3, 5, 97, 255, 257, 260))
def test_gfx950_padded_m_kids_match_torch_at_any_m(kid, n, k, m, _gfx950_device):
    """A padded-M pipeline is exact at an M that is not a multiple of its tile, of its
    16-row x_scale vector or of four. The column-major x_scale ends inside a dword
    when M % 4 != 0; poison follows every tensor so that neither a row past M nor a
    byte past the x_scale reaches a valid row, and nothing is written past Y."""
    x, w, x_scale, w_scale, y, y_backing, reference = _exact_mxscale_case(
        m, n, k, kid + m + k, _gfx950_device
    )
    actual = opus_gemm(
        x,
        w,
        y,
        family="a8w8_blockscale_bpreshuffle",
        layout="bpreshuffle",
        kid=kid,
        x_scale=x_scale.view(k // 128, m).T,
        w_scale=w_scale,
    )
    torch.cuda.synchronize(_gfx950_device)
    assert actual is y
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert (y_backing[m * n :] == -7.0).all().item(), "wrote past the last row of Y"


@pytest.mark.parametrize(
    "kid,row_m,n,k,ms",
    [
        # A row's kernel runs every M the padded-M lookup sends it: above the row
        # below, odd, and one off its tile and 16-row boundaries.
        (0, 16384, 256, 384, (8193, 9217, 12287, 16369, 16383)),  # 4wave_pin_agpr
        (3, 16384, 512, 384, (8193, 12289, 16367, 16383)),  # ... grouped-M order
        (9, 16384, 256, 2176, (8193, 8255, 12001, 16383)),  # b_vgpr CO
        (2566, 16384, 256, 2048, (8193, 9215, 16371, 16383)),  # m_repeat
        (3547, 4096, 128, 768, (2049, 3007, 4081, 4095)),  # b_vgpr_overlap
        (6979, 1024, 128, 768, (513, 767, 1009, 1023)),  # direct_b
        (8279, 1024, 128, 384, (513, 801, 1007, 1023)),  # staged_b
    ],
)
def test_gfx950_tuned_row_runs_its_padded_m_range(
    kid, row_m, n, k, ms, _gfx950_device, _mxscale_csv, monkeypatch
):
    """The public GEMM looks an untuned M up at the next tuned M. The row's OPUS
    kernel must then run the real M, exactly, rather than fall back to FlyDSL."""
    from aiter import dtypes
    from aiter.ops import gemm_op_a8w8 as op
    from aiter.ops import opus

    cu_num = torch.cuda.get_device_properties(_gfx950_device).multi_processor_count
    _mxscale_csv((row_m, n, k), kid, cu_num)
    calls = []
    original = opus.opus_gemm

    def capture(*args, **kwargs):
        calls.append(kwargs["kid"])
        return original(*args, **kwargs)

    monkeypatch.setattr(opus, "opus_gemm", capture)
    for m in ms:
        assert op.get_mxscale_bpreshuffle_config(m, n, k, "128x128")["kernelId"] == kid
        x, w, x_scale, w_scale, y, y_backing, reference = _exact_mxscale_case(
            m, n, k, kid + m, _gfx950_device
        )
        calls.clear()
        actual = op.gemm_a8w8_blockscale_bpreshuffle(
            x,
            w,
            x_scale.view(m, k // 128).view(dtypes.fp8_e8m0),
            w_scale.view(dtypes.fp8_e8m0),
            dtype=dtypes.bf16,
            out=y,
        )
        torch.cuda.synchronize(_gfx950_device)
        assert calls == [kid], (m, calls)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0, msg=f"M={m}")
        assert (y_backing[m * n :] == -7.0).all().item(), f"M={m} wrote past Y"


@pytest.mark.parametrize(
    "kid,n,k",
    [
        # Every CO offsets Y per tile, so the row's kernel itself runs.
        (2, 8192, 384),  # 4wave_pin_agpr CO
        (4, 7168, 384),  # ... grouped-M order
        (9, 7168, 384),  # b_vgpr CO
    ],
)
def test_gfx950_m8192_row_runs_y_past_2gib(
    kid, n, k, _gfx950_device, _mxscale_csv, monkeypatch
):
    """With N > 4096 every M above 8192 takes the M = 8192 row. At the first M
    whose bf16 Y passes 2 GiB, an OPUS row still runs its kid, exactly."""
    from aiter import dtypes
    from aiter.ops import gemm_op_a8w8 as op
    from aiter.ops import opus

    cu_num = torch.cuda.get_device_properties(_gfx950_device).multi_processor_count
    _mxscale_csv((8192, n, k), kid, cu_num)
    calls = []
    original = opus.opus_gemm

    def capture(*args, **kwargs):
        calls.append(kwargs["kid"])
        return original(*args, **kwargs)

    monkeypatch.setattr(opus, "opus_gemm", capture)
    m = _INT32_MAX // (2 * n) + 1
    assert op.get_mxscale_bpreshuffle_config(m, n, k, "128x128")["kernelId"] == kid
    x, w, x_scale, w_scale, y, y_backing, reference = _exact_mxscale_case(
        m, n, k, kid + m, _gfx950_device
    )
    actual = op.gemm_a8w8_blockscale_bpreshuffle(
        x,
        w,
        x_scale.view(m, k // 128).view(dtypes.fp8_e8m0),
        w_scale.view(dtypes.fp8_e8m0),
        dtype=dtypes.bf16,
        out=y,
    )
    torch.cuda.synchronize(_gfx950_device)
    assert calls == [kid], calls
    assert torch.equal(actual, reference), f"M={m}"
    assert (y_backing[m * n :] == -7.0).all().item(), f"M={m} wrote past Y"


@pytest.mark.parametrize(
    "kid,n,k",
    [
        (2, 8192, 384),  # 4wave_pin_agpr CO
        (4, 7168, 384),  # ... grouped-M order
        (9, 7168, 384),  # b_vgpr CO
    ],
)
def test_gfx950_forced_kid_runs_odd_m_with_y_past_2gib(kid, n, k, _gfx950_device):
    """OPUS coverage of the M tail and the 64-bit Y tile base together: the kid is
    named to opus_gemm, so no lookup and no other backend can stand in for it. M is
    odd and the first such M whose bf16 Y passes 2 GiB."""
    m = (_INT32_MAX // (2 * n) + 1) | 1
    assert m % 2 and 2 * m * n > _INT32_MAX
    x, w, x_scale, w_scale, y, y_backing, reference = _exact_mxscale_case(
        m, n, k, kid + m, _gfx950_device
    )
    actual = opus_gemm(
        x,
        w,
        y,
        family="a8w8_blockscale_bpreshuffle",
        layout="bpreshuffle",
        kid=kid,
        x_scale=x_scale.view(k // 128, m).T,
        w_scale=w_scale,
    )
    torch.cuda.synchronize(_gfx950_device)
    assert actual is y
    assert torch.equal(actual, reference), f"M={m}"
    assert (y_backing[m * n :] == -7.0).all().item(), f"M={m} wrote past Y"


@pytest.mark.parametrize(
    "kid,row_m,inside,outside,launcher_error",
    [
        # The input contract of a kid, apart from the M tail and the size of Y that
        # every kid runs: N and K on its tile, K within its panels, A (M x K bytes)
        # and B (N x K bytes) each within 2 GiB, M within max_m where the pipeline
        # has one, and a split-K workspace within 4 GiB. `inside` is the last shape on the kid's side of one
        # bound and `outside` the first valid GEMM past it; row_m is the tuned M
        # both look up, or one for each.
        pytest.param(
            0,
            512,
            (257, 512, 384),
            (257, 384, 384),
            "shape is unsupported by this CO",
            id="n_off_tile",  # N % 128 == 0, not a multiple of B_N = 256
        ),
        pytest.param(
            3547,
            512,
            (257, 128, 768),
            (257, 128, 384),
            "shape exceeds this pipeline configuration",
            id="k_off_tile",  # K % 128 == 0, not a multiple of B_K = 256
        ),
        pytest.param(
            0,
            512,
            (257, 256, 16384),
            (257, 256, 16512),
            "CO tensor extent exceeds pipeline limits",
            id="k_past_max_k",
        ),
        pytest.param(
            9,
            8192,
            (131071, 7168, 16384),
            (131072, 7168, 16384),
            "CO tensor extent exceeds pipeline limits",
            id="a_past_2gib",  # M * K = 2^31
        ),
        pytest.param(
            9,
            512,
            (257, 130816, 16384),
            (257, 131328, 16384),
            "CO tensor extent exceeds pipeline limits",
            id="b_past_2gib",  # N * K > 2^31
        ),
        # direct_b sizes its launch for M <= 1024. No tuner emits a row past that,
        # but a padded-M lookup reads whatever row the table has at the next M.
        pytest.param(
            6979,
            (1024, 2048),
            (1023, 128, 768),
            (1025, 128, 768),
            "shape exceeds this pipeline configuration",
            id="m_past_max_m",
        ),
        # A split-K kid reduces through an fp32 workspace of 4 * split_k * M * N
        # bytes, which its reducer addresses in 32 bits. Python refuses this one.
        pytest.param(
            7991,
            1024,
            (1024, 262016, 512),
            (1024, 262144, 512),
            "shape exceeds this pipeline configuration",
            id="splitk_workspace_past_4gib",
        ),
    ],
)
def test_gfx950_tuned_row_past_opus_input_contract_falls_back(
    kid,
    row_m,
    inside,
    outside,
    launcher_error,
    _gfx950_device,
    _mxscale_csv,
    monkeypatch,
):
    """A tuned OPUS row whose kid does not take the call's M, N, K, A or B is declined,
    and the public GEMM runs the FlyDSL BMM instead, exactly. That result is the
    fallback's: it is not OPUS coverage of the shape, which the kid itself refuses
    when it is named. One step back inside the bound, the same row runs its kid."""
    from aiter import dtypes
    from aiter.ops import gemm_op_a8w8 as op
    from aiter.ops import opus
    from aiter.ops.flydsl import batched_gemm_a8w8, mxscale_preshuffle_kernels

    cu_num = torch.cuda.get_device_properties(_gfx950_device).multi_processor_count
    instance = get_kernel_instance(
        GFX950, "a8w8_blockscale_bpreshuffle", kid, cu_num=cu_num
    )
    assert a8w8_mxscale_bpreshuffle_supports_shape(instance, *inside)
    assert not a8w8_mxscale_bpreshuffle_supports_shape(instance, *outside)

    calls = []
    original_opus = opus.opus_gemm
    original_bmm = batched_gemm_a8w8.run_bmm_a8w8_mxfp8
    original_mxpsh = mxscale_preshuffle_kernels.run_gemm_a8w8_mxfp8_gfx950

    def capture_opus(*args, **kwargs):
        calls.append(("opus", kwargs["kid"]))
        return original_opus(*args, **kwargs)

    def capture_bmm(*args, **kwargs):
        calls.append(("bmm", kwargs.get("kernel_name")))
        return original_bmm(*args, **kwargs)

    def capture_mxpsh(*args, **kwargs):
        calls.append(("mxpsh", args[5]))
        return original_mxpsh(*args, **kwargs)

    monkeypatch.setattr(opus, "opus_gemm", capture_opus)
    monkeypatch.setattr(batched_gemm_a8w8, "run_bmm_a8w8_mxfp8", capture_bmm)
    monkeypatch.setattr(
        mxscale_preshuffle_kernels, "run_gemm_a8w8_mxfp8_gfx950", capture_mxpsh
    )

    row_ms = row_m if isinstance(row_m, tuple) else (row_m, row_m)
    cases = ((inside, row_ms[0], ("opus", kid)), (outside, row_ms[1], ("bmm", None)))
    for shape, tuned_m, expected in cases:
        m, n, k = shape
        _mxscale_csv((tuned_m, n, k), kid, cu_num)
        # The lookup still names the OPUS row: declining it is the dispatcher's.
        config = op.get_mxscale_bpreshuffle_config(m, n, k, "128x128")
        assert (config["libtype"], int(config["kernelId"])) == ("opus", kid), shape
        x, w, x_scale, w_scale, y, y_backing, reference = _exact_mxscale_case(
            m, n, k, kid + m + n + k, _gfx950_device
        )
        if shape is outside:
            with pytest.raises((RuntimeError, ValueError), match=launcher_error):
                original_opus(
                    x,
                    w,
                    y,
                    family="a8w8_blockscale_bpreshuffle",
                    layout="bpreshuffle",
                    kid=kid,
                    x_scale=x_scale.view(k // 128, m).T,
                    w_scale=w_scale,
                )
            torch.cuda.synchronize(_gfx950_device)
            assert y.isnan().all().item(), f"{shape}: the refused launch wrote Y"
        calls.clear()
        actual = op.gemm_a8w8_blockscale_bpreshuffle(
            x,
            w,
            x_scale.view(m, k // 128).view(dtypes.fp8_e8m0),
            w_scale.view(dtypes.fp8_e8m0),
            dtype=dtypes.bf16,
            out=y,
        )
        torch.cuda.synchronize(_gfx950_device)
        assert calls == [expected], (shape, calls)
        assert torch.equal(actual, reference), shape
        assert (y_backing[m * n :] == -7.0).all().item(), f"{shape} wrote past Y"
        del x, w, x_scale, w_scale, y, y_backing, reference, actual
        torch.cuda.empty_cache()


def _padded_lookup_m(m, n, tuned):
    """The tuned M the padded-M lookup of gemm_op_common.find_padded_m_row returns."""
    p2 = 1 if m <= 1 else 1 << (m - 1).bit_length()
    if m < 16:
        gl0 = p2
    else:
        step = 16 if m <= 256 else 32 if m <= 1024 else 64 if m <= 4096 else 128
        gl0 = (m + step - 1) // step * step
    gl1 = 8192 if m > 8192 and n > 4096 else p2
    return next((x for x in (m, gl0, gl1) if x in tuned), None)


def _m_steps(instance):
    """The M steps at which a kernel's tiling changes: 16 rows (an x_scale vector),
    a wave's rows, half a tile, the tile, eight tiles (one per XCD) and a
    grouped-M band of tiles."""
    bm = instance.B_M
    steps = {16, bm // instance.T_M, bm // 2, bm, 8 * bm}
    group = re.search(r"_gm(\d+)_", instance.name)
    if group and int(group.group(1)) > 1:
        steps.add(int(group.group(1)) * bm)
    return bm, sorted(steps)


def _table_sweep_ms(tuned_ms, steps, n):
    """M values to try for one (N, K): around every OPUS row (steps maps its M to
    _m_steps of its kernel: B_M and the steps), the ends and the middle of the range a padded-M
    lookup sends to it, each step +-1 and one tile plus each step +-1 (from the
    start of the range and next to both of its ends), small and odd values, Ms
    above the largest tuned one, and the first M whose bf16 Y (M x N) passes
    2 GiB."""
    out = {1, 2, 3, 5, 7, 9, 15, 17, 31, 33}
    prev = 0
    for m in tuned_ms:
        if m in steps:
            span = {m, m - 1, m - 3, m - 15, m - 17, prev + 1, prev + 2, prev + 3}
            span.add(((prev + m) // 2) | 1)
            bm, row_steps = steps[m]
            for step in row_steps:
                span |= {step - 1, step + 1, bm + step - 1, bm + step + 1}
                edge = (m - 1) // step * step
                span |= {edge - 1, edge + 1}
                edge = (prev // step + 1) * step
                span |= {edge - 1, edge + 1}
            out |= {x for x in span if prev < x <= m}
        prev = m
    top = max(tuned_ms)
    out |= {top + 1, top + 129, 2 * top + 1, 8193, 9001, 20001}
    out.add(_INT32_MAX // (2 * n) + 1)
    return sorted(x for x in out if x > 0)


def _size_bound_fallback(instance, m, n, k, row_m):
    """True when the row's kernel rejects M only for a size bound it states -- a
    Y past max_tensor_bytes, an A or B past 2 GiB, an M past max_m -- while it
    accepts the row's own M. Alignment and every other reason to reject stay
    failures."""
    if a8w8_mxscale_bpreshuffle_supports_shape(instance, m, n, k):
        return False
    if m % instance.m_align or not a8w8_mxscale_bpreshuffle_supports_shape(
        instance, row_m, n, k
    ):
        return False
    return (
        2 * m * n > instance.max_tensor_bytes
        or max(m * k, n * k) > _INT32_MAX
        or (instance.max_m is not None and m > instance.max_m)
    )


@pytest.mark.skipif(
    not _TABLE_SWEEP, reason="opt-in: AITER_TEST_OPUS_TABLE_SWEEP=1, after a retune"
)
@pytest.mark.parametrize(
    "n,k",
    list(_shipped_mxscale_rows()) if _TABLE_SWEEP else [(0, 0)],
    ids=lambda value: str(value),
)
def test_gfx950_shipped_table_runs_its_padded_m_range(
    n, k, _gfx950_device, monkeypatch
):
    """test_gfx950_tuned_row_runs_its_padded_m_range over every OPUS row of the
    table the GEMM reads: for each (N, K), Ms around each row go through
    gemm_a8w8_blockscale_bpreshuffle's own lookup. A lookup that lands on an OPUS
    row must run that kid and match the reference bit for bit, with nothing
    written past Y. Its kernel may decline an M only for a size bound it states
    (an M far above the largest tuned one), and then FlyDSL must run it, exactly.

    Opt-in, after a retune of the table:

      AITER_TEST_OPUS_TABLE_SWEEP=1 pytest op_tests/test_opus_co_integration.py \\
          -k shipped_table
    """
    from aiter import dtypes
    from aiter.jit.core import AITER_CONFIGS
    from aiter.ops import gemm_op_a8w8 as op
    from aiter.ops import opus

    AITER_CONFIGS.get_config_file.cache_clear()
    op._load_mxscale_bpreshuffle_tuned.cache_clear()
    op._mxscale_bpreshuffle_tuned_nk.cache_clear()
    op.get_mxscale_bpreshuffle_config.cache_clear()

    cu_num = torch.cuda.get_device_properties(_gfx950_device).multi_processor_count
    rows = [r for r in _shipped_mxscale_rows()[(n, k)] if int(r["cu_num"]) == cu_num]
    tuned_ms = sorted({int(r["M"]) for r in rows})
    opus_rows = {
        int(r["M"]): int(r["kernelId"]) for r in rows if r["libtype"] == "opus"
    }
    if not opus_rows:
        pytest.skip(f"no OPUS row for cu_num={cu_num}")

    def instance(kid):
        return get_kernel_instance(
            GFX950, "a8w8_blockscale_bpreshuffle", kid, cu_num=cu_num
        )

    steps = {m: _m_steps(instance(kid)) for m, kid in opus_rows.items()}
    calls = []
    original = opus.opus_gemm

    def capture(*args, **kwargs):
        calls.append(kwargs["kid"])
        return original(*args, **kwargs)

    monkeypatch.setattr(opus, "opus_gemm", capture)
    fails, reached = [], set()
    for m in _table_sweep_ms(tuned_ms, steps, n):
        config = op.get_mxscale_bpreshuffle_config(m, n, k, "128x128")
        if config is None or config["libtype"] != "opus":
            continue
        if 2 * m * n > 12e9 or m * k > 3e9:
            continue  # beyond what one GPU holds with the fp32 reference
        kid = int(config["kernelId"])
        row_m = _padded_lookup_m(m, n, set(tuned_ms))
        tag = f"M={m} row M={row_m} kid={kid}"
        x, w, x_scale, w_scale, y, y_backing, reference = _exact_mxscale_case(
            m, n, k, n * 31 + k + m, _gfx950_device
        )
        calls.clear()
        try:
            actual = op.gemm_a8w8_blockscale_bpreshuffle(
                x,
                w,
                x_scale.view(m, k // 128).view(dtypes.fp8_e8m0),
                w_scale.view(dtypes.fp8_e8m0),
                dtype=dtypes.bf16,
                out=y,
            )
            torch.cuda.synchronize(_gfx950_device)
        except Exception as error:  # noqa: BLE001 -- report every M, then fail
            fails.append(f"RAISED {tag}: {str(error).splitlines()[0][:160]}")
            continue
        if _size_bound_fallback(instance(kid), m, n, k, row_m):
            if calls:
                fails.append(f"OPUS PAST ITS BOUND {tag}: ran {calls}")
        elif calls != [kid]:
            fails.append(f"NOT OPUS {tag}: ran {calls}")
        if not torch.equal(actual, reference):
            bad = int((actual != reference).sum())
            fails.append(f"MISMATCH {tag}: {bad}/{m * n} elements")
        elif not (y_backing[m * n :] == -7.0).all().item():
            fails.append(f"WROTE PAST Y {tag}")
        elif calls == [kid]:
            # An exact result of the fallback is not a check of the row's kid.
            reached.add(row_m)
        del x, w, x_scale, w_scale, y, y_backing, reference, actual
        torch.cuda.empty_cache()
    missed = sorted(set(opus_rows) - reached)
    if missed:
        fails.append(f"OPUS rows never checked: M={missed}")
    assert not fails, f"N={n} K={k}:\n" + "\n".join(fails)


@pytest.mark.parametrize(
    "kid,m,n,k",
    [
        (7997, 16, 128, 1024),
        (8279, 32, 16384, 1536),
        (7991, 16, 128, 6144),
        (7504, 1024, 1536, 7168),
    ],
)
def test_gfx950_mxscale_tuned_dispatch(kid, m, n, k, _gfx950_device, monkeypatch):
    from aiter import dtypes
    from aiter.ops import gemm_op_a8w8 as gemm
    from aiter.ops.opus import gemm_op_a8w8 as opus_a8w8
    from aiter.ops.shuffle import shuffle_weight

    calls = []
    raw = opus_a8w8._opus_gemm_a8w8_blockscale_bpreshuffle_launch_raw

    def capture(*args):
        calls.append(args[5])
        return raw(*args)

    monkeypatch.setattr(
        gemm,
        "get_mxscale_bpreshuffle_config",
        lambda *args: {"libtype": "opus", "kernelId": kid},
    )
    monkeypatch.setattr(
        opus_a8w8, "_opus_gemm_a8w8_blockscale_bpreshuffle_launch_raw", capture
    )
    device = _gfx950_device
    x = torch.full((m, k), 0.125, device=device).to(torch.float8_e4m3fn)
    w = torch.full((n, k), 0.25, device=device).to(torch.float8_e4m3fn)
    x_scale = torch.full((k // 128, m), 127, device=device, dtype=torch.uint8).T
    w_scale = torch.full((n // 128, k // 128), 127, device=device, dtype=torch.uint8)
    y = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    actual = gemm.gemm_a8w8_blockscale_bpreshuffle(
        x,
        shuffle_weight(w, layout=(16, 16)),
        x_scale.view(dtypes.fp8_e8m0),
        w_scale.view(dtypes.fp8_e8m0),
        out=y,
    )
    assert actual is y
    assert calls == [kid]
    torch.testing.assert_close(actual, torch.full_like(y, k / 32), rtol=0, atol=0)


@pytest.mark.parametrize("n", [262144, 262272])
def test_gfx950_splitk_host_rejects_descriptor_overflow(n, _gfx950_device):
    from aiter.ops.opus.gemm_op_a8w8 import (
        _opus_gemm_a8w8_blockscale_bpreshuffle_launch_raw,
    )

    device = _gfx950_device
    x = torch.empty((1, 1024, 512), device=device, dtype=torch.float8_e4m3fn)
    w = torch.empty((1, n, 512), device=device, dtype=torch.float8_e4m3fn)
    y = torch.empty((1, 1024, n), device=device, dtype=torch.bfloat16)
    x_scale = torch.empty((1024, 4), device=device, dtype=torch.uint8)
    w_scale = torch.empty((n // 128, 4), device=device, dtype=torch.uint8)
    workspace = torch.empty(4, device=device, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="split-K workspace exceeds reducer limits"):
        _opus_gemm_a8w8_blockscale_bpreshuffle_launch_raw(
            x, w, x_scale, w_scale, y, 7991, workspace
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
