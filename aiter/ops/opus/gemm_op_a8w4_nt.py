# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx950 MXFP8 × MXFP4 GEMM with unshuffled weight bytes, K-contiguous (NT)
or N-contiguous (NN)."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path

import torch


class _Args(ct.Structure):
    _fields_ = [
        ("a", ct.c_void_p),
        ("b", ct.c_void_p),
        ("a_scale", ct.c_void_p),
        ("b_scale", ct.c_void_p),
        ("out", ct.c_void_p),
        ("m", ct.c_int32),
        ("n", ct.c_int32),
        ("k", ct.c_int32),
    ]


class _SplitArgs(ct.Structure):
    _fields_ = [
        ("base", _Args),
        ("partials", ct.c_void_p),
    ]


class _StreamKArgs(ct.Structure):
    _fields_ = [
        ("base", _Args),
        ("partials", ct.c_void_p),
        ("flags", ct.c_void_p),
    ]


class _SplitReduceArgs(ct.Structure):
    _fields_ = [
        ("partials", ct.c_void_p),
        ("out", ct.c_void_p),
        ("m", ct.c_int32),
        ("n", ct.c_int32),
        ("splits", ct.c_int32),
    ]


Tile = tuple[int, int] | tuple[int, int, str]

# FP32 split-K partials, one buffer per device and stream so that concurrent
# streams never share one.
_split_workspace: dict[tuple[int, int], torch.Tensor] = {}
# Stream-K partial tiles and flags per device and stream. The flags are zero
# again after every launch, so they are zeroed once when allocated.
_stream_k_workspace: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

# (largest M, tile) for shapes missing from the dispatch tables.
_DEFAULT_TILES: tuple[tuple[int, Tile], ...] = (
    (128, (32, 32, "w118")),
    (512, (64, 64, "w221")),
    (2048, (64, 128, "w221_gm8_x")),
    (8192, (128, 256, "w241_gm8_x")),
    (2**31, (256, 256, "w241_gm4_x")),
)


@lru_cache(maxsize=None)
def _tuned_tiles(path: Path) -> dict[str, list[int | str]]:
    return json.loads(path.read_text()) if path.is_file() else {}


@lru_cache(maxsize=None)
def _manifest_tiles(path: Path, layout: str) -> dict[tuple[int, int, str], int]:
    """Map (block_m, block_n, variant) of one B layout to the workgroup size."""
    tiles = {}
    for entry in json.loads(path.read_text())["gfx950"]:
        if entry.get("layout", "nt") != layout:
            continue
        if entry.get("pipeline") == "decode":
            tiles[(entry["tile"][0], entry["tile"][1], "decode")] = 256
            continue
        wm, wn, wk = entry["waves"]
        variant = f"w{wm}{wn}{wk}"
        if entry.get("group_m", 16) != 16:
            variant += f"_gm{entry['group_m']}"
        if entry.get("xcd_order"):
            variant += "_x"

        if entry.get("pin"):
            variant += "_pin"
        if entry.get("stages", 3) != 3:
            variant += f"_st{entry['stages']}"
        if entry.get("split_k"):
            variant += "_sk"
        if entry.get("stream_k"):
            variant += "_pk"
        tiles[(entry["tile"][0], entry["tile"][1], variant)] = wm * wn * wk * 64
    return tiles


def _effective_splits(requested: int, k: int) -> int:
    """Each split runs ceil(tiles / splits) K tiles; drop splits that would be empty."""
    tiles = k // 128
    splits = max(1, min(requested, tiles))
    per_split = -(-tiles // splits)
    return -(-tiles // per_split)


def _default_splits(k: int) -> int:
    """About 6 K tiles per range, the best fixed rule for decode-sized M."""
    return min(16, max(2, k // 128 // 6))


def _split_partials(device: torch.device, stream: int, floats: int) -> torch.Tensor:
    key = (device.index, stream)
    partials = _split_workspace.get(key)
    if partials is None or partials.numel() < floats:
        partials = torch.empty(floats, dtype=torch.float32, device=device)
        _split_workspace[key] = partials
    return partials


def _default_tile(m: int, n: int, k: int, layout: str) -> Tile:
    """Fallback for shapes outside the measured table, by M regime."""
    # NN decode with a large weight: full-line B rows plus split-K beat the
    # small tiles once the weight dwarfs the fixed reduction cost.
    if layout == "nn" and m <= 64 and n * k >= 2**25:
        return (32, 256, "w141_sk")
    for limit, tile in _DEFAULT_TILES:
        if m <= limit:
            return tile
    return _DEFAULT_TILES[-1][1]


def _stream_k_buffers(device: torch.device, stream: int, floats: int, workgroups: int):
    key = (device.index, stream)
    partials, flags = _stream_k_workspace.get(key, (None, None))
    if partials is None or partials.numel() < floats:
        partials = torch.empty(floats, dtype=torch.float32, device=device)
    if flags is None or flags.numel() < workgroups:
        flags = torch.zeros(workgroups, dtype=torch.int32, device=device)
    _stream_k_workspace[key] = (partials, flags)
    return partials, flags


@lru_cache(maxsize=None)
def _cu_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _resolve_kernel(
    root: Path, tile: Tile | None, m: int, n: int, k: int, layout: str = "nt",
    splits: int | None = None,
) -> tuple[Path, str, int, int, int, int]:
    """Return the code object, symbol, tile, workgroup size and split count (0: no split-K)."""
    directory = root / "gfx950/a8w4_nt"
    tiles = _manifest_tiles(root / "co_kernels_gfx950_a8w4_nt.json", layout)
    if tile is None:
        selected = _tuned_tiles(directory / f"dispatch_{layout}.json").get(f"{m},{n},{k}")
        if selected is not None and len(selected) == 4:
            if splits is None:
                splits = selected[3]
            selected = selected[:3]
        tile = _default_tile(m, n, k, layout) if selected is None else tuple(selected)
    if isinstance(tile, tuple) and len(tile) == 2:
        tile = next((key for key in tiles if key[:2] == tuple(tile)), tile)
    if not isinstance(tile, tuple) or len(tile) != 3 or tuple(tile) not in tiles:
        raise ValueError(
            f"{layout.upper()} tile {tile!r} is not registered in co_kernels_gfx950_a8w4_nt.json"
        )
    bm, bn, variant = int(tile[0]), int(tile[1]), str(tile[2])
    if not variant.endswith("_sk"):
        if splits not in (None, 1):
            raise ValueError(f"tile {tile!r} has no split-K kernel")
        splits = 0
    else:
        splits = _effective_splits(splits or _default_splits(k), k)
    symbol = f"opus_gemm_gfx950_fp8_fp4_{layout}_{bm}x{bn}x128_{variant}"
    return directory / f"{symbol}.co", symbol, bm, bn, tiles[(bm, bn, variant)], splits


def pack_fp8_fp4_gemm_nt_scales(scales: torch.Tensor) -> torch.Tensor:
    """Pack row-major E8M0 bytes ``[rows, K/32]`` into int32 ``[K/128, ceil(rows/64), 64]``."""
    e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    if scales.ndim != 2 or scales.dtype not in (torch.uint8, e8m0):
        raise ValueError("scales must be a 2D tensor of E8M0 bytes")
    rows, k_groups = scales.shape
    if k_groups == 0 or k_groups % 4:
        raise ValueError("the scale tensor must contain four E8M0 values per K tile")
    rows_padded = (rows + 63) // 64 * 64
    raw = scales.contiguous().view(torch.uint8)
    if rows != rows_padded:
        raw = torch.nn.functional.pad(raw, (0, 0, 0, rows_padded - rows), value=127)
    return (
        raw.reshape(rows_padded // 64, 4, 16, k_groups // 4, 4)
        .permute(3, 0, 4, 2, 1)
        .reshape(k_groups // 4, rows_padded // 64, 64, 4)
        .contiguous()
        .view(torch.int32)
        .squeeze(-1)
    )


def fp8_fp4_gemm_nt(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor | None = None,
    *,
    tile: Tile | None = None,
    splits: int | None = None,
) -> torch.Tensor:
    """Compute BF16 ``A @ B.T`` with E8M0 scales per group of 32 K elements.

    Pass ``(data, packed_scales)`` for each operand. A is E4M3FN ``[M, K]``;
    B is row-major E2M1 ``[N, K/2]`` with the even K position in the low nibble.
    Both byte payloads and optional output must be contiguous. Use
    ``pack_fp8_fp4_gemm_nt_scales`` for row-major scale input. K must be a
    positive multiple of 128, N a multiple of 16, and M may have a tail.

    Every tile runs the same pipeline, except ``(16, 32, "decode")`` for tiny
    decode GEMMs. Omit ``tile`` to use the measured shape table, or pass a
    registered ``(block_m, block_n, variant)`` such as ``(32, 32, "w114")``,
    where ``wMNK`` is the wave grid along M, N and the in-workgroup K split.
    ``(block_m, block_n)`` picks the first registered variant of that tile.

    Variants ending in ``_sk`` also split K over ``splits`` workgroups per
    output tile. They write FP32 partials to a cached per-stream workspace
    and a second kernel adds them in split order, so results are
    reproducible. With ``tile`` omitted the shape table supplies the split count.
    Variants ending in ``_pk`` run stream-K: one resident workgroup per CU
    takes an equal share of all (tile, K tile) iterations, and partial tiles
    are added in K order inside the kernel, also reproducibly.
    """
    return _fp8_fp4_gemm(a, b, out, tile, "nt", splits)


def fp8_fp4_gemm_nn(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor | None = None,
    *,
    tile: Tile | None = None,
    splits: int | None = None,
) -> torch.Tensor:
    """Compute BF16 ``A @ B`` with E8M0 scales per group of 32 K elements.

    The NN form of ``fp8_fp4_gemm_nt`` for a weight stored ``[K, N]``, e.g.
    the data gradient of a layer whose forward pass is the NT GEMM. B is
    row-major E2M1 ``[K, N/2]`` with the even N position in the low nibble.
    Its scales are still per 32 K of each column n: pack the row-major
    ``[N, K/32]`` E8M0 bytes with ``pack_fp8_fp4_gemm_nt_scales``. K must be a
    positive multiple of 128, N a multiple of 32, and M may have a tail.
    Tiles are the NT pipeline tiles without ``"decode"``; ``splits`` works
    as in ``fp8_fp4_gemm_nt``.
    """
    return _fp8_fp4_gemm(a, b, out, tile, "nn", splits)


def _fp8_fp4_gemm(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor | None,
    tile: Tile | None,
    layout: str,
    splits: int | None,
) -> torch.Tensor:
    x, x_scale = a
    w, w_scale = b
    fp4x2 = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
    if x.ndim != 2 or x.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError("A must be [M, K] E4M3FN or its uint8 payload")
    m, k = x.shape
    if layout == "nt":
        if w.ndim != 2 or w.dtype not in (fp4x2, torch.uint8):
            raise ValueError("B must be [N, K/2] packed E2M1")
        n, packed_k = w.shape
        if k == 0 or k % 128 or packed_k * 2 != k or n % 16:
            raise ValueError("expected K > 0, K % 128 == 0, N % 16 == 0, and B width K/2")
    else:
        if w.ndim != 2 or w.dtype not in (fp4x2, torch.uint8):
            raise ValueError("B must be [K, N/2] packed E2M1")
        b_k, packed_n = w.shape
        n = packed_n * 2
        if k == 0 or k % 128 or b_k != k or n % 32:
            raise ValueError("expected K > 0, K % 128 == 0, B of K rows, and N % 32 == 0")
    if max(m, n, k) > 2**31 - 1:
        raise ValueError("matrix exceeds the gfx950 index range")

    root = os.environ.get("OPUS_GEN_CO_DIR")
    if not root:
        from ...jit.core import OPUS_GEN_CO_DIR

        root = OPUS_GEN_CO_DIR
    path, symbol, tile_m, tile_n, block_size, splits = _resolve_kernel(
        Path(root), tile, m, n, k, layout, splits
    )
    # Each DMA descriptor is rebased per tile. Its offsets are signed 32-bit.
    b_extent = tile_n * (k // 2) if layout == "nt" else k * (n // 2)
    if max(tile_m * k, b_extent) >= 2**31:
        raise ValueError("matrix exceeds the gfx950 tile address range")

    for rows, scale in ((m, x_scale), (n, w_scale)):
        if scale.dtype != torch.int32 or scale.shape != (
            k // 128,
            (rows + 63) // 64,
            64,
        ):
            raise ValueError("expected int32 packed scales [K/128, ceil(rows/64), 64]")
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    elif out.shape != (m, n) or out.dtype != torch.bfloat16:
        raise ValueError("out must be BF16 [M, N]")
    if not all(
        t.is_contiguous() and t.device == x.device
        for t in (x, w, x_scale, w_scale, out)
    ):
        raise ValueError("inputs, scales and output must be contiguous and on one device")

    from ..asm.asm_utils import (
        current_raw_stream,
        device_guard,
        get_function,
        get_gfx_from_device,
        launch_co,
    )

    if (
        x.device.type != "cuda"
        or not torch.version.hip
        or get_gfx_from_device(x.device) != "gfx950"
    ):
        raise NotImplementedError(f"fp8_fp4_gemm_{layout} requires gfx950")
    if not m or not n:
        return out
    if x.data_ptr() % 16 or w.data_ptr() % 16:
        raise ValueError("A and B require 16-byte-aligned base addresses")

    args = _Args(
        x.data_ptr(),
        w.data_ptr(),
        x_scale.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        m,
        n,
        k,
    )
    with device_guard(x.device.index):
        function = get_function(str(path), symbol, x.device.index)
        stream = current_raw_stream(x.device.index)
        grid_x, grid_y = (n + tile_n - 1) // tile_n, (m + tile_m - 1) // tile_m
        if splits > 1:
            partials = _split_partials(x.device, stream, splits * m * n)
            split_args = _SplitArgs(args, partials.data_ptr())
            launch_co(function, (grid_x, grid_y, splits), (block_size, 1, 1), split_args, stream)
            reduce = get_function(str(path), f"{symbol}_reduce", x.device.index)
            reduce_args = _SplitReduceArgs(partials.data_ptr(), out.data_ptr(), m, n, splits)
            launch_co(reduce, (-(-m * n // 4 // 256), 1, 1), (256, 1, 1), reduce_args, stream)
        elif splits == 1:
            launch_co(function, (grid_x, grid_y, 1), (block_size, 1, 1), _SplitArgs(args, None), stream)
        elif symbol.endswith("_pk"):
            # One resident workgroup per CU at most; never more than there is work.
            workgroups = min(_cu_count(x.device.index), grid_x * grid_y * (k // 128))
            partials, flags = _stream_k_buffers(x.device, stream, workgroups * tile_m * tile_n, workgroups)
            stream_args = _StreamKArgs(args, partials.data_ptr(), flags.data_ptr())
            launch_co(function, (workgroups, 1, 1), (block_size, 1, 1), stream_args, stream)
        else:
            launch_co(function, (grid_x, grid_y, 1), (block_size, 1, 1), args, stream)
    return out
