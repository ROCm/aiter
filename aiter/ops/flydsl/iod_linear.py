# SPDX-License-Identifier: MIT
"""Single-allocation gfx1250 MXFP8 linear weights for static inference.

Reserve alignment and padding before loading the raw checkpoint. Pack once
after loading, before graph capture. Packed weights must not be relocated,
reloaded, serialized as raw tensors or consumed by a non-IOD GEMM.
"""

import os

import torch

from .iod_gemm import (
    BATCH_LAYOUTS,
    BLOCK_LAYOUTS,
    GRAN,
    LAYOUT_KIND,
    PlacedWeight,
    layout_indices,
    storage_size,
)
from .kernels.iod.storage import reserve


def _layout(shape):
    if len(shape) == 3:
        return BATCH_LAYOUTS.get(tuple(shape))
    return BLOCK_LAYOUTS.get(tuple(shape))


def allocate_weight(shape, dtype, device=None):
    """Return a raw checkpoint destination, or None for the normal loader."""
    if (
        os.getenv("AITER_FLYDSL_IOD_PLACE", "0") != "1"
        or dtype != torch.float8_e4m3fn
        or _layout(shape) is None
    ):
        return None
    device = torch.empty(0, device=device).device
    if device.type != "cuda" or not getattr(
        torch.cuda.get_device_properties(device), "gcnArchName", ""
    ).startswith("gfx1250"):
        return None
    n, k = shape[-2:]
    rows = n if len(shape) == 2 else shape[0] * n
    size = storage_size(rows, k, _layout(shape)[1])
    buf = reserve(size, device)
    if buf is None:
        return None
    return buf[: rows * k].view(dtype).view(shape)


def _swaps(index, count):
    # Complete the injection with padding slots. A cycle rotates by one
    # to the right when we reverse the cycle and then reverse its tail.
    perm = index.tolist()
    perm.extend(sorted(set(range(count)).difference(perm)))
    if len(perm) != count:
        raise ValueError("invalid IOD permutation")
    passes = ([], [])
    for start in range(count):
        cycle = []
        i = start
        while perm[i] != -1:
            cycle.append(i)
            perm[i], i = -1, perm[i]
        for pairs, part in zip(passes, (cycle, cycle[1:])):
            for j in range(len(part) // 2):
                pairs.extend((part[j], part[-1 - j]))
    return passes


def _pack_in_place(storage, shape, unit, index):
    n, k = shape
    width = GRAN // unit
    granules = storage.view(-1, GRAN)
    passes = _swaps(index, len(granules))
    # Fuse the 16x16 preshuffle and panel transpose into a <=1 MiB slab.
    raw = storage[: n * k].view(-1, width, k)
    chunk = max(1, (1 << 20) // (width * k))
    for slab in raw.split(chunk):
        panels = slab.view(-1, width // 16, 16, k // unit, unit // 16, 16)
        slab.copy_(panels.permute(0, 3, 1, 4, 2, 5).contiguous().view_as(slab))
    # Within a pass every pair is disjoint. Gather both ends before overwriting.
    for pairs in passes:
        if pairs:
            ids = torch.tensor(pairs, device=storage.device, dtype=torch.long)
            for dst in ids.split(64):
                src = dst.view(-1, 2).flip(1).flatten()
                granules.index_copy_(0, dst, granules.index_select(0, src))


@torch.no_grad()
def pack_weight_(weight):
    """Consume raw B in its reserved storage. Return integers only, never a copy."""
    shape = tuple(weight.shape)
    unit, stripe = _layout(shape)
    batch = shape[0] if weight.ndim == 3 else 1
    n, k = shape[-2:]
    size = storage_size(batch * n, k, stripe)
    backing = weight.untyped_storage()
    first_page = getattr(backing, "_iod_first_page", None)
    if (
        not weight.is_cuda
        or weight.requires_grad
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or first_page is None
        or backing.nbytes() != size
        or weight.storage_offset() != 0
    ):
        raise ValueError("IOD requires the original inference-only allocation")
    with torch.cuda.device(weight.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("pack IOD weights before graph capture")
        storage = weight.view(torch.uint8).as_strided((size,), (1,))
        storage[weight.numel() :].zero_()
        low, high, index = layout_indices(
            (n, k), unit, stripe, first_page=first_page, batch=batch
        )
        _pack_in_place(storage, (batch * n, k), unit, index)
    return weight.data_ptr(), low, high


@torch.library.custom_op("aiter::iod_linear_32x32", mutates_args=())
def iod_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    xs: torch.Tensor,
    ws: torch.Tensor,
    address: int,
    low: int,
    high: int,
) -> torch.Tensor:
    from .batched_gemm_a8w8_gfx1250 import run_bmm_a8w8_mxfp8_32_gfx1250

    if weight.data_ptr() != address:
        raise RuntimeError("IOD weight moved after packing; reload before inference")
    batch = weight.shape[0] if weight.ndim == 3 else 1
    n, k = weight.shape[-2:]
    unit, stripe = _layout(weight.shape)
    kind = LAYOUT_KIND[n, k] if batch == 1 else "v1"
    size = storage_size(batch * n, k, stripe)
    storage = weight.view(torch.uint8).as_strided((size,), (1,))
    placed = PlacedWeight(
        storage,
        (n, k),
        low,
        unit,
        high,
        stripe=stripe,
        k4=kind == "k4",
        rotate=kind == "rotate",
        batch=batch,
    )
    if batch > 1:
        out = x.new_empty((x.shape[0], batch, n), dtype=torch.bfloat16)
        run_bmm_a8w8_mxfp8_32_gfx1250(x, placed, xs, ws, out, None, True)
        return out
    out = x.new_empty((x.shape[0], n), dtype=torch.bfloat16)
    if x.shape[0]:
        run_bmm_a8w8_mxfp8_32_gfx1250(
            x[:, None], placed, xs[:, None], ws[None], out[:, None], None, True
        )
    return out


@iod_linear.register_fake
def _fake(x, weight, xs, ws, address, low, high):
    return x.new_empty((x.shape[0], *weight.shape[:-1]), dtype=torch.bfloat16)
