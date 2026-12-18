# SPDX-License-Identifier: MIT
"""Single-allocation gfx1250 MXFP8 linear weights for static inference.

Reserve alignment and padding before loading the raw checkpoint. Pack once
after loading, before graph capture. Packed weights must not be relocated,
reloaded, serialized as raw tensors or consumed by a non-IOD GEMM.
"""

import os

import torch

from .iod_gemm import (
    BLOCK_LAYOUTS,
    GRAN,
    LAYOUT_KIND,
    PAGE,
    PlacedWeight,
    probe_layout,
    storage_size,
)


def allocate_weight(shape, dtype, device=None):
    """Return a raw checkpoint destination, or None for the normal loader."""
    if (
        os.getenv("AITER_FLYDSL_IOD_PLACE", "0") != "1"
        or dtype != torch.float8_e4m3fn
        or tuple(shape) not in BLOCK_LAYOUTS
    ):
        return None
    device = torch.empty(0, device=device).device
    if device.type != "cuda" or not getattr(
        torch.cuda.get_device_properties(device), "gcnArchName", ""
    ).startswith("gfx1250"):
        return None
    n, k = shape
    size = storage_size(n, k, BLOCK_LAYOUTS[n, k][1])
    buf = torch.empty(size + PAGE, device=device, dtype=torch.uint8)
    offset = -buf.data_ptr() % PAGE
    return buf[offset : offset + n * k].view(dtype).view(n, k)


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
    unit, stripe = BLOCK_LAYOUTS[shape]
    size = storage_size(*shape, stripe)
    if (
        not weight.is_cuda
        or weight.requires_grad
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or weight.data_ptr() % PAGE
        or weight.untyped_storage().nbytes() != size + PAGE
        or weight.storage_offset() >= PAGE
    ):
        raise ValueError("IOD requires the original inference-only allocation")
    with torch.cuda.device(weight.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("pack IOD weights before graph capture")
        storage = weight.view(torch.uint8).as_strided((size,), (1,))
        storage[weight.numel() :].zero_()
        low, high, index = probe_layout(storage, shape, unit, stripe)
        _pack_in_place(storage, shape, unit, index)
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
    n, k = weight.shape
    unit, stripe = BLOCK_LAYOUTS[n, k]
    storage = weight.view(torch.uint8).as_strided((storage_size(n, k, stripe),), (1,))
    placed = PlacedWeight(
        storage,
        (n, k),
        low,
        unit,
        high,
        stripe=stripe,
        k4=LAYOUT_KIND[n, k] == "k4",
        rotate=LAYOUT_KIND[n, k] == "rotate",
    )
    out = x.new_empty((x.shape[0], n), dtype=torch.bfloat16)
    if x.shape[0]:
        run_bmm_a8w8_mxfp8_32_gfx1250(
            x[:, None], placed, xs[:, None], ws[None], out[:, None], None, True
        )
    return out


@iod_linear.register_fake
def _fake(x, weight, xs, ws, address, low, high):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)
