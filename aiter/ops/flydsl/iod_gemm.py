# SPDX-License-Identifier: MIT
"""Single-copy MXFP8 32x32 B placement for gfx1250 SPX + NPS1.

Use place() on preshuffled weights for benchmarks or iod_linear for in-place
checkpoint loading. Pack before graph capture without GPU probes. All M values share
one physical layout per (N,K); only launch parameters change with M.
"""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .kernels.iod.storage import PAGE, reserve

GRAN = 16384
PITCH = 256 << 10


def check_layout(nk, version, unit, stripe):
    if version == "v1" and unit in (128, 256):
        return
    if (
        nk == (1792, 5120)
        and stripe in (256, 512)
        and version == "v1"
        and unit in (512, 1024)
    ):
        return
    if version in ("k4", "rotate") and unit == 256:
        if nk == (1792, 5120) and stripe in (256, 512):
            return
        if nk == (5120, 8192) and stripe in (256, 512, 1024, 1280, 2560):
            return
    raise ValueError(f"unsupported IOD layout {version}, {unit}, {stripe} for {nk}")


def _profiles():
    root = Path(__file__).resolve().parents[2] / "configs"
    layouts, profiles, kinds = {}, {}, {}
    for kind in ("layouts", "profiles"):
        with (root / f"gfx1250_mxfp8_32x32_iod_{kind}.csv").open() as f:
            for row in csv.DictReader(f):
                nk = int(row["N"]), int(row["K"])
                version = row["iod_layout"]
                if kind == "layouts":
                    if nk in layouts:
                        raise ValueError(f"duplicate IOD layout for {nk}")
                    layouts[nk] = int(row["iod_unit_k"]), int(row["iod_stripe"])
                    kinds[nk] = version
                    check_layout(nk, version, *layouts[nk])
                else:
                    key = (int(row["M"]), *nk)
                    if kinds.get(nk) != version or key in profiles:
                        raise ValueError(f"invalid IOD profile for {key}")
                    profiles[key] = (
                        row["kernelName"],
                        int(row["iod_order"]),
                        int(row["iod_fast"]),
                    )
    return layouts, profiles, kinds


BLOCK_LAYOUTS, _BLOCK_PROFILES, LAYOUT_KIND = _profiles()
# wo_a: each batch spans two whole stripes. Pack all eight matrices together.
BATCH_LAYOUTS = {(8, 1024, 4096): (128, 512)}


@dataclass(frozen=True)
class PlacedWeight:
    storage: torch.Tensor
    shape: tuple
    phases: int
    unit: int = 0
    high: int = 0
    fast: int = 0
    stripe: int = 0
    order: int = 0
    k4: bool = False
    rotate: bool = False
    batch: int = 1

    def matches_layout(self):
        if self.batch != 1:
            return (
                BATCH_LAYOUTS.get((self.batch, *self.shape)) == (self.unit, self.stripe)
                and not self.k4
                and not self.rotate
            )
        return (
            BLOCK_LAYOUTS.get(self.shape) == (self.unit, self.stripe)
            and self.k4 == (LAYOUT_KIND[self.shape] == "k4")
            and self.rotate == (LAYOUT_KIND[self.shape] == "rotate")
        )


def block_profile(m, weight):
    """Untuned M uses a nonpersistent grid with no divisibility constraint."""
    n, k = weight.shape
    if m <= 0 or not weight.matches_layout():
        raise ValueError("incompatible IOD weight or M")
    if weight.batch > 1:
        # Match the DSv4.1 batched production tiles; use a single M cluster
        # lane for other lengths so the final M tile can be partial.
        tm, nb, cm = {512: (128, 4, 4), 576: (192, 3, 3)}.get(m, (128, 4, 1))
        return (
            f"flydsl_mxfp8_32_bpreshuffle_compute_wmma_t{tm}x128x128_mw2_nw2_nb{nb}_sk1_cm{cm}_cn4",
            weight,
        )
    profile = _BLOCK_PROFILES.get((m, n, k))
    if profile is not None:
        name, order, fast = profile
    elif (
        m > 32
        and weight.unit == 256
        and LAYOUT_KIND[n, k] == "v1"
        and (n, k, weight.stripe) in ((5120, 8192, 512), (1792, 5120, 256))
    ):
        # A 16-row decode tile reloads B for every 16 tokens. Grow the M
        # tile instead, without borrowing a tuned row's split-K or M run.
        # Keep cm=1 and order=1 so a partial last tile needs no padding.
        order, fast = 1, 1
        if m <= 96:
            name = "flydsl_bmm_mxfp8_32_wmma_t32x64x1024_mw2_nw2_nb3_sk1_cm1_cn1"
        elif k == 8192 and m > 192:
            # wo_b: each cluster reads a single 512-column IOD stripe.
            if m <= 768:
                name = "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm1_cn4"
            else:
                name = "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x256x128_mw2_nw2_nb3_sk1_cm1_cn2"
            fast = 0
        elif m <= 576:
            name = "flydsl_bmm_mxfp8_32_wmma_t64x64x512_mw2_nw2_nb4_sk1_cm1_cn1"
        elif m <= 1024:
            name = "flydsl_bmm_mxfp8_32_wmma_t64x128x512_mw1_nw4_nb3_sk1_cm1_cn1"
        else:
            name = "flydsl_bmm_mxfp8_32_wmma_t128x128x256_mw2_nw2_nb4_sk1_cm1_cn1"
            fast = 2
    elif weight.unit == 256 and k < 4096:
        # The decode tile below needs four complete 1024-K stages.
        name = "flydsl_bmm_mxfp8_32_wmma_t64x128x256_mw2_nw2_nb3_sk1_cm1_cn1"
        order, fast = 1, 2
    elif weight.unit >= 256:
        name = "flydsl_bmm_mxfp8_32_wmma_t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1"
        order, fast = 1, 1
    elif (n, k) in ((32768, 1280), (25600, 6144)) and 32 < m < 256:
        if m <= 96:
            name = "flydsl_bmm_mxfp8_32_wmma_t96x128x128_mw2_nw2_nb4_sk1_cm1_cn1"
            order, fast = 1, 4 if k == 1280 else 0
        else:
            name = "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x256x128_mw2_nw2_nb4_sk1_cm1_cn1"
            order, fast = 1, 1
    elif m < 256:
        name = "flydsl_bmm_mxfp8_32_wmma_t16x128x128_mw1_nw4_nb3_sk1_cm1_cn1"
        order, fast = 1, 0
    elif (n, k) == (8192, 1280):
        name = "flydsl_bmm_mxfp8_32_wmma_t64x256x128_mw1_nw4_nb4_sk1_cm1_cn1"
        order, fast = 1, 2
    else:
        name = "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2"
        order, fast = 1, 3 if k == 1280 else 1
    return name, replace(weight, order=order, fast=fast)


def transpose_k4(q):
    """Transpose four 64-N lanes and four K panels inside each 1 MiB.

    The page index and both IOD hash bits (2 and 5) stay unchanged.
    """
    return (q & ~27) | ((q & 3) << 3) | ((q >> 3) & 3)


def extra_q(col, k, unit, stripe):
    local = col // (2 * stripe) * stripe + col % stripe
    group = 128 if unit == 1024 else (512 if unit == 256 else 256)
    return local // group * (group * k // GRAN) + local % group // (GRAN // unit)


def storage_size(n, k, stripe):
    slab = max(1024, 2 * stripe)
    return (((n + slab - 1) // slab) * slab * k + PAGE - 1) // PAGE * PAGE


def layout_indices(shape, unit, stripe, *, first_page=0, batch=1):
    """Return the existing reader ABI (signed low mask, high mask, panel slots).

    At a 128 MiB physical origin the page contribution to the IOD hash is
    a23 ^ a26 ^ 1. Add the slab offset *before* extracting those address bits.
    """
    n, k = shape
    if batch != 1:
        if BATCH_LAYOUTS.get((batch, n, k)) != (unit, stripe):
            raise ValueError("unsupported batched IOD layout")
        n *= batch
    kind = LAYOUT_KIND[shape] if batch == 1 else "v1"
    size = storage_size(n, k, stripe)
    pages = range(first_page, first_page + size // PAGE)
    phases = [((p >> 2) ^ (p >> 5) ^ 1) & 1 for p in pages]
    mask = sum(int(bit) << i for i, bit in enumerate(phases))
    high = mask >> 64
    mask = (mask + (1 << 63)) % (1 << 64) - (1 << 63)
    with torch.device("cpu"):
        width = GRAN // unit
        col = torch.arange(n // width)[:, None] * width
        q = extra_q(col, k, unit, stripe) + torch.arange(k // unit) * (
            8 if unit >= 256 else 2
        )
        # In rotate mode anchor the first K slice to its predicted domain.
        # Paired stripes stay opposite but can swap domains together over K.
        home = q[:, :1] if kind == "rotate" else q
        half = (
            (col // stripe)
            ^ (home >> 2)
            ^ (home >> 5)
            ^ torch.as_tensor(phases)[home >> 6]
        ) & 1
        if kind == "k4":
            q = transpose_k4(q)
        idx = (2 * q + half).flatten()
    if idx.unique().numel() != idx.numel() or idx.max() >= size // GRAN:
        raise ValueError("invalid IOD placement")
    return mask, high, idx


def place(shuffled, unit=None, *, stripe=0, page_offset=0):
    """Pack once before graph capture, after the standard (16,16) shuffle."""
    shape = tuple(shuffled.shape)
    layout = BLOCK_LAYOUTS.get(shape)
    if layout is None or unit not in (None, layout[0]) or stripe not in (0, layout[1]):
        raise ValueError(f"expected fixed (unit, stripe)={layout} for IOD B {shape}")
    unit, stripe = layout
    if (
        not shuffled.is_cuda
        or not shuffled.is_contiguous()
        or shuffled.element_size() != 1
    ):
        raise ValueError("expected a contiguous DSv4 FP8 matrix on gfx1250")
    n, k = shuffled.shape
    size = storage_size(n, k, stripe)
    device = shuffled.device
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("pack B before graph capture")
        if not torch.cuda.get_device_properties(device).gcnArchName.startswith(
            "gfx1250"
        ):
            raise ValueError("requires gfx1250")
        if not 0 <= page_offset <= 16:
            raise ValueError("page_offset must be between 0 and 16")
        storage = reserve(size, device, page_offset=page_offset)
        if storage is None:
            raise RuntimeError(
                "IOD needs contiguous storage on SPX/NPS1, HIP >= 7.17.26405"
            )
        storage.zero_()
        mask, high, idx = layout_indices(
            shape, unit, stripe, first_page=storage.untyped_storage()._iod_first_page
        )
        width = GRAN // unit
        idx = idx.to(device)
        panels = shuffled.view(torch.uint8).view(
            n // width, width // 16, k // unit, unit * 16
        )
        storage.view(-1, GRAN)[idx] = panels.transpose(1, 2).reshape(-1, GRAN)
        return PlacedWeight(
            storage,
            (n, k),
            mask,
            unit,
            high,
            stripe=stripe,
            k4=LAYOUT_KIND[shape] == "k4",
            rotate=LAYOUT_KIND[shape] == "rotate",
        )


def coords(cid, count, width, group, rotation, select, run=1):
    """Permute complete octets of clusters, keeping the unpaired slab intact."""
    paired = width // (2 * group) * (2 * group)
    end = count * paired
    # Group the last (odd) slab after all full slabs in the flattened grid.
    phase = (cid + rotation) & 7
    if width == 28 and group == 4 and run > 1 and count % 2 == 0:
        # Keep one B column per stripe on each XCD across all M rows.
        # In the unpaired stripe the two domains share a column, not a row.
        octet = cid >> 3
        block = octet // run
        row = select(
            cid < end,
            (block // 3) * run + octet % run,
            (octet - count * 3) * 2 + (phase >> 2),
        )
        col = select(cid < end, (block % 3) * 8 + phase, 24 + (phase & 3))
        return row, col
    rank = (cid & -8) + ((phase & 3) << 1) + (phase >> 2)
    if paired % 8:
        rank = select(cid < (end & -8), rank, cid)
    if run > 1:
        # Visit `run` M clusters before moving on to the next pair of B tiles.
        row = rank // (paired * run) * run + ((rank >> 1) % run)
        col = rank // (run * 2) % (paired // 2) * 2 + (rank & 1)
    else:
        row = rank // paired
        col = rank % paired
    col = col // (2 * group) * (2 * group) + ((col >> 1) % group) + (col & 1) * group
    if width != paired:
        tail = width - paired
        row = select(cid < end, row, (cid - end) // tail)
        col = select(cid < end, col, paired + (cid - end) % tail)
    return row, col


def tail_first_col(cid, rotation, select):
    """Launch the unpaired columns first, then six domain-aligned octets."""
    col = select(cid < 2, 48 + cid, ((cid - 2) & -8) + ((cid + rotation) & 7))
    # Swap adjacent columns in the second domain to stagger the two B reads.
    return col ^ ((col >> 2) & 1)


def remap(
    x,
    y,
    z,
    cm,
    cn,
    ck,
    tn,
    ny,
    xcd=0,
    m_first=False,
    stripe=1024,
    rows=0,
    run=1,
    tail_first=False,
    flatten_m=False,
):
    import flydsl.expr as fx

    from .kernels.iod.device import launch_rotation

    nx = fx.Int32(fx.grid_dim.x) // cm
    nz = fx.Int32(fx.grid_dim.z) // ck
    cid = (fx.Int32(z) // ck * ny + fx.Int32(y) // cn) * nx + fx.Int32(x) // cm
    rot = launch_rotation()
    if tail_first:
        assert flatten_m and ny == 50 and stripe == 4 * tn * cn
        col = tail_first_col(fx.Int32(y) // cn, rot, lambda c, a, b: c.select(a, b))
        return x, col * cn + fx.Int32(y) % cn, z
    if flatten_m or rows:
        # The compute GEMM splits its M tiles exactly across grid.x and
        # grid.z. BMM uses z for batches; its fixed row panels stay explicit.
        rows = nx * nz if flatten_m else rows
        row, col = coords(
            cid, rows, ny, stripe // (tn * cn), rot, lambda c, a, b: c.select(a, b), run
        )
        # Flatten the grid's M chunks; split-K and batch are both one.
        return row * cm + fx.Int32(x) % cm, col * cn + fx.Int32(y) % cn, fx.Int32(0)
    if m_first and ny % (2 * (1024 // tn)) == 0:
        phase = (cid + rot) & 7
        rank = (cid & -8) + ((phase & 3) << 1) + (phase >> 2)
        rank = (cid < ((nx * ny) & -8)).select(rank, cid)
        group = 1024 // tn
        pair = (rank >> 1) // nx
        col = (pair // group) * (2 * group) + (rank & 1) * group + pair % group
        return (rank >> 1) % nx, col, z
    row, col = coords(
        cid, nx * nz, ny, stripe // (tn * cn), rot, lambda c, a, b: c.select(a, b)
    )
    if xcd and ny == 2:
        # Keep consecutive M rows on each XCD within its assigned domain.
        rows = nx * nz
        lane = (cid + rot) & 3
        mapped = lane * (rows >> 2) + (cid >> 3)
        row = ((rows & 3) == 0).select(mapped, row)
    return (
        (row % nx) * cm + fx.Int32(x) % cm,
        col * cn + fx.Int32(y) % cn,
        (row // nx) * ck + fx.Int32(z) % ck,
    )


def half_offset(q, domain, phases):
    import flydsl.expr as fx

    phase = fx.Int32(phases >> fx.Int64(q >> 6))
    return ((phase ^ domain ^ (q >> 2) ^ (q >> 5)) & 1) << 14
