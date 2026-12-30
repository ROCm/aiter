# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit addresses of the IOD-placed MoE weight (``aiter.ops.flydsl.iod_locality``).

Plain integer arithmetic shared by the host packer (numpy arrays, ``pick`` =
``np.where``) and the kernels reading the layout (traced ints, ``pick`` =
``iod.device.loc_sel``). ``pick(c, a, b)`` is ``a if c else b``.

Each domain's units are numbered from 0: columns pair up two 256-row halves
(``h``), whose units interleave by pairs of k-blocks, so one 32 KiB granule
pair holds two units of one domain. Local unit q is the granule of pair q that
``origin_half`` selects; its scales are 1 KiB slot ``u & 15`` of the granule of
pair ``u >> 4`` that ``origin_half`` selects.
"""


def origin_half(q, domain):
    """Which granule of pair q, from a 128 MiB-aligned origin, is homed on the
    IOD of workgroup domain ``domain``: home(addr) = a14 ^ a17 ^ a20 ^ a23 ^ a26,
    and workgroup domain d runs on home d ^ 1."""
    return (domain ^ 1 ^ (q >> 2) ^ (q >> 5) ^ (q >> 8) ^ (q >> 11)) & 1


def k4_units(e, c, a, nc, ka, pick):
    """Stride-8 K4, group 4. Validated layouts have no split columns."""
    full = (nc >> 3) << 3
    half = (nc - full) >> 1
    tail_d = pick(c >= full + half, 1, 0)
    d = pick(c >= full, tail_d, (c >> 2) & 1)
    r = pick(
        c >= full, (full >> 1) + c - full - tail_d * half, ((c >> 3) << 2) + (c & 3)
    )
    col = e * (nc >> 1) + r
    # Only B transposes its two N and K lane bits. Scales stay column-major.
    x = (col >> 3) * (8 * ka) + (col & 7) + (a << 3)
    q = (x & -28) | ((x & 3) << 3) | ((x >> 3) & 3)
    return d, q, col * ka + a


def column_plan(e, c, nc, ka, pick):
    """Per (expert e, 256-row column c) of nc columns, ka k-blocks: (domain,
    split, split base, pair base, has a peer half, half)."""
    # Runs of four columns alternate domains over whole pairs of runs; the
    # tail splits in half, an odd middle column's k-blocks alternating.
    full = (nc >> 3) << 3
    tail = nc - full
    t = c - full
    half = tail >> 1
    in_tail = c >= full
    split = in_tail & ((tail & 1) != 0) & (t == half)
    tail_d = pick(t >= half + (tail & 1), 1, 0)
    d = pick(in_tail, tail_d, (c >> 2) & 1)
    tail_r = (full >> 1) + t - tail_d * (half + (tail & 1))
    r = pick(in_tail, tail_r, ((c >> 3) << 2) + (c & 3))
    nlocal = nc >> 1
    base = e * ((nc * ka) >> 1)
    pair_base = base + ((r >> 1) << 1) * ka
    has_peer = (r | 1) < nlocal
    return d, split, base + nlocal * ka, pair_base, has_peer, r & 1


def compact_units(plan, a, ka, pick):
    """(domain, local B unit q, local scale unit u) of k-block a of a column."""
    domain, split, split_base, base, paired, h = plan
    d = pick(split, a & 1, domain)
    bj = ((a >> 1) << 2) + (h << 1) + (a & 1)
    # For runtime ka, the unpaired last block is at ka rounded down to
    # even. With even ka that index is out of range. Keep the static GEMM
    # path free of the select when ka is known even.
    if not isinstance(ka, int) or ka % 2:
        bj = pick(a == (ka & ~1), (a >> 1) * 4 + h, bj)
    q = pick(split, split_base + (a >> 1), base + pick(paired, bj, a))
    u = pick(split, split_base + (a >> 1), base + pick(paired, (a << 1) + h, a))
    return d, q, u
