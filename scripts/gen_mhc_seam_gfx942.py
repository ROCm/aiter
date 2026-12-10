# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Regenerates the straight-line RMSNorm block of
aiter/ops/triton/fusions/mhc_gates_norm_gfx942.py (between its
"# --- BEGIN GENERATED norm" / "# --- END GENERATED norm" markers).

The block is written out element by element so every Triton tensor is a
64-element one-per-lane vector: no layout conversion, all loads issued
before the first use, and each lane's arithmetic in exactly the order of
aiter's rms_norm / rmsnorm_quant (n = 5120: 256 threads x 24 elements).

    python scripts/gen_mhc_seam_gfx942.py
"""

import pathlib
import re

H = 5120
MODULE = (
    pathlib.Path(__file__).resolve().parents[1]
    / "aiter/ops/triton/fusions/mhc_gates_norm_gfx942.py"
)


def norm():
    # thread (vw, l) of aiter's 256 x 24 rms_norm owns elements
    # vw * 1536 + c * 512 + l * 8 + k (c < 3, k < 8); those past H are zero.
    # Read as two qwords per (vw, c): dwords 2p and 2p + 1 of qword p.
    chunks = [(vw, c) for vw in range(4) for c in range(3) if vw * 1536 + c * 512 < H]
    out = [
        "    xq = x32_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 4) + lane * 2",
        "    wq = w32_ptr.to(tl.pointer_type(tl.int64)) + lane * 2",
    ]
    for vw, c in chunks:
        for p in range(2):
            d = (vw * 768 + c * 256) // 2 + p
            out.append(f"    xq{vw}{c}{p} = tl.load(xq + {d})")
            out.append(f"    wq{vw}{c}{p} = tl.load(wq + {d})")
    for vw, c in chunks:
        for j in range(4):
            half = "lo" if j % 2 == 0 else "hi"
            out.append(f"    x{vw}{c}{j} = _{half}32(xq{vw}{c}{j // 2})")
            out.append(f"    w{vw}{c}{j} = _{half}32(wq{vw}{c}{j // 2})")
    for vw in range(4):
        first = True
        for c in range(3):
            if (vw, c) not in chunks:
                continue
            for j in range(4):
                for half in ("lo", "hi"):
                    v = f"_{half}(x{vw}{c}{j})"
                    if first:
                        out.append(f"    s{vw} = {v} * {v}")
                        first = False
                    else:
                        out.append(f"    s{vw} = s{vw} + {v} * {v}")
        out.append(f"    s{vw} = _bcast63(_wave_sum(s{vw}))")
    out += [
        "    tot = (s0 + s1) + (s2 + s3)",
        '    mean = tot * _vop(tl.zeros_like(tot) + H, "v_rcp_iflag_f32")',
        "    eps = tl.full([64], NORM_EPS, tl.float64)",
        '    rstd = _vop((mean.to(tl.float64) + eps).to(tl.float32), "v_rsq_f32")',
    ]
    names = [f"{vw}{c}{j}" for vw, c in chunks for j in range(4)]
    for n in names:
        out.append(f"    ol{n} = (_lo(x{n}) * rstd) * _lo(w{n})")
        out.append(f"    oh{n} = (_hi(x{n}) * rstd) * _hi(w{n})")
    out.append("    if TOKEN_QUANT:")
    out.append("        mx = tl.full([64], 1e-10, tl.float32)")
    for n in names:
        out.append(
            f"        mx = tl.maximum(mx, tl.maximum(tl.abs(ol{n}), tl.abs(oh{n})))"
        )
    out += [
        "        qs = tl.max(mx, 0) * inv_fp8_max",
        "        tl.store(qscale_ptr + t, qs)",
        '        inv = _vop(tl.zeros_like(mx) + qs, "v_rcp_f32")',
        "        qb = norm_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 8) + lane",
    ]
    for vw, c in chunks:
        e8 = (vw * 1536 + c * 512) // 8
        n0 = f"{vw}{c}"
        codes = []
        for j in range(4):
            codes += [f"_q8b(ol{n0}{j} * inv)", f"_q8b(oh{n0}{j} * inv)"]
        expr = " | ".join(f"({codes[i]} << {8 * i})" for i in range(8))
        out.append(f"        tl.store(qb + {e8}, {expr})")
    out.append("    else:")
    out.append(
        "        oq = norm32_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 4) + lane * 2"
    )
    for vw, c in chunks:
        for p in range(2):
            d = (vw * 768 + c * 256) // 2 + p
            a, b = f"{vw}{c}{2 * p}", f"{vw}{c}{2 * p + 1}"
            lo = f"(_rne_bits(ol{a}) | (_rne_bits(oh{a}) << 16))"
            hi = f"(_rne_bits(ol{b}) | (_rne_bits(oh{b}) << 16))"
            out.append(
                f"        tl.store(oq + {d}, {lo}.to(tl.int64) & 4294967295 | ({hi}.to(tl.int64) << 32))"
            )
    return out


BLOCKS = {"norm": norm}


def main():
    src = MODULE.read_text()
    for name, gen in BLOCKS.items():
        pat = re.compile(
            rf"(    # --- BEGIN GENERATED {name}\n).*?(    # --- END GENERATED {name}\n)",
            re.DOTALL,
        )
        assert pat.search(src), name
        src = pat.sub(
            lambda m, gen=gen: m.group(1) + "\n".join(gen()) + "\n" + m.group(2), src
        )
    MODULE.write_text(src)


if __name__ == "__main__":
    main()
