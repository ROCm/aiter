# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Run after building the code objects with build_fp8_fp4_gemm_nt.py."""

import os
from pathlib import Path

import torch

from aiter.ops.opus import (
    fp8_fp4_gemm_nn,
    fp8_fp4_gemm_nt,
    pack_fp8_fp4_gemm_nt_scales,
)
from aiter.ops.opus.gemm_op_a8w4_nt import _manifest_tiles


def check(root: str, layout: str, m: int, n: int, k: int) -> None:
    rng = torch.Generator().manual_seed(950)
    fp8 = torch.tensor([0.0, 0.25, 0.5, 1, 2, -0.5, -1, -2])
    fp4 = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])
    fp4 = torch.cat((fp4, -fp4))
    a = fp8[torch.randint(len(fp8), (m, k), generator=rng)]
    w_codes = torch.randint(len(fp4), (n, k), dtype=torch.uint8, generator=rng)
    if layout == "nt":
        b = w_codes[:, 0::2] | (w_codes[:, 1::2] << 4)
    else:
        w_kn = w_codes.T.contiguous()
        b = w_kn[:, 0::2] | (w_kn[:, 1::2] << 4)
    sa = torch.randint(125, 130, (m, k // 32), dtype=torch.uint8, generator=rng)
    sb = torch.randint(125, 130, (n, k // 32), dtype=torch.uint8, generator=rng)

    def apply_scale(data, scale):
        return torch.ldexp(data, scale.int().repeat_interleave(32, dim=-1) - 127)

    reference = (apply_scale(a, sa) @ apply_scale(fp4[w_codes.long()], sb).T).bfloat16()
    a_device = a.to(torch.float8_e4m3fn).cuda()
    b_device = b.cuda()
    pack_a = pack_fp8_fp4_gemm_nt_scales(sa.cuda())
    pack_b = pack_fp8_fp4_gemm_nt_scales(sb.cuda())

    for kt, group, lane in ((0, 0, 63), (2, 1, 18), (2, 2, 32)):
        packed = int(pack_a[kt, group, lane]) & 0xFFFFFFFF
        for part in range(4):
            row = group * 64 + part * 16 + lane % 16
            expected = int(sa[row, kt * 4 + lane // 16]) if row < m else 127
            assert (packed >> (8 * part)) & 255 == expected

    gemm = fp8_fp4_gemm_nt if layout == "nt" else fp8_fp4_gemm_nn
    tiles = [*_manifest_tiles(Path(root) / "co_kernels_gfx950_a8w4_nt.json", layout), None]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # The inputs keep every partial sum exact, so K-split tiles match too.
        for tile in tiles:
            # Split-K tiles run uneven K ranges, twice each to cover the counter rearm.
            split_counts = (1, 2, 3, 4, 7, 7) if tile and tile[2].endswith("_sk") else (None,)
            for splits in split_counts:
                buffer = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                extra = {} if splits is None else {"splits": splits}
                result = gemm((a_device, pack_a), (b_device, pack_b), buffer, tile=tile, **extra)
                assert result is buffer
                torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0)
                suffix = "" if splits is None else f" splits={splits}"
                print(f"Python launcher {layout.upper()} {m}x{n}x{k} tile={tile!r}{suffix}: BF16 exact")


def main() -> None:
    root = os.environ.get("OPUS_GEN_CO_DIR")
    if not root:
        from aiter.jit.core import OPUS_GEN_CO_DIR

        root = OPUS_GEN_CO_DIR
    check(root, "nt", 129, 144, 384)
    check(root, "nt", 129, 272, 1280)
    check(root, "nn", 129, 160, 384)
    check(root, "nn", 129, 544, 1280)


if __name__ == "__main__":
    main()
