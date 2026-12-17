# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only unit tests for gfx1250 direct-IOD MXFP8/MXFP4 packing and launch guards."""

import pytest
import torch

from aiter.ops.gemm_iod_locality import (
    ContigIODTensor,
    _resolve_f4_launch_geometry,
    pack_mxfp4_iod_into,
    pack_mxfp8_iod_into,
)


def _iod_hash_mask(rel_off: int) -> int:
    return ((bin(rel_off & 0x04920000).count("1")) & 1) << 14


def _physical_home(arena_off: int) -> int:
    return bin(arena_off & 0x04924000).count("1") & 1


@pytest.mark.parametrize(
    "N,K,splitk",
    [
        (2048, 2048, 1),
        (7168, 4096, 2),
        (4096, 4096, 1),
    ],
)
def test_mxfp8_iod_pack_matches_shader_formula(N: int, K: int, splitk: int):
    torch.manual_seed(0)
    B_shuf = torch.randint(0, 256, (N, K), dtype=torch.uint8)
    sB_shuf = torch.randint(0, 256, (N, K // 32), dtype=torch.uint8)
    N_pad = ((N + 2047) // 2048) * 2048
    b_arena = torch.empty(N_pad * K, dtype=torch.uint8)
    sb_arena = torch.empty(N_pad * (K // 32), dtype=torch.uint8)
    pack_mxfp8_iod_into(B_shuf, sB_shuf, b_arena, sb_arena, N, K)

    T = K // 128
    k_part = K // splitk
    t_part = k_part // 128
    b_src = B_shuf.view(N // 256, 16, T, 2048)
    sb_src = sB_shuf.view(N // 256, 8, T, 128)

    b_pair_size = K << 9
    bs_pair_size = ((K + 2047) >> 11) << 15

    for n in range(N // 256):
        pair = ((n >> 3) << 2) | (n & 3)
        home = (n >> 2) & 1
        for sid in range(splitk):
            k0 = sid * k_part
            b_cur = pair * b_pair_size + (home << 14) + (k0 << 9)
            bs_cur = (
                pair * bs_pair_size
                + (home << 14)
                + (((k0 >> 11) << 15) | ((k0 & 2047) << 3))
            )
            for kt in range(t_part):
                t_abs = sid * t_part + kt
                b_iss = b_cur ^ _iod_hash_mask(b_cur)
                assert _physical_home(b_iss) == home
                assert _physical_home(b_iss + 32768) == home
                row0 = b_arena[b_iss : b_iss + 16384].view(8, 2048)
                row1 = b_arena[b_iss + 32768 : b_iss + 49152].view(8, 2048)
                assert torch.equal(row0, b_src[n, :8, t_abs])
                assert torch.equal(row1, b_src[n, 8:, t_abs])
                b_cur += 65536

                bs_iss = bs_cur ^ _iod_hash_mask(bs_cur)
                assert _physical_home(bs_iss) == home
                sb_tile = sb_arena[bs_iss : bs_iss + 1024].view(8, 128)
                assert torch.equal(sb_tile, sb_src[n, :, t_abs])
                bs_cur += 17408 if (bs_cur & 0x3C00) == 0x3C00 else 1024


@pytest.mark.parametrize(
    "N,K",
    [
        (2048, 2048),
        (7168, 2048),
        (4096, 768),
    ],
)
def test_mxfp4_iod_pack_matches_shader_formula(N: int, K: int):
    torch.manual_seed(1)
    B_shuf = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
    sB_shuf = torch.randint(0, 256, (N, K // 32), dtype=torch.uint8)
    N_pad = ((N + 2047) // 2048) * 2048
    K_pad = ((K + 2047) // 2048) * 2048
    b_arena = torch.zeros(N_pad * (K // 2), dtype=torch.uint8)
    sb_arena = torch.full((N_pad * (K_pad // 32),), 0x7F, dtype=torch.uint8)
    pack_mxfp4_iod_into(B_shuf, b_arena, N, K, scale=False)
    pack_mxfp4_iod_into(sB_shuf, sb_arena, N, K, scale=True)

    T = K // 256
    b_src = B_shuf.view(N // 256, 16, T, 2048)
    sb_src = sB_shuf.view(N // 256, 8, T, 256)
    b_pair_size = K << 8
    bs_pair_size = ((T + 7) >> 3) << 15

    for n in range(N // 256):
        pair = ((n >> 3) << 2) | (n & 3)
        home = (n >> 2) & 1
        b_cur = pair * b_pair_size + (home << 14)
        bs_cur = pair * bs_pair_size + (home << 14)
        for kt in range(T):
            b_iss = b_cur ^ _iod_hash_mask(b_cur)
            assert _physical_home(b_iss) == home
            assert _physical_home(b_iss + 32768) == home
            row0 = b_arena[b_iss : b_iss + 16384].view(8, 2048)
            row1 = b_arena[b_iss + 32768 : b_iss + 49152].view(8, 2048)
            assert torch.equal(row0, b_src[n, :8, kt])
            assert torch.equal(row1, b_src[n, 8:, kt])
            b_cur += 65536

            bs_iss = bs_cur ^ _iod_hash_mask(bs_cur)
            assert _physical_home(bs_iss) == home
            sb_tile = sb_arena[bs_iss : bs_iss + 2048].view(8, 256)
            assert torch.equal(sb_tile, sb_src[n, :, kt])
            bs_cur += 18432 if (bs_cur & 0x3800) == 0x3800 else 2048


def test_f4_launch_geometry_resolution(monkeypatch):
    monkeypatch.delenv("AITER_F4GEMM_TUNE", raising=False)
    assert _resolve_f4_launch_geometry(512, 7168) == (32, 1, 4, 2)
    assert _resolve_f4_launch_geometry(4096, 8192) == (4, 4, 4, 4)
    assert _resolve_f4_launch_geometry(16384, 16384) == (4, 4, 4, 4)
    # Odd M-tile count shrinks cy -> 1, which prepare_mxfp4_iod rejects
    assert _resolve_f4_launch_geometry(256, 4096)[3] == 1
    monkeypatch.setenv("AITER_F4GEMM_TUNE", "4,0,4")
    with pytest.raises(ValueError):
        _resolve_f4_launch_geometry(4096, 4096)


def test_contig_iod_tensor_torch_function_unwraps():
    raw = torch.arange(16, dtype=torch.float32)
    wrapped = ContigIODTensor.wrap(raw, "mxfp8", raw.view(torch.uint8), raw.nbytes)
    res = wrapped + 1.0
    assert type(res) is torch.Tensor

