# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit and hardware-gated integration tests for gfx1250 TAP MXFP8/MXFP4 GEMM kernels."""

import copy
from unittest.mock import patch

import pytest
import torch

import aiter.ops.gemm_tap as tap_mod
from aiter.ops.gemm_tap import (
    ContigTAPTensor,
    _resolve_f4_launch_geometry,
    pack_mxfp4_tap_into,
    pack_mxfp8_tap_into,
)


def _tap_hash_mask(rel_off: int) -> int:
    return ((rel_off & 0x04920000).bit_count() & 1) << 14


def _physical_home(arena_off: int) -> int:
    return (arena_off & 0x04924000).bit_count() & 1


@pytest.mark.parametrize(
    "N,K,splitk",
    [
        (2048, 2048, 1),
        (7168, 4096, 2),
        (4096, 4096, 1),
        (6144, 1536, 1),
        (7168, 3072, 1),
    ],
)
def test_mxfp8_tap_pack_matches_shader_formula(N: int, K: int, splitk: int):
    torch.manual_seed(0)
    B_shuf = torch.randint(0, 256, (N, K), dtype=torch.uint8)
    sB_shuf = torch.randint(0, 256, (N, K // 32), dtype=torch.uint8)
    N_pad = ((N + 2047) // 2048) * 2048
    b_arena = torch.empty(N_pad * K, dtype=torch.uint8)
    sb_arena = torch.empty(N_pad * (((K + 2047) // 2048) * 64), dtype=torch.uint8)
    pack_mxfp8_tap_into(B_shuf, sB_shuf, b_arena, sb_arena, N, K)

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
                b_iss = b_cur ^ _tap_hash_mask(b_cur)
                assert _physical_home(b_iss) == home
                assert _physical_home(b_iss + 32768) == home
                row0 = b_arena[b_iss : b_iss + 16384].view(8, 2048)
                row1 = b_arena[b_iss + 32768 : b_iss + 49152].view(8, 2048)
                assert torch.equal(row0, b_src[n, :8, t_abs])
                assert torch.equal(row1, b_src[n, 8:, t_abs])
                b_cur += 65536

                bs_iss = bs_cur ^ _tap_hash_mask(bs_cur)
                assert _physical_home(bs_iss) == home
                sb_tile = sb_arena[bs_iss : bs_iss + 1024].view(8, 128)
                assert torch.equal(sb_tile, sb_src[n, :, t_abs])
                bs_cur += 17408 if (bs_cur & 0x3C00) == 0x3C00 else 1024


@pytest.mark.parametrize(
    "N,K",
    [
        (2048, 7168),
        (1536, 1536),
        (6144, 7168),
    ],
)
def test_mxfp8_128_tap_pack_matches_shader_formula(N: int, K: int):
    torch.manual_seed(7)
    B_shuf = torch.randint(0, 256, (N, K), dtype=torch.uint8)
    sB_shuf = torch.randint(0, 256, (N, K // 32), dtype=torch.uint8)
    N_pad = ((N + 1023) // 1024) * 1024
    b_arena = torch.empty(N_pad * K, dtype=torch.uint8)
    sb_arena = torch.empty(N_pad * (((K + 4095) // 4096) * 128), dtype=torch.uint8)
    pack_mxfp8_tap_into(B_shuf, sB_shuf, b_arena, sb_arena, N, K, tile_n=128)

    T = K // 128
    b_src = B_shuf.view(N // 128, 8, T, 2048)
    sb_src = sB_shuf.view(N // 128, 4, T, 128)
    b_pair_size = K << 8
    bs_pair_size = ((K + 4095) >> 12) << 15

    for n in range(N // 128):
        pair = ((n >> 3) << 2) | (n & 3)
        home = (n >> 2) & 1
        b_cur = pair * b_pair_size + (home << 14)
        bs_cur = pair * bs_pair_size + (home << 14)
        for kt in range(T):
            b_iss = b_cur ^ _tap_hash_mask(b_cur)
            assert _physical_home(b_iss) == home
            row0 = b_arena[b_iss : b_iss + 16384].view(8, 2048)
            assert torch.equal(row0, b_src[n, :, kt])
            b_cur += 32768

            bs_iss = bs_cur ^ _tap_hash_mask(bs_cur)
            assert _physical_home(bs_iss) == home
            sb_tile = sb_arena[bs_iss : bs_iss + 512].view(4, 128)
            assert torch.equal(sb_tile, sb_src[n, :, kt])
            bs_cur += 16896 if (bs_cur & 0x3E00) == 0x3E00 else 512


@pytest.mark.parametrize(
    "N,K",
    [
        (2048, 2048),
        (7168, 2048),
        (4096, 768),
    ],
)
def test_mxfp4_tap_pack_matches_shader_formula(N: int, K: int):
    torch.manual_seed(1)
    B_shuf = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
    sB_shuf = torch.randint(0, 256, (N, K // 32), dtype=torch.uint8)
    N_pad = ((N + 2047) // 2048) * 2048
    K_pad = ((K + 2047) // 2048) * 2048
    b_arena = torch.zeros(N_pad * (K // 2), dtype=torch.uint8)
    sb_arena = torch.full((N_pad * (K_pad // 32),), 0x7F, dtype=torch.uint8)
    pack_mxfp4_tap_into(B_shuf, b_arena, N, K, scale=False)
    pack_mxfp4_tap_into(sB_shuf, sb_arena, N, K, scale=True)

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
            b_iss = b_cur ^ _tap_hash_mask(b_cur)
            assert _physical_home(b_iss) == home
            assert _physical_home(b_iss + 32768) == home
            row0 = b_arena[b_iss : b_iss + 16384].view(8, 2048)
            row1 = b_arena[b_iss + 32768 : b_iss + 49152].view(8, 2048)
            assert torch.equal(row0, b_src[n, :8, kt])
            assert torch.equal(row1, b_src[n, 8:, kt])
            b_cur += 65536

            bs_iss = bs_cur ^ _tap_hash_mask(bs_cur)
            assert _physical_home(bs_iss) == home
            sb_tile = sb_arena[bs_iss : bs_iss + 2048].view(8, 256)
            assert torch.equal(sb_tile, sb_src[n, :, kt])
            bs_cur += 18432 if (bs_cur & 0x3800) == 0x3800 else 2048


def test_f4_launch_geometry_resolution(monkeypatch):
    monkeypatch.delenv("AITER_F4GEMM_TUNE", raising=False)
    assert _resolve_f4_launch_geometry(512, 7168) == (32, 1, 4, 2)
    assert _resolve_f4_launch_geometry(4096, 8192) == (4, 4, 4, 4)
    assert _resolve_f4_launch_geometry(16384, 16384) == (4, 4, 4, 4)
    assert _resolve_f4_launch_geometry(256, 4096)[3] == 1
    monkeypatch.setenv("AITER_F4GEMM_TUNE", "4,0,4")
    with pytest.raises(ValueError):
        _resolve_f4_launch_geometry(4096, 4096)

    # Verify snapshot parity: changing env after first snapshot keeps original geometry
    monkeypatch.setattr(tap_mod, "_F4_TUNE_SNAPSHOT_READY", False)
    monkeypatch.setattr(tap_mod, "_F4_TUNE_SNAPSHOT", None)
    monkeypatch.delenv("AITER_F4GEMM_TUNE", raising=False)
    assert _resolve_f4_launch_geometry(1024, 2048, use_snapshot=True) == (16, 1, 4, 4)
    monkeypatch.setenv("AITER_F4GEMM_TUNE", "4,1,1")
    assert _resolve_f4_launch_geometry(1024, 2048, use_snapshot=True) == (16, 1, 4, 4)


def test_contig_tap_tensor_torch_function_and_distinct_deepcopy():
    raw = torch.arange(16, dtype=torch.float32)
    wrapped = ContigTAPTensor.wrap(raw, "mxfp8", raw.view(torch.uint8), raw.nbytes)
    res = wrapped + 1.0
    assert type(res) is torch.Tensor

    def _fake_alloc(nbytes, device):
        return torch.empty(nbytes, dtype=torch.uint8)

    with (
        patch.object(tap_mod, "alloc_phase0_bytes", side_effect=_fake_alloc),
        patch.object(torch.cuda, "synchronize", lambda *a, **kw: None),
    ):
        clones = [copy.deepcopy(wrapped) for _ in range(8)]
    ptrs = {wrapped.data_ptr(), *(c.data_ptr() for c in clones)}
    assert len(ptrs) == 9
    for c in clones:
        assert torch.equal(c.as_subclass(torch.Tensor), raw)


def test_gpu_tap_kernels_end_to_end():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device not available")
    import aiter
    from aiter import dtypes
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
    from aiter.ops.shuffle import (
        shuffle_mxfp8fp4_a,
        shuffle_mxfp8fp4_b,
        shuffle_mxfp8fp4_scale,
        shuffle_scale_f4,
        shuffle_weight_f4,
    )

    if get_gfx() != "gfx1250" or not aiter.is_gfx1250_asm_supported():
        pytest.skip("gfx1250 ASM not available on this runner")
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("TAP static cluster map requires 256-CU SPX device")

    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. MXFP8 4x2 (including short-K 1536) & 4x4 across _pf3, _iod, and _tap
    for M, N, K, sk, cy, knl_s, knl_pf, knl_iod, knl_tap in [
        (
            512,
            7168,
            16384,
            2,
            2,
            "_ZN5aiter48f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_psE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_ps_pf3E",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_ps_iodE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_ps_tapE",
        ),
        (
            512,
            8192,
            1536,
            1,
            2,
            "_ZN5aiter48f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_psE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_ps_pf3E",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_ps_iodE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_ps_tapE",
        ),
        (
            1024,
            2048,
            2048,
            1,
            4,
            "_ZN5aiter48f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x4_psE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x4_ps_pf3E",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x4_ps_iodE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x4_ps_tapE",
        ),
        (
            512,
            2048,
            7168,
            1,
            4,
            "_ZN5aiter48f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_psE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_pf3E",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_iodE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_tapE",
        ),
        (
            512,
            1536,
            1024,
            1,
            4,
            "_ZN5aiter48f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_psE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_pf3E",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_iodE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_tapE",
        ),
        (
            1024,
            8192,
            4096,
            1,
            4,
            "_ZN5aiter48f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_psE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_pf3E",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_iodE",
            "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_tapE",
        ),
    ]:
        a_sh = shuffle_mxfp8fp4_a(
            torch.randint(0, 120, (M, K), dtype=torch.uint8, device=dev).view(
                dtypes.fp8
            )
        )
        b_sh = shuffle_mxfp8fp4_b(
            torch.randint(0, 120, (N, K), dtype=torch.uint8, device=dev).view(
                dtypes.fp8
            )
        )
        sa_sh = shuffle_mxfp8fp4_scale(
            torch.randint(124, 130, (M, K // 32), dtype=torch.uint8, device=dev).view(
                dtypes.fp8_e8m0
            )
        )
        sb_sh = shuffle_mxfp8fp4_scale(
            torch.randint(124, 130, (N, K // 32), dtype=torch.uint8, device=dev).view(
                dtypes.fp8_e8m0
            )
        )
        try:
            b_tap, sb_tap = tap_mod.prepare_mxfp8_tap(
                b_sh,
                sb_sh,
                M,
                N,
                K,
                splitk=sk,
                cluster_y=cy,
                tile_n=128 if "_128x128_" in knl_tap else 256,
            )
        except RuntimeError as exc:
            if "tap_alloc_phase0 failed" in str(exc):
                pytest.skip(f"Contiguous phase-0 arena unavailable: {exc}")
            raise
        y_stock = aiter.gemm_a8w8_mxfp8(
            a_sh,
            b_sh,
            sa_sh,
            sb_sh,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_s,
            splitk=sk,
        )
        y_pf = aiter.gemm_a8w8_mxfp8(
            a_sh,
            b_sh,
            sa_sh,
            sb_sh,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_pf,
            splitk=sk,
        )
        y_iod = aiter.gemm_a8w8_mxfp8(
            a_sh,
            b_tap,
            sa_sh,
            sb_tap,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_iod,
            splitk=sk,
        )
        y_tap = aiter.gemm_a8w8_mxfp8(
            a_sh,
            b_tap,
            sa_sh,
            sb_tap,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_tap,
            splitk=sk,
        )
        assert torch.equal(y_stock.view(torch.uint16), y_pf.view(torch.uint16))
        assert torch.equal(y_stock.view(torch.uint16), y_iod.view(torch.uint16))
        assert torch.equal(y_stock.view(torch.uint16), y_tap.view(torch.uint16))

        if (M, N, K) == (1024, 2048, 2048):
            with pytest.raises(ValueError):
                aiter.gemm_a8w8_mxfp8(
                    torch.empty((M, 4096), dtype=dtypes.fp8, device=dev),
                    b_tap.view(1024, 4096),
                    torch.empty((M, 128), dtype=dtypes.fp8_e8m0, device=dev),
                    sb_tap.view(1024, 128),
                    dtype=dtypes.bf16,
                    a_preshuffle=True,
                    kernelName=knl_tap,
                    splitk=1,
                )
            # Reverse gate: TAP-repacked B/ScaleB must be rejected by non-TAP/IOD kernels
            with pytest.raises(ValueError):
                aiter.gemm_a8w8_mxfp8(
                    a_sh,
                    b_tap,
                    sa_sh,
                    sb_tap,
                    dtype=dtypes.bf16,
                    a_preshuffle=True,
                    kernelName=knl_pf,
                    splitk=1,
                )
            # Cross-format gate: 256-packed arena must be rejected by 128x128 TAP kernel
            with pytest.raises(ValueError):
                aiter.gemm_a8w8_mxfp8(
                    a_sh,
                    b_tap,
                    sa_sh,
                    sb_tap,
                    dtype=dtypes.bf16,
                    a_preshuffle=True,
                    kernelName="_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_128x128_4x4_ps_tapE",
                    splitk=1,
                )
        if (M, N, K) == (1024, 8192, 4096):
            # Cross-format gate: 128-packed arena must be rejected by 256x256 TAP kernel
            with pytest.raises(ValueError):
                aiter.gemm_a8w8_mxfp8(
                    a_sh,
                    b_tap,
                    sa_sh,
                    sb_tap,
                    dtype=dtypes.bf16,
                    a_preshuffle=True,
                    kernelName="_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x4_ps_tapE",
                    splitk=1,
                )
            # Split-K capacity gate on 4x2 _pf3 (512 work units > 256 persistent TG limit)
            with pytest.raises((RuntimeError, ValueError)):
                aiter.gemm_a8w8_mxfp8(
                    torch.empty((1024, 16384), dtype=dtypes.fp8, device=dev),
                    torch.empty((8192, 16384), dtype=dtypes.fp8, device=dev),
                    torch.empty((1024, 512), dtype=dtypes.fp8_e8m0, device=dev),
                    torch.empty((8192, 512), dtype=dtypes.fp8_e8m0, device=dev),
                    dtype=dtypes.bf16,
                    a_preshuffle=True,
                    kernelName="_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_ps_pf3E",
                    splitk=4,
                )

    # 2. MXFP4 4x2 (512x7168x2048) & 4x4 (1024x2048x2048) across _pf3, _iod, _tap + M=0 empty batch
    knl_f4_s = "_ZN5aiter45f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_psE"
    knl_f4_iod = "_ZN5aiter49f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps_iodE"
    knl_f4_t = "_ZN5aiter49f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps_tapE"
    for M, N, K, knl_f4_pf in [
        (
            512,
            7168,
            2048,
            "_ZN5aiter49f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x2_ps_pf3E",
        ),
        (
            1024,
            2048,
            2048,
            "_ZN5aiter49f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps_pf3E",
        ),
    ]:
        a4 = shuffle_weight_f4(
            torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device=dev).view(
                dtypes.fp4x2
            )
        )
        b4 = shuffle_weight_f4(
            torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev).view(
                dtypes.fp4x2
            )
        )
        sa4 = shuffle_scale_f4(
            torch.randint(124, 130, (M, K // 32), dtype=torch.uint8, device=dev).view(
                dtypes.fp8_e8m0
            ),
            7,
        )
        sb4 = shuffle_scale_f4(
            torch.randint(124, 130, (N, K // 32), dtype=torch.uint8, device=dev).view(
                dtypes.fp8_e8m0
            ),
            7,
        )
        try:
            b4_tap, sb4_tap = tap_mod.prepare_mxfp4_tap(b4, sb4, M, N, K)
        except RuntimeError as exc:
            if "tap_alloc_phase0 failed" in str(exc):
                pytest.skip(f"Contiguous phase-0 arena unavailable: {exc}")
            raise
        y4_s = aiter.gemm_mxfp4_asm(
            a4, b4, sa4, sb4, dtype=dtypes.bf16, a_preshuffle=True, kernelName=knl_f4_s
        )
        y4_pf = aiter.gemm_mxfp4_asm(
            a4,
            b4,
            sa4,
            sb4,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_f4_pf,
        )
        y4_iod = aiter.gemm_mxfp4_asm(
            a4,
            b4_tap,
            sa4,
            sb4_tap,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_f4_iod,
        )
        y4_t = aiter.gemm_mxfp4_asm(
            a4,
            b4_tap,
            sa4,
            sb4_tap,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_f4_t,
        )
        assert torch.equal(y4_s.view(torch.uint16), y4_pf.view(torch.uint16))
        assert torch.equal(y4_s.view(torch.uint16), y4_iod.view(torch.uint16))
        assert torch.equal(y4_s.view(torch.uint16), y4_t.view(torch.uint16))

        if (M, N) == (1024, 2048):
            with pytest.raises(ValueError):
                aiter.gemm_mxfp4_asm(
                    a4,
                    b4_tap,
                    sa4,
                    sb4_tap,
                    dtype=dtypes.bf16,
                    a_preshuffle=True,
                    kernelName=knl_f4_pf,
                )
            # Empty-batch M=0 path with ordinary B/ScaleB must return empty output without raising
            empty_out = aiter.gemm_mxfp4_asm(
                a4[:0],
                b4,
                sa4[:0],
                sb4,
                dtype=dtypes.bf16,
                a_preshuffle=True,
                kernelName=knl_f4_t,
            )
            assert empty_out.shape == (0, N)
            rot = [b4_tap, *(copy.deepcopy(b4_tap) for _ in range(8))]
            assert len({t.data_ptr() for t in rot}) == 9

    # 3. Dynamic M/N/K/splitk coverage on 4x2 & 4x4 _pf3 (arbitrary K, multi-wave M)
    knl_f8_4x2_s = "_ZN5aiter48f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_psE"
    knl_f8_4x2_pf = "_ZN5aiter52f8gemm_bf16_mxfp8fp8_ABpreShuffle_256x256_4x2_ps_pf3E"
    for M, N, K, sk in [
        (512, 4096, 4096, 1),
        (1536, 4096, 2560, 1),
        (1536, 16384, 2048, 1),
        (512, 4096, 8192, 2),
    ]:
        a_sh = shuffle_mxfp8fp4_a(
            torch.randint(0, 120, (M, K), dtype=torch.uint8, device=dev).view(
                dtypes.fp8
            )
        )
        b_sh = shuffle_mxfp8fp4_b(
            torch.randint(0, 120, (N, K), dtype=torch.uint8, device=dev).view(
                dtypes.fp8
            )
        )
        sa_sh = shuffle_mxfp8fp4_scale(
            torch.randint(124, 130, (M, K // 32), dtype=torch.uint8, device=dev).view(
                dtypes.fp8_e8m0
            )
        )
        sb_sh = shuffle_mxfp8fp4_scale(
            torch.randint(124, 130, (N, K // 32), dtype=torch.uint8, device=dev).view(
                dtypes.fp8_e8m0
            )
        )
        y_ref = aiter.gemm_a8w8_mxfp8(
            a_sh,
            b_sh,
            sa_sh,
            sb_sh,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_f8_4x2_s,
            splitk=sk,
        )
        y_got = aiter.gemm_a8w8_mxfp8(
            a_sh,
            b_sh,
            sa_sh,
            sb_sh,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_f8_4x2_pf,
            splitk=sk,
        )
        assert torch.equal(y_ref.view(torch.uint16), y_got.view(torch.uint16))

    knl_f4_4x2_pf = "_ZN5aiter49f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x2_ps_pf3E"
    knl_f4_4x4_pf = "_ZN5aiter49f4gemm_bf16_mxfp4_ABpreShuffle_256x256_4x4_ps_pf3E"
    for M, N, K, knl_f4_pf in [
        (1536, 4096, 2304, knl_f4_4x2_pf),
        (2560, 3072, 3072, knl_f4_4x2_pf),
        (1024, 4096, 2560, knl_f4_4x2_pf),
        (512, 40960, 2048, knl_f4_4x2_pf),
        (1024, 2048, 2304, knl_f4_4x4_pf),
    ]:
        a4 = shuffle_weight_f4(
            torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device=dev).view(
                dtypes.fp4x2
            )
        )
        b4 = shuffle_weight_f4(
            torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev).view(
                dtypes.fp4x2
            )
        )
        sa4 = shuffle_scale_f4(
            torch.randint(124, 130, (M, K // 32), dtype=torch.uint8, device=dev).view(
                dtypes.fp8_e8m0
            ),
            7,
        )
        sb4 = shuffle_scale_f4(
            torch.randint(124, 130, (N, K // 32), dtype=torch.uint8, device=dev).view(
                dtypes.fp8_e8m0
            ),
            7,
        )
        y4_ref = aiter.gemm_mxfp4_asm(
            a4, b4, sa4, sb4, dtype=dtypes.bf16, a_preshuffle=True, kernelName=knl_f4_s
        )
        y4_got = aiter.gemm_mxfp4_asm(
            a4,
            b4,
            sa4,
            sb4,
            dtype=dtypes.bf16,
            a_preshuffle=True,
            kernelName=knl_f4_pf,
        )
        assert torch.equal(y4_ref.view(torch.uint16), y4_got.view(torch.uint16))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
