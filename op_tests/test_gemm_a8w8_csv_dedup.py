# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import textwrap

import pytest
import torch

from aiter.ops import gemm_op_a8w8


@pytest.fixture(autouse=True)
def _reset_caches():
    saved = (
        dict(gemm_op_a8w8._CKGEMM_CONFIG_CACHE),
        dict(gemm_op_a8w8._CKGEMM_HAS_GFX),
        dict(gemm_op_a8w8._GEMM_QUANT_TYPE_CACHE),
        dict(gemm_op_a8w8._GEMM_QUANT_TYPE_HAS_GFX),
    )
    gemm_op_a8w8._CKGEMM_CONFIG_CACHE.clear()
    gemm_op_a8w8._CKGEMM_HAS_GFX.clear()
    gemm_op_a8w8._GEMM_QUANT_TYPE_CACHE.clear()
    gemm_op_a8w8._GEMM_QUANT_TYPE_HAS_GFX.clear()
    gemm_op_a8w8.get_CKGEMM_config.cache_clear()
    gemm_op_a8w8.get_GEMM_config_with_quant_type.cache_clear()
    try:
        yield
    finally:
        gemm_op_a8w8._CKGEMM_CONFIG_CACHE.clear()
        gemm_op_a8w8._CKGEMM_CONFIG_CACHE.update(saved[0])
        gemm_op_a8w8._CKGEMM_HAS_GFX.clear()
        gemm_op_a8w8._CKGEMM_HAS_GFX.update(saved[1])
        gemm_op_a8w8._GEMM_QUANT_TYPE_CACHE.clear()
        gemm_op_a8w8._GEMM_QUANT_TYPE_CACHE.update(saved[2])
        gemm_op_a8w8._GEMM_QUANT_TYPE_HAS_GFX.clear()
        gemm_op_a8w8._GEMM_QUANT_TYPE_HAS_GFX.update(saved[3])
        gemm_op_a8w8.get_CKGEMM_config.cache_clear()
        gemm_op_a8w8.get_GEMM_config_with_quant_type.cache_clear()


@pytest.mark.parametrize("with_gfx", [True, False])
def test_get_ckgemm_config_dedups_by_lookup_key(tmp_path, with_gfx: bool):
    """Appended re-tuned rows sharing a lookup key must keep the latest row instead of crashing."""
    csv_path = tmp_path / "tuned.csv"
    if with_gfx:
        csv_path.write_text(
            textwrap.dedent("""\
                gfx,cu_num,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio
                gfx908,120,16,1024,4096,10,0,50.0,old_kernel,10.0,100.0,0.0
                gfx908,120,16,1024,4096,42,2,25.0,new_kernel,20.0,200.0,0.0
                gfx942,304,16,1024,4096,7,0,12.0,other_arch_kernel,40.0,400.0,0.0
            """)
        )
    else:
        csv_path.write_text(
            textwrap.dedent("""\
                cu_num,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio
                120,16,1024,4096,10,0,50.0,old_kernel,10.0,100.0,0.0
                120,16,1024,4096,42,2,25.0,new_kernel,20.0,200.0,0.0
                304,16,1024,4096,7,0,12.0,other_cu_kernel,40.0,400.0,0.0
            """)
        )

    cfg = gemm_op_a8w8.get_CKGEMM_config(
        16, 1024, 4096, tuned_file=str(csv_path), gfx="gfx908", cu_num=120
    )
    assert cfg is not None
    assert cfg["kernelId"] == 42
    assert cfg["splitK"] == 2
    assert cfg["kernelName"] == "new_kernel"

    other = gemm_op_a8w8.get_CKGEMM_config(
        16, 1024, 4096, tuned_file=str(csv_path), gfx="gfx942", cu_num=304
    )
    assert other is not None
    assert other["kernelId"] == 7


@pytest.mark.parametrize("with_gfx", [True, False])
def test_get_gemm_config_with_quant_type_dedups_by_lookup_key(
    tmp_path, monkeypatch, with_gfx: bool
):
    """Appended re-tuned rows sharing (gfx, cu_num, M, N, K, q_dtype_w) must keep the latest row."""
    csv_path = tmp_path / "tuned_qt.csv"
    if with_gfx:
        csv_path.write_text(
            textwrap.dedent("""\
                gfx,cu_num,M,N,K,q_dtype_w,kernelId,splitK,us,kernelName,tflops,bw,errRatio
                gfx908,120,16,1024,4096,torch.int8,10,0,50.0,old_i8_kernel,10.0,100.0,0.0
                gfx908,120,16,1024,4096,torch.int8,42,2,25.0,new_i8_kernel,20.0,200.0,0.0
                gfx908,120,16,1024,4096,torch.float8_e4m3fn,99,1,30.0,fp8_kernel,15.0,150.0,0.0
            """)
        )
    else:
        csv_path.write_text(
            textwrap.dedent("""\
                cu_num,M,N,K,q_dtype_w,kernelId,splitK,us,kernelName,tflops,bw,errRatio
                120,16,1024,4096,torch.int8,10,0,50.0,old_i8_kernel,10.0,100.0,0.0
                120,16,1024,4096,torch.int8,42,2,25.0,new_i8_kernel,20.0,200.0,0.0
                120,16,1024,4096,torch.float8_e4m3fn,99,1,30.0,fp8_kernel,15.0,150.0,0.0
            """)
        )

    monkeypatch.setattr(gemm_op_a8w8, "get_gfx", lambda: "gfx908")
    monkeypatch.setattr(gemm_op_a8w8, "get_cu_num", lambda: 120)

    cfg = gemm_op_a8w8.get_GEMM_config_with_quant_type(
        16, 1024, 4096, torch.int8, tuned_file=str(csv_path)
    )
    assert cfg is not None
    assert cfg["kernelId"] == 42
    assert cfg["splitK"] == 2
    assert cfg["kernelName"] == "new_i8_kernel"

    fp8_cfg = gemm_op_a8w8.get_GEMM_config_with_quant_type(
        16, 1024, 4096, torch.float8_e4m3fn, tuned_file=str(csv_path)
    )
    assert fp8_cfg is not None
    assert fp8_cfg["kernelId"] == 99
