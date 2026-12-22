# SPDX-License-Identifier: MIT
"""Check the MI355X candidate image and real tuning table, without a checkpoint."""

import inspect
import os
from importlib.metadata import version
from pathlib import Path

import aiter.fused_moe as fm
from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl.kernels.moe_reduce import compile_moe_reduction
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import fp8out_row_bytes
from aiter.ops.flydsl.moe_common import (
    GateMode,
    use_exact_fp8_epilogue,
    use_prefill_partial_m,
)
from sglang.kernels.ops.moe import moe_sorting_small as small
from sglang.srt.layers.moe.moe_runner.aiter import AiterRunnerCore
from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables


def main():
    print("AITER:", fm.__file__)
    print("SGLang:", inspect.getfile(AiterRunnerCore), small.__file__)
    print("FlyDSL:", version("flydsl"), "Torch:", version("torch"))
    if not __debug__:
        raise RuntimeError("Run without python -O so checks are enabled")
    assert version("flydsl") == "0.5.0", "Use the streaming branch's FlyDSL pin"
    if Path("/opt/ds41-aiter").is_dir():
        assert Path(fm.__file__).resolve().is_relative_to("/opt/ds41-aiter")
    import aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common as mixed

    print("Stage 2 source:", mixed.__file__)
    assert "cshuffle_nlane = min(32, body_tile_n // 8)" in inspect.getsource(
        mixed.compile_mixed_moe_gemm2_common
    ), "Check that the upstream BN128 route scale fix is present"
    assert "streaming_loads" in inspect.signature(compile_moe_reduction).parameters
    assert os.getenv("SGLANG_USE_AITER") == "1", "Select the AITER backend in SGLang"
    # ModelRunner can set AITER_CONFIG_FMOE even when the launcher didn't.
    install_aiter_tuned_tables()
    print("MoE table:", fm.AITER_CONFIGS.AITER_CONFIG_FMOE_FILE)
    assert "supports_a8w4_intermediate_pad" in inspect.getsource(AiterRunnerCore.run)
    assert "SCATTER_FROM_QUANT" in inspect.getsource(small._run_small_sort)
    assert small.apply_aiter_small_moe_sort_patch(), "Small-sort hook not installed"
    assert use_exact_fp8_epilogue(32, 3, 4, prefill=True)
    assert use_exact_fp8_epilogue(64, 3, 1, prefill=True)

    bm64 = os.getenv("AITER_MOE_PREFILL_BM64", "1") == "1"
    shapes = [(1024, 64 if bm64 else 32), (128, 32)]
    replay_v2 = os.getenv("AITER_MOE_PREFILL_V2_128", "1") == "1"
    long_prefill = os.getenv("AITER_MOE_PREFILL_16K", "1") == "1"
    assert (
        fm.supports_a8w4_intermediate_pad(16384, 5120, 640, 576, 385, 7) is long_prefill
    )
    if long_prefill:
        shapes.append((16384, 64))
    assert not fm.supports_a8w4_intermediate_pad(16383, 5120, 640, 576, 385, 7)
    fp8_defaults = set()
    for rows, bm in shapes:
        lds_ab = (
            rows == 1024 and bm64 and os.getenv("AITER_MOE_PREFILL_S1_LDS_AB") == "1"
        )
        v2_128 = rows == 128 and replay_v2
        assert fm.supports_a8w4_intermediate_pad(
            rows, 5120, 640, 576, 385, 7
        ), "Check gfx950, 256 CUs and that padding skip is not disabled"
        meta = fm.get_2stage_cfgs(
            token=rows,
            model_dim=5120,
            inter_dim=640,
            expert=385,
            topk=7,
            dtype=dtypes.bf16,
            q_dtype_a=dtypes.fp8,
            q_dtype_w=dtypes.fp4x2,
            q_type=QuantType.per_1x32,
            use_g1u1=True,
            activation=ActivationType.Silu,
            doweight_stage1=False,
            hidden_pad=0,
            intermediate_pad=64,
            gate_mode=GateMode.INTERLEAVE,
            gate_up_interleave=True,
            opus_weights_shuffled=True,
            input_dtype=dtypes.bf16,
            swiglu_limit=10.0,
            prefer_prefill_bm64=rows == 1024 and bm64,
            prefer_prefill_lds_ab=lds_ab,
            prefer_prefill_v2_128=v2_128,
            prefer_prefill_16k=rows == 16384,
        )
        assert not meta.run_1stage and meta.block_m == bm, (rows, meta)
        s1, s2 = meta.stage1.keywords, meta.stage2.keywords
        assert s1.get("skip_m_tail", False) is (bm == 64 and not lds_ab), (rows, s1)
        short = s1["skip_m_tail"] and use_prefill_partial_m()
        extent = f"{bm // 2}/{bm}" if short else str(bm)
        print(f"{rows} rows: {s1['kernelName']} / {s2['kernelName']} (S1 M={extent})")
        assert meta.skip_inter_quant is (rows != 128 or v2_128)
        assert s1["prefill_fp8"] is (bm == 64 or v2_128)
        assert s2.get("prefill_fp8", False) is s1["prefill_fp8"]
        if s1["prefill_fp8"]:
            fp8_defaults.add(rows)
        assert s2.get("weighted_fp8_s8", False) is (v2_128 or rows == 16384)
        if meta.skip_inter_quant:
            assert meta.fuse_quant == s1["out_dtype"] == "fp8"
            assert s1["stage2_skips_inter_pad"]
            assert s2["kernelName"].startswith("flydsl_moe2_layout_afp8_")
        assert s1["inter_dim_pad"] == s2["inter_dim_pad"] == 64
        s1_tile = "64x256x128" if lds_ab else f"{bm}x128x256"
        assert f"_t{s1_tile}_" in s1["kernelName"]
        assert f"_t{bm}x256x128_" in s2["kernelName"]
    for rows, legacy in (
        (128, not replay_v2),
        (1024, False),
        (16384, not long_prefill),
        (32768, True),
    ):
        if not fm._flydsl_stage2_fp8_enabled(prefill=rows in fp8_defaults):
            continue
        pitch = (
            fp8out_row_bytes(5120, scale_blk=8, pitch_align=0)
            if rows != 1024
            else fp8out_row_bytes(5120)
        )
        size = rows * 7 * pitch
        streaming = fm._use_streaming_reduce_loads(size, True, legacy=legacy)
        print(f"FP8 policy: {rows} rows, {size / 2**20:.2f} MiB, streaming={streaming}")
    print("PASS: candidate metadata selected. Verify actual launches in the trace.")


if __name__ == "__main__":
    main()
