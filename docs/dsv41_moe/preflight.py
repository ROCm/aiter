# SPDX-License-Identifier: MIT
"""Check the MI355X candidate image and real tuning table, without a checkpoint."""

import inspect
import os
from importlib.metadata import version

import aiter.fused_moe as fm
from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl.moe_common import (
    GateMode,
    use_exact_fp8_epilogue,
    use_prefill_partial_m,
)
from sglang.kernels.ops.moe import moe_sorting_small as small
from sglang.srt.layers.moe.moe_runner.aiter import AiterRunnerCore


def main():
    print("AITER:", fm.__file__)
    print("SGLang:", inspect.getfile(AiterRunnerCore), small.__file__)
    print("FlyDSL:", version("flydsl"), "Torch:", version("torch"))
    if not __debug__:
        raise RuntimeError("Run without python -O so checks are enabled")
    assert version("flydsl") == "0.4.0", "Use the specified baseline image"
    for key in (
        "SGLANG_USE_AITER",
        "AITER_FLYDSL_STAGE2_FP8",
        "AITER_MOE_PREFILL_BM64",
    ):
        assert os.getenv(key) == "1", f"Set {key}=1 before starting the worker"
    assert not os.getenv("AITER_CONFIG_FMOE"), "Unset AITER_CONFIG_FMOE"
    assert "supports_a8w4_intermediate_pad" in inspect.getsource(AiterRunnerCore.run)
    assert "SCATTER_FROM_QUANT" in inspect.getsource(small._run_small_sort)
    assert small.apply_aiter_small_moe_sort_patch(), "Small-sort hook not installed"
    assert use_exact_fp8_epilogue(32, 3, 4) and use_exact_fp8_epilogue(64, 3, 1)

    for rows, bm in ((1024, 64), (128, 32)):
        lds_ab = rows == 1024 and os.getenv("AITER_MOE_PREFILL_S1_LDS_AB") == "1"
        v2_128 = rows == 128 and os.getenv("AITER_MOE_PREFILL_V2_128", "1") == "1"
        assert fm.supports_a8w4_intermediate_pad(
            rows, 5120, 640, 576, 385, 7
        ), "Check gfx950, 256 CUs and AITER_MOE_SKIP_INTER_PAD=1"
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
            prefer_prefill_bm64=rows == 1024,
            prefer_prefill_lds_ab=lds_ab,
            prefer_prefill_v2_128=v2_128,
        )
        assert not meta.run_1stage and meta.block_m == bm, (rows, meta)
        s1, s2 = meta.stage1.keywords, meta.stage2.keywords
        assert s1["skip_m_tail"] is (rows == 1024 and not lds_ab)
        short = s1["skip_m_tail"] and use_prefill_partial_m()
        extent = f"{bm // 2}/{bm}" if short else str(bm)
        print(f"{rows} rows: {s1['kernelName']} / {s2['kernelName']} (S1 M={extent})")
        assert meta.skip_inter_quant is (rows == 1024 or v2_128)
        assert s2.get("weighted_fp8_s8", False) is v2_128
        if meta.skip_inter_quant:
            assert meta.fuse_quant == s1["out_dtype"] == "fp8"
            assert s1["stage2_skips_inter_pad"]
            assert s2["kernelName"].startswith("flydsl_moe2_layout_afp8_")
        assert s1["inter_dim_pad"] == s2["inter_dim_pad"] == 64
        s1_tile = "64x256x128" if lds_ab else f"{bm}x128x256"
        assert f"_t{s1_tile}_" in s1["kernelName"]
        assert f"_t{bm}x256x128_" in s2["kernelName"]
    print("PASS: candidate metadata selected. Verify actual launches in the trace.")


if __name__ == "__main__":
    main()
