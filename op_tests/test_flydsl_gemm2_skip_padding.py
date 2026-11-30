# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Layout-v2 MXFP4 GEMM2 must skip the sorted-layout padding groups.

``moe_sorting`` pads every expert's routes to whole ``SBM`` blocks with the
sentinel id ``M`` and puts the valid rows first.  A 16-row MFMA group whose
first sorted id is the sentinel therefore holds no route, and the skip kernel
must omit its MFMAs.  This case builds such a layout by hand (topk=1, so every
output element is written by exactly one CTA) and checks that the skip-on
result is bit-identical to the stock kernel and within the reference tolerance.

Run:
    pytest op_tests/test_flydsl_gemm2_skip_padding.py -q
"""

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx

TOKENS, NE, SBM, MODEL_DIM, INTER_DIM = 128, 4, 128, 128, 384


def _sorted_buffers():
    """Each token goes to expert t // (TOKENS/NE); blocks padded with the sentinel."""
    ids, eids = [], []
    per = TOKENS // NE
    for e in range(NE):
        routes = list(range(e * per, (e + 1) * per))
        ids += routes + [TOKENS | (1 << 24)] * (SBM - per)
        eids.append(e)
    dev = "cuda"
    sorted_ids = torch.tensor(ids, dtype=torch.int32, device=dev)
    cumsum = torch.tensor([len(ids), TOKENS], dtype=torch.int32, device=dev)
    return (
        sorted_ids,
        torch.tensor(eids, dtype=torch.int32, device=dev),
        cumsum,
        torch.ones(len(ids), dtype=torch.float32, device=dev),
    )


def _rule(**overrides):
    pytest.importorskip("flydsl")
    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import (
        _skip_sort_padding_enabled,
    )

    routes = 8192 * 6
    args = {
        "a_dtype": "fp8",
        "b_dtype": "fp4",
        "out_dtype": "bf16",
        "epilog": "atomic",
        "BM": 128,
        "BN": 256,
        "SBM": 128,
        "BK": 128,
        "M_logical": 8192,
        "max_sorted": routes + 384 * (SBM - 1),
        "topk": 6,
        "persist": False,
        "bias": None,
        "is_ep": False,
        "n_sorted_padded": None,
    }
    args.update(overrides)
    return _skip_sort_padding_enabled(**args)


def test_skip_sort_padding_rule():
    assert _rule()
    # Decode/short prefill, other tiles and layouts, and the other epilogs keep
    # the stock launch.
    assert not _rule(M_logical=2047)
    assert not _rule(BN=512)
    assert not _rule(BK=256)
    assert not _rule(BM=64, SBM=64)
    assert not _rule(epilog="reduce")
    assert not _rule(persist=True)
    assert not _rule(bias=object())
    assert not _rule(out_dtype="fp8")
    assert not _rule(topk=17)
    assert not _rule(n_sorted_padded=1 << 20)
    # Less than an eighth of the capacity free, or an unaligned capacity.
    assert not _rule(max_sorted=(8192 * 6 + 127) // 128 * 128 + 128)
    assert not _rule(max_sorted=8192 * 6 + 384 * (SBM - 1) + 1)

    # A tuned row pins the skip on/off with a trailing _skippad / _noskip
    # token; the bare name keeps the automatic rule.
    from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel

    base = "flydsl_moe2_layout_afp8_wfp4_bf16_t128x256x128_atomic_nt_sbm128"
    assert parse_flydsl_v2_gemm2_kernel(base)["skip_sort_padding"] is None
    assert parse_flydsl_v2_gemm2_kernel(base + "_skippad")["skip_sort_padding"] is True
    assert parse_flydsl_v2_gemm2_kernel(base + "_noskip")["skip_sort_padding"] is False


@pytest.mark.skipif(get_gfx() != "gfx950", reason="gfx950 + FlyDSL required")
def test_mxfp4_gemm2_skips_padding_groups():
    from aiter import QuantType, dtypes
    from aiter.fused_moe import torch_moe_stage2
    from aiter.ops.flydsl.kernels import mxmoe_dispatcher
    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import mxfp4_moe_gemm2
    from aiter.ops.quant import (
        mxfp4_moe_sort_fwd,
        per_1x32_f4_quant,
        per_1x32_f8_scale_f8_quant,
    )
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
    from aiter.test_common import checkAllclose
    from aiter.utility import fp4_utils

    torch.manual_seed(123)
    torch.cuda.manual_seed(123)
    sorted_ids, eids, cumsum, weights = _sorted_buffers()
    rows = sorted_ids.numel()
    ids = (sorted_ids & 0x00FFFFFF).long()
    valid = ids < TOKENS
    assert (~valid).any(), "the layout has no expert padding to skip"

    a2 = torch.randn((TOKENS, 1, INTER_DIM), dtype=torch.bfloat16, device="cuda") / 4
    w1 = torch.zeros(
        (NE, INTER_DIM * 2, MODEL_DIM), dtype=torch.bfloat16, device="cuda"
    )
    w2 = (
        torch.randn((NE, MODEL_DIM, INTER_DIM), dtype=torch.bfloat16, device="cuda") / 4
    )
    a2_q, a2_scale = per_1x32_f8_scale_f8_quant(
        a2, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    w1_q, _ = per_1x32_f4_quant(w1, quant_dtype=dtypes.fp4x2)
    w2_q, w2_scale = per_1x32_f4_quant(w2, quant_dtype=dtypes.fp4x2)
    w1_q = w1_q.view(NE, INTER_DIM * 2, MODEL_DIM // 2)
    w2_q = w2_q.view(NE, MODEL_DIM, INTER_DIM // 2)
    w2_shuffled = shuffle_weight_a16w4(w2_q, 16, False)
    w2_scale_shuffled = shuffle_scale_a16w4(w2_scale, NE, False)

    # The activation rows in the sort's order; the padding rows are zeroed.
    a2_sorted = a2_q.view(TOKENS, INTER_DIM)[ids.clamp(max=TOKENS - 1)].clone()
    a2_sorted.view(torch.uint8)[~valid] = 0
    a2_scale_sorted = mxfp4_moe_sort_fwd(
        a2_scale,
        sorted_ids=sorted_ids,
        num_valid_ids=cumsum,
        token_num=TOKENS,
        cols=INTER_DIM,
    )

    outs = []
    for flag in (False, True):
        out = torch.zeros((TOKENS, MODEL_DIM), dtype=torch.bfloat16, device="cuda")
        mxfp4_moe_gemm2(
            inter_sorted_quant=a2_sorted,
            inter_sorted_shuffled_scale=a2_scale_sorted,
            w2_u8=w2_shuffled,
            w2_scale_u8=w2_scale_shuffled,
            sorted_expert_ids=eids,
            cumsum_tensor=cumsum,
            sorted_token_ids=sorted_ids,
            sorted_weights=weights,
            out=out,
            M_logical=TOKENS,
            max_sorted=rows,
            NE=NE,
            D_HIDDEN=MODEL_DIM,
            D_INTER=INTER_DIM,
            topk=1,
            BM=128,
            BN=128,
            BK=128,
            use_nt=True,
            a_dtype="fp8",
            epilog="atomic",
            SBM=128,
            persist=False,
            skip_sort_padding=flag,
        )
        torch.cuda.synchronize()
        outs.append(out.clone())

    # The skip-on launch must be the compiled _skippad kernel.
    assert any(key[-1] is True for key in mxmoe_dispatcher.G2_CACHE)
    # topk=1: one CTA writes each output element, so the two arms are bit-equal.
    assert torch.equal(outs[0], outs[1])

    # Reference from the dequantized operands (token -> expert t // per).
    a2_dequant = (
        a2_q.float().view(TOKENS, 1, INTER_DIM // 32, 32)
        * fp4_utils.e8m0_to_f32(a2_scale).view(TOKENS, 1, INTER_DIM // 32, 1)
    ).view(TOKENS, 1, INTER_DIM)
    per = TOKENS // NE
    topk_ids = (torch.arange(TOKENS, device="cuda") // per).view(TOKENS, 1).int()
    ref = torch_moe_stage2(
        a2_dequant,
        w1_q,
        w2_q,
        torch.ones((TOKENS, 1), dtype=torch.float32, device="cuda"),
        topk_ids,
        dtype=torch.bfloat16,
        quant_type=QuantType.per_1x32,
        w2_scale=w2_scale,
        a2_scale=None,
        doweight=True,
    )
    err = checkAllclose(
        ref.float(), outs[1].float(), msg="v2_stage2_skip_padding", atol=1.0, rtol=0.05
    )
    assert err == 0 or err <= 0.05


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
