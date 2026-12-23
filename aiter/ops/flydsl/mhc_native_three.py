# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete HIP30-compatible MHC for the three captured no-post eager shapes.

The caller is mega_mhc after its normal tensor validation and scratch selection.
The lower keeps the native 31-argument host interface, 30-field device record,
workspace capacity, in-place residual alias and output layouts. All three
shapes use a single complete GPU kernel; only the internal tail schedule differs.
"""

from .kernels.mhc_native_three import CASES, HIDDEN, TILE, build_native_three
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg


def launch_main_hip(
    residual_out,
    post_out,
    comb_out,
    layer_input,
    quant_out,
    quant_scale,
    next_pre,
    residual,
    fn_packed,
    hc_scale,
    hc_base,
    pre_mix,
    sublayer_out,
    post_mix,
    comb_mix,
    norm_weight,
    partials,
    counters,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult,
    norm_eps,
    sinkhorn_repeat,
    split_k,
    has_post,
    identity_pre,
    variant,
    mxfp8,
    res_preshuffle,
    scale_row_major,
):
    rows, streams, hidden = residual.shape
    assert rows in CASES and streams == 4 and hidden == HIDDEN
    assert sinkhorn_repeat == 20 and split_k == 1 and variant == 19
    assert not has_post and not identity_pre and not res_preshuffle
    assert mxfp8 and scale_row_major
    assert residual_out.data_ptr() == residual.data_ptr()
    native_tail = rows != 11008
    # Match main's LARGE_VARIANT body boundary on the validated 256-CU device.
    # The tail0 specialization still receives the unchanged native ABI value.
    tail_token0 = rows // (TILE * 256) * (TILE * 256) if native_tail else rows
    launcher = build_native_three(residual.device.index, native_tail=native_tail)
    _run_compiled(
        launcher,
        ptr_arg(residual),
        ptr_arg(sublayer_out),
        ptr_arg(post_mix),
        ptr_arg(comb_mix),
        ptr_arg(pre_mix),
        ptr_arg(fn_packed),
        rows,
        split_k,
        ptr_arg(residual_out),
        ptr_arg(post_out),
        ptr_arg(comb_out),
        ptr_arg(layer_input),
        ptr_arg(next_pre),
        ptr_arg(hc_scale),
        ptr_arg(hc_base),
        ptr_arg(norm_weight),
        ptr_arg(partials),
        ptr_arg(counters),
        hidden,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(hc_post_mult),
        float(norm_eps),
        sinkhorn_repeat,
        tail_token0,
        ptr_arg(quant_out),
        ptr_arg(quant_scale),
        1,
        0,
        current_stream_arg(residual.device),
    )
