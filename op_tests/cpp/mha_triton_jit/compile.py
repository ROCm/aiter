# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Compile the Triton specialization used by the native Whisper launcher."""

import os
import struct
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

os.environ["AITER_TRITON_ONLY"] = "1"

from aiter.ops.triton._triton_kernels.attention.mha import _attn_fwd
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir


@triton.jit(
    repr=make_kernel_repr(
        "whisper_encoder_attention",
        ("HEADS", "NUM_XCD", "BLOCK_M", "BLOCK_N", "PRELOAD_V"),
    )
)
def whisper_encoder_attention(
    q,
    k,
    v,
    out,
    seq,
    batch,
    scale,
    HEADS: tl.constexpr,
    NUM_XCD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PRELOAD_V: tl.constexpr,
):
    seq_stride: tl.constexpr = HEADS * 64
    batch_stride = seq * seq_stride
    _attn_fwd(
        q_ptr=q,
        k_ptr=k,
        v_ptr=v,
        descale_q_ptr=None,
        descale_k_ptr=None,
        descale_v_ptr=None,
        out_ptr=out,
        alibi_slopes_ptr=None,
        s_dmask_ptr=None,
        softmax_lse_ptr=None,
        sink_ptr=None,
        stride_qz_in=batch_stride,
        stride_qh_in=64,
        stride_qm_in=seq_stride,
        stride_qk_in=1,
        stride_kz_in=batch_stride,
        stride_kh_in=64,
        stride_kn_in=seq_stride,
        stride_kk_in=1,
        stride_vz_in=batch_stride,
        stride_vh_in=64,
        stride_vn_in=seq_stride,
        stride_vk_in=1,
        stride_descale_q_z_in=0,
        stride_descale_k_z_in=0,
        stride_descale_v_z_in=0,
        stride_oz_in=batch_stride,
        stride_oh_in=64,
        stride_om_in=seq_stride,
        stride_on_in=1,
        stride_alibi_z_in=0,
        stride_alibi_h_in=0,
        stride_sd_z_in=0,
        stride_sd_h_in=0,
        stride_sd_m_in=0,
        stride_sd_n_in=0,
        stride_lse_z_in=0,
        stride_lse_h_in=0,
        stride_lse_m_in=0,
        sm_scale=scale,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        dropout_p=0.0,
        philox_seed=0,
        philox_offset_base_in=0,
        SEQLEN_Q=seq,
        SEQLEN_K=seq,
        IS_CAUSAL=False,
        NUM_Q_HEADS=HEADS,
        NUM_K_HEADS=HEADS,
        PRELOAD_V=PRELOAD_V,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_DMODEL=64,
        BLOCK_DMODEL_POW2=64,
        BLOCK_DMODEL_PE=0,
        RETURN_SCORES=False,
        ENABLE_DROPOUT=False,
        IS_FP8=False,
        FP8_MAX=0.0,
        VARLEN=False,
        BATCH=batch,
        NUM_XCD=NUM_XCD,
        SWIZZLE="default",
        USE_INT64_STRIDES=False,
        ENABLE_SINK=False,
        SLIDING_WINDOW=0,
        HEAD_STRIDE_ALIGNED_8=True,
    )


def compile_kernel(arch, warp_size, heads, xcds, config):
    constants = {
        "HEADS": heads,
        "NUM_XCD": xcds,
        "BLOCK_M": config["BLOCK_M"],
        "BLOCK_N": config["BLOCK_N"],
        "PRELOAD_V": config["PRELOAD_V"],
    }
    source = ASTSource(
        fn=whisper_encoder_attention,
        signature={
            "q": "*fp16",
            "k": "*fp16",
            "v": "*fp16",
            "out": "*fp16",
            "seq": "i32",
            "batch": "i32",
            "scale": "fp32",
            **dict.fromkeys(constants, "constexpr"),
        },
        constexprs=constants,
        attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},
    )
    return triton.compile(
        source,
        target=GPUTarget("hip", arch, warp_size),
        options={
            **{key: value for key, value in config.items() if key not in constants},
            "enable_fp_fusion": True,
        },
    )


def main():
    arch, wave, heads, xcds, output_path = sys.argv[1:]
    # The compile worker must use the caller's GPU target, even on mixed systems.
    directory = resolve_config_dir(
        "attention", "MHA", backend="triton", arch=arch, cu_num=None
    )
    data = load_config_json(f"{directory}/DEFAULT.json", required=False)
    forward = (data or {}).get("fwd", {})
    config = next(
        (
            forward[key]
            for key in ("fp16_noncausal_head64", "small_head", "default")
            if key in forward
        ),
        None,
    )
    if config is None:
        print(f"No AITER native MHA FP16 head-64 config for {arch}", file=sys.stderr)
        return 78

    kernel = compile_kernel(arch, int(wave), int(heads), int(xcds), config)
    metadata = kernel.metadata
    if any(
        getattr(metadata, field, 0)
        for field in ("global_scratch_size", "profile_scratch_size")
    ):
        raise RuntimeError(
            "The native launcher requires a Triton kernel without scratch buffers"
        )
    name = kernel.name.encode("ascii")
    header = struct.pack(
        "<5I",
        0x574A4954,
        metadata.shared,
        config["BLOCK_M"],
        metadata.num_warps * int(wave),
        len(name),
    )
    output = Path(output_path)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        path = Path(temp.name)
        try:
            temp.write(header)
            temp.write(name)
            temp.write(kernel.asm["hsaco"])
            temp.close()
            os.replace(path, output)
        finally:
            path.unlink(missing_ok=True)
    print(
        f"AITER Triton compiler invoked for {arch}, heads={heads}, xcds={xcds}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
