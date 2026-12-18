# Build from the AITER repository root. Keep the serving image's non-MoE overlays.
ARG BASE_IMAGE=amdsiloai/sglang:v0.5.23-rocm724-mi35x-20261116-53095-53097-53098-a7444-7949-8550-8650-8658-8673
FROM ${BASE_IMAGE}

COPY docs/dsv41_moe/sglang.patch docs/dsv41_moe/preflight.py /opt/dsv41_moe/
RUN cd /sgl-workspace/sglang && \
    git apply --check --include='python/*' /opt/dsv41_moe/sglang.patch && \
    git apply --include='python/*' /opt/dsv41_moe/sglang.patch

COPY aiter/fused_moe.py /sgl-workspace/aiter/aiter/
COPY aiter/ops/flydsl/moe_common.py aiter/ops/flydsl/moe_kernels.py /sgl-workspace/aiter/aiter/ops/flydsl/
COPY aiter/ops/flydsl/kernels/mfma_preshuffle_pipeline.py \
     aiter/ops/flydsl/kernels/moe_stage1_lds_ab.py \
     aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py \
     aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py \
     aiter/ops/flydsl/kernels/mxmoe_dispatcher.py \
     aiter/ops/flydsl/kernels/mxmoe_gemm_v2.py \
     /sgl-workspace/aiter/aiter/ops/flydsl/kernels/
COPY aiter/configs/model_configs/dsv41_fp8_tuned_fmoe.csv /sgl-workspace/aiter/aiter/configs/model_configs/

# The image's older CSV also has this exact row. Retain its 512/2048 entries.
RUN cd /sgl-workspace/aiter/aiter/configs/model_configs && \
    old=dsv41_attlas1120_tuned_fmoe.csv && \
    if [ -f "$old" ]; then \
        sed -i '/^gfx950,256,1024,5120,640,385,7,ActivationType\.Silu,torch\.bfloat16,torch\.float8_e4m3fn,torch\.float4_e2m1fn_x2,QuantType\.per_1x32,1,0,/d' "$old"; \
    fi

ENV SGLANG_USE_AITER=1 SGLANG_USE_AITER_MOE_GU_ITLV=1 SGLANG_MOE_PADDING=1 \
    SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY=2 \
    AITER_BF16_FP8_MOE_BOUND=0 AITER_FLYDSL_FORCE_REDUCE=0 AITER_FLYDSL_STAGE2_FP8=1 \
    AITER_DEVB_FUSED_S12=0 AITER_DEVB_S1FP8_EXACT=1 \
    AITER_DEVB_S1FP8_EXACT_KEYS=32/2/1,32/3/4,64/3/1 \
    AITER_MOE_SKIP_INTER_PAD=1 AITER_MOE_PREFILL_BM64=1