# syntax=docker/dockerfile:1
# Build from a clean git archive plus the pinned CK submodule (see README).
ARG BASE_IMAGE=amdsiloai/sglang:v0.5.23-rocm724-mi35x-20261116-53095-53097-53098-a7444-7949-8550-8650-8658-8673
FROM ${BASE_IMAGE}

COPY docs/dsv41_moe/sglang.patch docs/dsv41_moe/preflight.py /opt/dsv41_moe/
RUN cd /sgl-workspace/sglang && \
    git apply --check --include='python/*' /opt/dsv41_moe/sglang.patch && \
    git apply --include='python/*' /opt/dsv41_moe/sglang.patch

# The streaming branch needs newer JIT, registry, presort and reduction APIs.
# Keep one consistent source tree separate from the image's older AITER.
RUN python -m pip install --no-cache-dir --no-deps --target /opt/ds41-python flydsl==0.5.0
COPY aiter /opt/ds41-aiter/aiter
COPY csrc /opt/ds41-aiter/csrc
COPY hsa /opt/ds41-aiter/hsa
COPY gradlib /opt/ds41-aiter/gradlib
COPY 3rdparty/ck_helper /opt/ds41-aiter/3rdparty/ck_helper
COPY --from=ck / /opt/ds41-aiter/3rdparty/composable_kernel/
ENV PYTHONPATH=/opt/ds41-python:/opt/ds41-aiter:${PYTHONPATH} \
    AITER_META_DIR=/opt/ds41-aiter AITER_JIT_DIR=/opt/ds41-aiter/aiter/jit \
    CK_DIR=/opt/ds41-aiter/3rdparty/composable_kernel \
    OPUS_GEN_CO_DIR=/opt/ds41-aiter/csrc/opus_gemm/gen_co

# Select the serving backend and padded layout. AITER selects the eligible
# prefill kernels without changing the precision policy for other workloads.
ENV SGLANG_USE_AITER=1 SGLANG_USE_AITER_MOE_GU_ITLV=1 SGLANG_MOE_PADDING=1 \
    SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY=2