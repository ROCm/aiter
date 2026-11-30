# syntax=docker/dockerfile:1
#
# Standalone aiter + vLLM for MI350P. Build context unused.
#
# A/B: build twice from this file,
#   docker build -t vllm-aiter-main .                          # plain aiter main
#   docker build -t vllm-aiter-lamport --build-arg WITH_LAMPORT=1 .   # main + Lamport all-reduce branch
#
# Stages: aiter-src (clone, merge, submodule, pip) -> final (FlyDSL AOT, wheel,
# env). To debug the compile without rebuilding the source layers:
#   docker build --target aiter-src -t aiter-src .
#   docker run --rm -it aiter-src bash
# BuildKit cache mounts keep the CK/HIP object files across failed builds, so a
# retry only recompiles what failed or changed. Needs BuildKit (docker build's
# default on current Docker); `docker builder prune` clears the cache.

# Pinned: nightly of vLLM f2f9edcac3 (2026-11-23). Docker Hub keeps only ~2 weeks of
# nightly tags, so re-pin (and rebase the fork, see Dockerfile.vllm-fork) when this
# one disappears. Dockerfile.vllm-fork overlays a fork branch cut from this commit.
ARG BASE=vllm/vllm-openai-rocm:nightly-f2f9edcac30d128bc090a3c032e4ba125716a641
FROM ${BASE} AS aiter-src

# aiter main of 2026-11-24: the merge base of the Lamport branch below, so the
# baseline image and the Lamport image differ only by the Lamport branch's commits.
# Everything else (FlyDSL fused all-reduce + RMSNorm, PCIe ring all-reduce,
# FlyDSLQuickAllReduce, MI350P CU/XCD handling) is already in main.
ARG AITER_MAIN=a91a5ba2fbddb6fd77741ebc9b631d0ce6c6b512
ARG AITER_UPSTREAM=https://github.com/ROCm/aiter.git
ARG AITER_DIR=/opt/aiter

# 1 = merge the Lamport all-reduce branch, 0 = baseline (plain main).
ARG WITH_LAMPORT=0
# Tip of users/vpietila/flydsl-lamport-two-stage-all-reduce (2026-11-24): flagless
# two-stage all-reduce, Lamport handshake for ring/mesh/fused AR+RMSNorm,
# hierarchical quick-allreduce, re-tuned PCIe ladders. The branch is updated in
# place, so re-resolve the tip with
#   git ls-remote https://github.com/ROCm/aiter.git 'refs/heads/users/vpietila/flydsl-lamport-two-stage-all-reduce'
ARG B_LAMPORT=8a595a8e19e222af1f33ea1954045ee4aecd60b0
ARG B_LAMPORT_BRANCH=users/vpietila/flydsl-lamport-two-stage-all-reduce

# Merge commits need an identity; a clean image has none.
ENV GIT_AUTHOR_NAME="aiter mi350p build" \
    GIT_AUTHOR_EMAIL="aiter-mi350p@localhost" \
    GIT_COMMITTER_NAME="aiter mi350p build" \
    GIT_COMMITTER_EMAIL="aiter-mi350p@localhost"

# One remote: upstream ROCm. A forcing refspec, as the branch gets updated in place.
RUN git clone --no-checkout "${AITER_UPSTREAM}" "${AITER_DIR}" \
    && cd "${AITER_DIR}" \
    && git fetch -q origin "+refs/heads/${B_LAMPORT_BRANCH}:refs/remotes/origin/lamport" \
    && git checkout -q -B build "${AITER_MAIN}"

# One layer: the resulting SHA is recorded. A fast-forward when the branch sits
# on AITER_MAIN, a merge commit otherwise; a conflict stops the build.
RUN cd "${AITER_DIR}" \
    && if [ "${WITH_LAMPORT}" = "1" ]; then \
         git merge --no-edit "${B_LAMPORT}" ; \
       else echo "baseline: aiter main only"; fi \
    && git rev-parse HEAD | tee /opt/aiter-build-sha

# ck_tile comes from this submodule (jit/core.py points CK_DIR at it). Without
# it the build falls back to /opt/rocm's older copy and fails to compile.
RUN cd "${AITER_DIR}" && git submodule update --init --recursive \
    && test -d 3rdparty/composable_kernel/include/ck_tile

RUN cd "${AITER_DIR}" && pip install -r requirements.txt && pip install pyyaml


FROM aiter-src AS final

# 1 = Lamport branch merged (redeclared: ARGs do not cross stages), 0 = baseline.
ARG WITH_LAMPORT=0
ARG AITER_DIR=/opt/aiter

# Build parallelism for the AOT compile (FlyDSL kernels, then the CK/HIP modules).
# aiter sizes its worker pools from this ceiling, bounded by 0.8 x the CPUs and
# the free memory the builder sees (~0.5 GB per worker), so a smaller machine just
# gets fewer workers. To keep a shared host usable, lower it:
#   AITER_BUILD_JOBS=48 ./e2e.sh build   (or --build-arg AITER_BUILD_JOBS=48)
# These are ARGs, set per RUN below and not ENV: the build settings stay out of
# the runtime image, and changing them reruns only the compile steps.
ARG AITER_BUILD_JOBS=192

# Build options. The defaults are MI350P's. For MI350X:
#   --build-arg AITER_CU_NUM=256 --build-arg AITER_NUM_XCDS=8
ARG AITER_GPU_ARCH=gfx950
ARG AITER_CU_NUM=128
ARG AITER_NUM_XCDS=4

# Code generators run as subprocesses and `import aiter` for the XCD count. The
# base image ships its own, older aiter in site-packages, which they would find
# instead of /opt/aiter. Check up front that the merged tree is imported and
# yields the target's XCD count (MI350P: 4, MI350X: 8). The wheel build below sets the same PYTHONPATH and AITER_AOT_IMPORT.
RUN cd "${AITER_DIR}" \
    && PYTHONPATH="${AITER_DIR}" AITER_AOT_IMPORT=1 \
       GPU_ARCHS="${AITER_GPU_ARCH}" CU_NUM="${AITER_CU_NUM}" \
       python3 -c "import aiter; from aiter.jit.utils.build_targets import build_num_xcds as n; \
assert aiter.__file__.startswith('${AITER_DIR}/'), aiter.__file__; \
print('aiter from', aiter.__file__, '- XCDs:', n('${AITER_GPU_ARCH}')); \
assert n('${AITER_GPU_ARCH}') == ${AITER_NUM_XCDS}"

# FlyDSL AOT first, as its own layer: setup.py runs the same step again below and
# finds the kernels already in the cache, so a CK/HIP failure does not redo it.
RUN cd "${AITER_DIR}" \
    && AITER_MAX_JOBS="${AITER_BUILD_JOBS}" AITER_AOT_IMPORT=1 \
       GPU_ARCHS="${AITER_GPU_ARCH}" CU_NUM="${AITER_CU_NUM}" \
       python3 -c "from aiter.aot.flydsl.common import run_aot; run_aot('aiter/jit/flydsl_cache')"

# Installing as a wheel, the way vLLM's docker/Dockerfile.rocm_base does.
# PYTHONPATH over the pre-installed aiter would leave two trees, one shadowing
# the other. PREBUILD_KERNELS compiles kernels in rather than leaving them to
# JIT on first request.
# The cache mount holds ninja's object files; the built modules land in the layer.
# A failed build leaves blob.staging dirs behind, each with an "owner" marker
# (pid + hostname). BuildKit's hostname and low pids repeat between builds, so a
# new build would read the dead owner as live and refuse to generate: clear them.
RUN --mount=type=cache,target=/opt/aiter/aiter/jit/build \
    find /opt/aiter/aiter/jit/build -name 'blob.staging' -prune -exec rm -rf {} + \
    && cd "${AITER_DIR}" \
    && AITER_MAX_JOBS="${AITER_BUILD_JOBS}" PREBUILD_KERNELS=1 AITER_USE_SYSTEM_TRITON=1 \
       PYTHONPATH="${AITER_DIR}" AITER_AOT_IMPORT=1 \
       GPU_ARCHS="${AITER_GPU_ARCH}" CU_NUM="${AITER_CU_NUM}" \
    python3 setup.py bdist_wheel --dist-dir=dist \
    && ls -la dist/*.whl

# AITER_AOT_IMPORT, or importing aiter without a GPU dies in triton's arch_info.
RUN pip install --force-reinstall --no-deps "${AITER_DIR}"/dist/*.whl \
    && AITER_AOT_IMPORT=1 python3 -c "import aiter; print('aiter:', aiter.__file__)" \
    && AITER_AOT_IMPORT=1 python3 -c "from aiter.ops.flydsl import allreduce_policy; from aiter.dist.device_communicators.flydsl_backends import FlyDSLQuickAllReduce, FlyDSLAllReduceRMSNorm; print('flydsl allreduce + quick allreduce ok')" \
    && if [ "${WITH_LAMPORT}" = "1" ]; then \
         AITER_AOT_IMPORT=1 python3 -c "import aiter.ops.flydsl.kernels.comm.quick_allreduce_lamport, aiter.ops.flydsl.kernels.comm.quick_allreduce_hier; print('lamport kernels ok')"; \
       fi

# The target the kernels were built for: the tuned GEMM configs pick kernels by the
# GPU's CU count, and only the target's are compiled in, so an image built for
# another CU count fails at the first GEMM. e2e.sh check compares these with the
# GPUs. Derived images (Dockerfile.vllm-fork, Dockerfile.lm-eval) inherit them.
LABEL aiter.gpu_arch="${AITER_GPU_ARCH}" aiter.cu_num="${AITER_CU_NUM}" \
      aiter.num_xcds="${AITER_NUM_XCDS}"

# vLLM defaults this to False and then never calls aiter.
ENV VLLM_ROCM_USE_AITER=1 \
    VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
    HSA_NO_SCRATCH_RECLAIM=1 \
    SAFETENSORS_FAST_GPU=1

# Both images run the FlyDSL all-reduce path (main already has it); they differ
# only in the Lamport branch's kernels and ladders. The quantization setting is
# the same in both.
# 7168 is the DeepSeek V4 hidden size: the fused engines must be built before
# graph capture, or the fused path declines during capture.
ENV AITER_FLY_AR=1 \
    AITER_FLY_AR_LINK=pcie \
    AITER_FLY_AR_FUSED_HIDDENS=7168 \
    AITER_QUICK_REDUCE_QUANTIZATION=INT4

# Base image entrypoint is "vllm serve", which would swallow any command.
ENTRYPOINT []
WORKDIR /work
CMD ["vllm", "--help"]

# Last, so it does not invalidate the cached build layers. The nightly's
# vllm.__version__ carries no commit SHA, so record the BASE tag for
# Dockerfile.vllm-fork to check (ARGs do not cross stages: redeclared).
ARG BASE
RUN echo "${BASE}" > /opt/vllm-base-tag
