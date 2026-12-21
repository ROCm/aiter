#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Build the Aiter wheel inside the build container, from /workspace.
# aiter-test.yaml runs it; the script is a build input, so editing it changes
# the build-input hash (aiter_build_input_hash.py).
#
# Environment:
#   AITER_CI_PREBUILD_KERNELS  PREBUILD_KERNELS for setup.py: 1 compiles the
#                              modules, 0 packages the ones already in aiter/jit
#   AITER_PREBUILD_MAX_JOBS    MAX_JOBS for setup.py
#   GPU_ARCHS                  target list
#   AITER_CI_IMAGE, AITER_CI_IMAGE_ID
#                              when set, record the build environment in
#                              .aiter-build-env.build.json (aiter_build_env.py)
# Writes dist/*.whl, .aiter-prebuild.log and .aiter-prebuild.env.
set -euo pipefail
cd /workspace
git -C /workspace rev-parse HEAD > /dev/null
shopt -s nullglob
rm -rf dist build aiter_meta ./*.egg-info
bash .github/scripts/aiter_wheel_build_deps.sh
if [ -n "${AITER_CI_IMAGE_ID:-}" ]; then
  python3 .github/scripts/aiter_build_env.py \
    --image "${AITER_CI_IMAGE}" --image-id "${AITER_CI_IMAGE_ID}" \
    --out .aiter-build-env.build.json > /dev/null ||
    echo "::warning::Could not record the build environment"
fi
echo "Prebuilding kernels with GPU_ARCHS: ${GPU_ARCHS}, PREBUILD_KERNELS: ${AITER_CI_PREBUILD_KERNELS}, and MAX_JOBS: ${AITER_PREBUILD_MAX_JOBS}"
export PREBUILD_KERNELS="${AITER_CI_PREBUILD_KERNELS}"
export MAX_JOBS="${AITER_PREBUILD_MAX_JOBS}"
export GPU_ARCHS="${GPU_ARCHS}"
prebuild_start=$(date +%s)
set +e
python setup.py bdist_wheel 2>&1 | tee .aiter-prebuild.log
build_status=${PIPESTATUS[0]}
set -e
prebuild_end=$(date +%s)
{
  echo "BUILD_STATUS=${build_status}"
  echo "PREBUILD_START=${prebuild_start}"
  echo "PREBUILD_END=${prebuild_end}"
} > .aiter-prebuild.env
if [ "${build_status}" -ne 0 ]; then
  exit "${build_status}"
fi
ls -lh dist/*.whl
