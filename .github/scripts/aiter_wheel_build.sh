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
#   AITER_CI_SKIP_BUILD_DEPS   1 when this long-lived build container already
#                              installed build dependencies during input hashing
#   AITER_CI_CHECK_CODEGEN     1: after a full build, check that it compiled
#                              what .aiter-codegen.json digests and that its
#                              compile commands name only hashed paths; on
#                              success, write .aiter-codegen.ok
# Writes dist/*.whl, .aiter-prebuild.log and .aiter-prebuild.env.
set -euo pipefail
cd /workspace
git -C /workspace rev-parse HEAD > /dev/null
shopt -s nullglob
rm -rf dist build aiter_meta ./*.egg-info .aiter-codegen.ok .aiter-codegen.txt
if [ "${AITER_CI_SKIP_BUILD_DEPS:-0}" = 1 ]; then
  echo "Skipping build dependency install; already prepared in this build container."
else
  bash .github/scripts/aiter_wheel_build_deps.sh
fi
if [ "${AITER_CI_PREBUILD_KERNELS}" = 1 ]; then
  # shellcheck source=.github/scripts/aiter_sccache_env.sh
  . .github/scripts/aiter_sccache_env.sh
  if [ "${AITER_USE_SCCACHE:-0}" = 1 ]; then
    HIPCC_COMPILE_FLAGS_APPEND="${HIPCC_COMPILE_FLAGS_APPEND:-} -DAITER_HIPCC_COMPILE_FLAGS_APPEND_SELFTEST=1" \
      python3 .github/scripts/aiter_hipcc_driver_selftest.py
  fi
fi
if [ -n "${AITER_CI_IMAGE_ID:-}" ]; then
  python3 .github/scripts/aiter_build_env.py \
    --image "${AITER_CI_IMAGE}" --image-id "${AITER_CI_IMAGE_ID}" \
    --out .aiter-build-env.build.json > /dev/null ||
    echo "::warning::Could not record the build environment"
fi
# The hash names the committed tree: nothing may have changed it since.
worktree_ok=1
if ! python3 .github/scripts/aiter_build_input_hash.py --check-worktree; then
  if [ "${AITER_CI_PREBUILD_KERNELS}" = 0 ]; then
    echo "::error::The work tree differs from the commit whose compiled modules were reused"
    exit 1
  fi
  worktree_ok=0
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
if [ "${AITER_USE_SCCACHE:-0}" = 1 ] && [ -n "${SCCACHE:-}" ]; then
  {
    echo
    echo "=== sccache stats ==="
    "${SCCACHE}" --show-stats || true
  } | tee .aiter-sccache-stats.txt | tee -a .aiter-prebuild.log
  "${SCCACHE}" --stop-server >/dev/null 2>&1 || true
  if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
    chown -R "${HOST_UID}:${HOST_GID}" "${AITER_SCCACHE_ROOT}" || true
  fi
  chmod -R a+rX "${AITER_SCCACHE_ROOT}" || true
fi
prebuild_end=$(date +%s)
{
  echo "BUILD_STATUS=${build_status}"
  echo "PREBUILD_START=${prebuild_start}"
  echo "PREBUILD_END=${prebuild_end}"
} > .aiter-prebuild.env
if [ "${build_status}" -ne 0 ]; then
  exit "${build_status}"
fi
if [ "${AITER_CI_CHECK_CODEGEN:-0}" = 1 ] && [ "${AITER_CI_PREBUILD_KERNELS}" = 1 ] && [ "${worktree_ok}" = 1 ]; then
  if {
    python3 .github/scripts/aiter_codegen_digest.py --check .aiter-codegen.json &&
      python3 .github/scripts/aiter_build_input_hash.py --check-ninja
  } > .aiter-codegen.txt 2>&1; then
    touch .aiter-codegen.ok
  fi
  cat .aiter-codegen.txt
fi
ls -lh dist/*.whl
