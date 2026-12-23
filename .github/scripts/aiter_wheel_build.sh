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
#   AITER_CI_AUDIT_READS       1: log the repository files Python reads during
#                              a full build (aiter_build_read_audit.py) and
#                              check that all are hashed; on success, write
#                              .aiter-build-reads.ok
# Writes dist/*.whl, .aiter-prebuild.log and .aiter-prebuild.env.
set -euo pipefail
cd /workspace
git -C /workspace rev-parse HEAD > /dev/null
shopt -s nullglob
rm -rf dist build aiter_meta ./*.egg-info .aiter-build-reads .aiter-build-reads.ok .aiter-build-reads.txt
bash .github/scripts/aiter_wheel_build_deps.sh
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
audit_pths=()
if [ "${AITER_CI_AUDIT_READS:-0}" = 1 ] && [ "${AITER_CI_PREBUILD_KERNELS}" = 1 ]; then
  # Load the read audit into every Python process of the build (setup.py,
  # the code generators and their children) through a .pth file. The .pth
  # passes the log directory itself, so a child with a trimmed environment
  # is audited too.
  audit_dir="$(mktemp -d)"
  cp .github/scripts/aiter_build_read_audit.py "${audit_dir}/"
  mkdir -p .aiter-build-reads
  for py in python python3; do
    command -v "${py}" > /dev/null || continue
    pth="$("${py}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/aiter_build_read_audit.pth"
    case " ${audit_pths[*]} " in *" ${pth} "*) continue ;; esac
    if echo "import sys; sys.path.append('${audit_dir}'); import aiter_build_read_audit as a; a.start('/workspace/.aiter-build-reads', '/workspace')" > "${pth}"; then
      audit_pths+=("${pth}")
    else
      echo "::warning::Could not install the read audit for ${py}"
      worktree_ok=0
    fi
  done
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
if [ "${#audit_pths[@]}" -gt 0 ]; then
  rm -f "${audit_pths[@]}"
fi
if [ "${build_status}" -ne 0 ]; then
  exit "${build_status}"
fi
if [ "${#audit_pths[@]}" -gt 0 ] && [ "${worktree_ok}" = 1 ]; then
  if python3 .github/scripts/aiter_build_input_hash.py --check-reads .aiter-build-reads > .aiter-build-reads.txt 2>&1; then
    touch .aiter-build-reads.ok
  fi
  cat .aiter-build-reads.txt
fi
ls -lh dist/*.whl
