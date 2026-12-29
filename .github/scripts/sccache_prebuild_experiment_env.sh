#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Experimental sccache setup for manual prebuild validation only.

set -euo pipefail

case "${AITER_USE_SCCACHE:-0}" in
  1|true|TRUE|yes|YES|on|ON) ;;
  *)
    export AITER_USE_SCCACHE=0
    return 0 2>/dev/null || exit 0
    ;;
esac

case "$(uname -m)" in
  x86_64|amd64)
    _aiter_sccache_target="x86_64-unknown-linux-musl"
    ;;
  aarch64|arm64)
    _aiter_sccache_target="aarch64-unknown-linux-musl"
    ;;
  *)
    echo "::warning::sccache disabled: unsupported machine $(uname -m)"
    export AITER_USE_SCCACHE=0
    return 0 2>/dev/null || exit 0
    ;;
esac

: "${AITER_SCCACHE_VERSION:=v0.23.0}"
: "${AITER_SCCACHE_ROOT:=/workspace/.aiter-sccache-experiment}"
: "${SCCACHE_DIR:=${AITER_SCCACHE_ROOT}/cache}"
: "${SCCACHE_CACHE_SIZE:=2G}"

_aiter_sccache_bin_dir="${AITER_SCCACHE_ROOT}/bin/${AITER_SCCACHE_VERSION}/${_aiter_sccache_target}"
_aiter_sccache="${_aiter_sccache_bin_dir}/sccache"

mkdir -p "${_aiter_sccache_bin_dir}" "${SCCACHE_DIR}"

if [ ! -x "${_aiter_sccache}" ]; then
  _aiter_sccache_archive="sccache-${AITER_SCCACHE_VERSION}-${_aiter_sccache_target}.tar.gz"
  _aiter_sccache_url="https://github.com/mozilla/sccache/releases/download/${AITER_SCCACHE_VERSION}/${_aiter_sccache_archive}"
  _aiter_sccache_tmp="$(mktemp -d)"
  curl -fsSL --retry 3 --connect-timeout 30 \
    -o "${_aiter_sccache_tmp}/${_aiter_sccache_archive}" \
    "${_aiter_sccache_url}"
  tar -xzf "${_aiter_sccache_tmp}/${_aiter_sccache_archive}" -C "${_aiter_sccache_tmp}"
  _aiter_sccache_found="$(find "${_aiter_sccache_tmp}" -type f -name sccache -perm -111 | head -n 1)"
  if [ -z "${_aiter_sccache_found}" ]; then
    echo "::error::sccache archive did not contain an executable sccache"
    exit 1
  fi
  cp "${_aiter_sccache_found}" "${_aiter_sccache}"
  chmod +x "${_aiter_sccache}"
  rm -rf "${_aiter_sccache_tmp}"
fi

export SCCACHE="${_aiter_sccache}"
export SCCACHE_DIR
export SCCACHE_CACHE_SIZE
export SCCACHE_ERROR_LOG="${AITER_SCCACHE_ROOT}/sccache-error.log"
export AITER_USE_SCCACHE=1

"${SCCACHE}" --start-server >/dev/null 2>&1 || true
"${SCCACHE}" --zero-stats >/dev/null 2>&1 || true
echo "sccache experiment enabled: $("${SCCACHE}" --version), cache dir ${SCCACHE_DIR}"
