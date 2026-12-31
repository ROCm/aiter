#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Source this inside the Aiter build container before running setup.py.
#
# It enables sccache for HIP compile commands only. The build still runs the
# normal PREBUILD_KERNELS=1 path; sccache may only replace matching object-file
# compilations whose source, headers, flags, compiler and target arch match.

set -euo pipefail

_aiter_sccache_disable() {
  echo "::warning::sccache disabled: $*"
  export AITER_USE_SCCACHE=0
}

case "${AITER_USE_SCCACHE:-1}" in
  1|true|TRUE|yes|YES|on|ON) ;;
  *)
    export AITER_USE_SCCACHE=0
    return 0 2>/dev/null || exit 0
    ;;
esac

if [ "$(uname -s)" != "Linux" ]; then
  _aiter_sccache_disable "unsupported OS $(uname -s)"
  return 0 2>/dev/null || exit 0
fi

case "$(uname -m)" in
  x86_64|amd64)
    _aiter_sccache_target="x86_64-unknown-linux-musl"
    ;;
  aarch64|arm64)
    _aiter_sccache_target="aarch64-unknown-linux-musl"
    ;;
  *)
    _aiter_sccache_disable "unsupported machine $(uname -m)"
    return 0 2>/dev/null || exit 0
    ;;
esac

: "${AITER_SCCACHE_VERSION:=v0.23.0}"
: "${AITER_SCCACHE_ROOT:=/workspace/.aiter-sccache}"
: "${SCCACHE_DIR:=${AITER_SCCACHE_ROOT}/cache}"
: "${SCCACHE_CACHE_SIZE:=2G}"

_aiter_sccache_bin_dir="${AITER_SCCACHE_ROOT}/bin/${AITER_SCCACHE_VERSION}/${_aiter_sccache_target}"
_aiter_sccache="${_aiter_sccache_bin_dir}/sccache"

export SCCACHE="${_aiter_sccache}"
export SCCACHE_DIR
export SCCACHE_CACHE_SIZE
export SCCACHE_ERROR_LOG="${AITER_SCCACHE_ROOT}/sccache-error.log"
export AITER_USE_SCCACHE=1
export AITER_SCCACHE_VERSION

if [ "${AITER_SCCACHE_CONFIG_ONLY:-0}" = 1 ]; then
  echo "sccache configured: ${SCCACHE}, cache dir ${SCCACHE_DIR}, cache size ${SCCACHE_CACHE_SIZE}"
  return 0 2>/dev/null || exit 0
fi

mkdir -p "${_aiter_sccache_bin_dir}" "${SCCACHE_DIR}"

if [ ! -x "${_aiter_sccache}" ]; then
  _aiter_sccache_archive="sccache-${AITER_SCCACHE_VERSION}-${_aiter_sccache_target}.tar.gz"
  _aiter_sccache_url="https://github.com/mozilla/sccache/releases/download/${AITER_SCCACHE_VERSION}/${_aiter_sccache_archive}"
  _aiter_sccache_tmp="$(mktemp -d)"
  if ! command -v curl >/dev/null 2>&1; then
    _aiter_sccache_disable "curl is not available to download ${_aiter_sccache_url}"
    return 0 2>/dev/null || exit 0
  fi
  if ! curl -fsSL --retry 3 --connect-timeout 30 -o "${_aiter_sccache_tmp}/${_aiter_sccache_archive}" "${_aiter_sccache_url}"; then
    rm -rf "${_aiter_sccache_tmp}"
    _aiter_sccache_disable "could not download ${_aiter_sccache_url}"
    return 0 2>/dev/null || exit 0
  fi
  if ! tar -xzf "${_aiter_sccache_tmp}/${_aiter_sccache_archive}" -C "${_aiter_sccache_tmp}"; then
    rm -rf "${_aiter_sccache_tmp}"
    _aiter_sccache_disable "could not extract ${_aiter_sccache_archive}"
    return 0 2>/dev/null || exit 0
  fi
  _aiter_sccache_found="$(find "${_aiter_sccache_tmp}" -type f -name sccache -perm -111 | head -n 1)"
  if [ -z "${_aiter_sccache_found}" ]; then
    rm -rf "${_aiter_sccache_tmp}"
    _aiter_sccache_disable "archive did not contain an executable sccache"
    return 0 2>/dev/null || exit 0
  fi
  cp "${_aiter_sccache_found}" "${_aiter_sccache}"
  chmod +x "${_aiter_sccache}"
  rm -rf "${_aiter_sccache_tmp}"
fi

# Wheel containers share host networking but have separate workspace mounts.
# Keep compile requests and server management local to this build.
unset SCCACHE_SERVER_PORT
_aiter_sccache_socket_dir=$(mktemp -d /tmp/aiter-sccache.XXXXXXXX)
export SCCACHE_SERVER_UDS="${_aiter_sccache_socket_dir}/server.sock"

"${SCCACHE}" --start-server >/dev/null 2>&1 || true
"${SCCACHE}" --zero-stats >/dev/null 2>&1 || true
echo "sccache enabled: $("${SCCACHE}" --version), cache dir ${SCCACHE_DIR}, cache size ${SCCACHE_CACHE_SIZE}"
