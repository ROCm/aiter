#!/usr/bin/env bash
# setup.sh VLLM_CHECKOUT [DIR]: run inside the omk31-v37 container.
# Builds DIR (default ~/e2e_0101) = the container's /opt/k31/integ_1230 (compiled modules included) with the sources of
# this AITER branch and of the given vLLM checkout (branch omuhamma/k31-1250) on top. Changes nothing in the image.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: setup.sh VLLM_CHECKOUT [DIR]"; exit 1; }
SRC=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd); VSRC=$(cd "$1" && pwd); D=${2:-$HOME/e2e_0101}; B=/opt/k31/integ_1230
[ -d "$B/aiter/aiter" ] && [ -d "$B/vllm/vllm" ] || { echo "missing $B: run this inside the omk31-v37 container"; exit 1; }
[ -f "$VSRC/vllm/models/kimi_k3/amd/kda.py" ] || { echo "$VSRC is not a checkout of omuhamma/k31-1250"; exit 1; }
[ ! -e "$D" ] || { echo "$D exists already: give another folder"; exit 1; }
mkdir -p "$D"; cp -a "$B/." "$D/"
git -c safe.directory='*' -C "$SRC" archive HEAD aiter op_tests | tar -x -C "$D/aiter"
git -c safe.directory='*' -C "$VSRC" archive HEAD vllm | tar -x -C "$D/vllm"
echo "ready: PYTHONPATH=$D/vllm:$D/aiter:$D/pydeps_k31new"
