#!/usr/bin/env bash
# setup.sh [DIR]: run inside the omk31-v37 container. Builds DIR (default ~/e2e_1223) = the container's AITER with
# the files of this branch, its vLLM with the a4w4 switch, and copies of the server scripts.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); SRC=$(cd "$HERE/../.." && pwd)
D=${1:-$HOME/e2e_1223}; B=/opt/k31; S=$B/scripts/moe_work
for p in "$B/integ_mono/aiter/aiter" "$B/integ_mono_1221/vllm/vllm" "$B/pydeps_k31new" "$S/v36_serve_env.sh"; do
  [ -e "$p" ] || { echo "missing $p: run this inside the omk31-v37 container"; exit 1; }; done
[ ! -e "$D" ] || { echo "$D exists already: give another folder"; exit 1; }
mkdir -p "$D"; cp -a "$B/integ_mono/aiter" "$D/aiter"; cp -a "$B/integ_mono_1221/vllm" "$D/vllm"
ln -s "$B/pydeps_k31new" "$D/pydeps_k31new"; [ ! -f "$D/aiter/.git" ] || mv "$D/aiter/.git" "$D/aiter.git.orig"
while read -r f; do install -D -m 644 "$SRC/$f" "$D/aiter/$f"; done < "$HERE/files.txt"
patch -s -d "$D/vllm" -p1 < "$HERE/vllm_a4w4.patch"
cp "$S/v36_serve_env.sh" "$D/"; cp "$S"/mono_e2e_1215/serve_*_mono.sh "$D/serve_mono.sh"
python3 - "$D/serve_mono.sh" <<'P'
import sys
s = open(sys.argv[1]).read()
k = '[ "${GLUON_UP:-1}" = 1 ] && KC_ITEMS='
assert s.count(k) == 1, "the server script changed: add aiter_gluon_moe_a4w4 to its kernel config by hand"
new = '[ "${A4W4_MOE:-0}" = 1 ] && KC_ITEMS="${KC_ITEMS:+$KC_ITEMS,}\\"aiter_gluon_moe_a4w4\\":true"\n'
open(sys.argv[1], "w").write(s.replace(k, new + k))
P
R="$D/aiter/aiter/ops/triton/_gluon_kernels/gfx1250/moe/a4w4_prefill/p3_route"  # built once here, so that the server ranks do not race for it
hipcc -O3 --offload-arch=gfx1250 -fno-fast-math -shared -fPIC "$R/hip_route_w6.hip" -o "$R/libhip_route_w6.so"
bash -n "$D/serve_mono.sh"; python3 -m py_compile "$D"/aiter/aiter/ops/flydsl/moe_a4w4_gfx1250.py "$D"/vllm/vllm/config/kernel.py
echo "ready. Start the server with:"
echo "  export INTEG=$D; source \$INTEG/v36_serve_env.sh; bash \$INTEG/serve_mono.sh              # new BF16 GEMMs"
echo "  export INTEG=$D; source \$INTEG/v36_serve_env.sh; A4W4_MOE=1 bash \$INTEG/serve_mono.sh   # plus the a4w4 MoE"
