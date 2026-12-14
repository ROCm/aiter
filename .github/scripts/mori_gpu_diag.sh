#!/bin/bash
# Experiment: GPU state around the mori cco_window diagnostics (run inside the test container).
#   mori_gpu_diag.sh info             driver, firmware, ECC/RAS, bad pages, XGMI/PCIe errors, topology
#   mori_gpu_diag.sh snap <file>      amd-smi xgmi --json snapshot (cumulative link read/write)
#   mori_gpu_diag.sh delta <a> <b>    per-link change between two snapshots
set -u
SMI=$(command -v amd-smi || echo /opt/rocm/bin/amd-smi)

run() {  # run <title> <cmd...>; never fails the caller
  echo "---- $1"
  shift
  timeout 120 "$@" 2>&1 | head -n 400
}

case "${1:-}" in
info)
  run "amd-smi version" "$SMI" version
  run "amd-smi static (driver, vbios, board, ras, partition)" "$SMI" static --driver --vbios --board --ras --partition
  run "amd-smi firmware" "$SMI" firmware
  run "amd-smi metric --ecc" "$SMI" metric --ecc
  run "amd-smi metric --ecc-blocks" "$SMI" metric --ecc-blocks
  run "amd-smi bad-pages" "$SMI" bad-pages
  run "amd-smi metric --xgmi-err" "$SMI" metric --xgmi-err
  run "amd-smi metric --pcie" "$SMI" metric --pcie
  run "amd-smi metric --mem-usage" "$SMI" metric --mem-usage
  run "amd-smi process" "$SMI" process
  run "amd-smi topology" "$SMI" topology
  run "amd-smi xgmi" "$SMI" xgmi
  run "rocm-smi --showrasinfo all" rocm-smi --showrasinfo all
  echo "---- KFD topology: GPU nodes and their io_links"
  for n in /sys/class/kfd/kfd/topology/nodes/*; do
    g=$(cat "$n/gpu_id" 2>/dev/null)
    [ -z "$g" ] || [ "$g" = 0 ] && continue
    echo "node $(basename "$n") gpu_id $g $(grep -hE '^(location_id|domain|drm_render_minor|hive_id|num_sdma_engines|num_sdma_xgmi_engines|num_xcc|unique_id) ' "$n/properties" | tr '\n' ' ')"
    for l in "$n"/io_links/* "$n"/p2p_links/*; do
      [ -e "$l/properties" ] || continue
      echo "  $(basename "$(dirname "$l")")/$(basename "$l"): $(grep -hE '^(type|node_to|weight|min_bandwidth|max_bandwidth|recommended_sdma_engine_id_mask) ' "$l/properties" | tr '\n' ' ')"
    done
  done
  echo "---- dmesg (amdgpu, last 60)"
  (dmesg 2>&1 | grep -iE "amdgpu|kfd|xgmi|ras|ecc|retire" | tail -n 60) || true
  ;;
snap)
  "$SMI" xgmi --json > "$2" 2>&1
  ;;
delta)
  python3 - "$2" "$3" <<'EOF'
import json, sys

def leaves(x, path=()):
    """Numeric leaves; {"value": v, "unit": u} counts as one leaf."""
    if isinstance(x, dict):
        if "value" in x and not isinstance(x["value"], (dict, list)):
            yield path, x["value"], x.get("unit", "")
            return
        for k, v in x.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            key = str(v.get("gpu", v.get("bdf", i))) if isinstance(v, dict) else str(i)
            yield from leaves(v, path + (key,))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, x, ""

try:
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
except Exception as e:  # noqa: BLE001
    print(f"xgmi delta unavailable: {e}")
    sys.exit(0)
before = {p: (v, u) for p, v, u in leaves(a)}
changed = 0
for p, v, u in leaves(b):
    if p in before and isinstance(before[p][0], (int, float)) and v != before[p][0]:
        changed += 1
        print(f"  {'/'.join(p)}: +{v - before[p][0]} {u}")
print(f"  ({changed} counters changed)")
EOF
  ;;
*)
  echo "usage: $0 info | snap <file> | delta <a> <b>"
  exit 2
  ;;
esac
