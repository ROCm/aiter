#!/bin/bash
# Experiment: GPU and host state around the mori cco_window diagnostics.
#   mori_gpu_diag.sh info   driver, firmware, ECC/RAS, bad pages, XGMI/PCIe errors, topology
#   mori_gpu_diag.sh host   virtualization, kernel options and amdgpu build (known issue 1),
#                           IOMMU, ROCm/HIP build (known issues 2, 3)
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
  run "amd-smi static (asic, driver, vbios, board, ras, partition)" "$SMI" static --asic --driver --vbios --board --ras --partition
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
  run "rocm-smi --showtopotype" rocm-smi --showtopotype
  run "rocm-smi --showrasinfo all" rocm-smi --showrasinfo all
  echo "---- KFD topology: GPU nodes and their io_links (type 11 = XGMI, 2 = PCIe)"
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
host)
  echo "---- kernel and virtualization"
  uname -a
  echo "cmdline: $(cat /proc/cmdline 2>/dev/null)"
  echo "dmi: $(cat /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name 2>/dev/null | tr '\n' ' ')"
  echo "virt: $(systemd-detect-virt 2>/dev/null) cpu hypervisor flag: $(grep -cw hypervisor /proc/cpuinfo)"
  run "AMD PCI functions (0x75a0/0x75a3 PF, 0x75b0/0x75b3 VF)" lspci -nn -d 1002:
  echo "---- known issue 1: kernel options (both =y: fine; otherwise it depends on the amdgpu build)"
  for f in "/boot/config-$(uname -r)" /proc/config.gz; do
    [ -e "$f" ] && { echo "$f:"; zcat -f "$f" | grep -E 'CONFIG_(DMABUF_MOVE_NOTIFY|PCI_P2PDMA|HSA_AMD_P2P|IOMMU_DEFAULT_[A-Z_]+)[= ]'; }
  done
  echo "---- known issue 1: amdgpu build"
  echo "version $(cat /sys/module/amdgpu/version 2>/dev/null) srcversion $(cat /sys/module/amdgpu/srcversion 2>/dev/null)"
  modinfo amdgpu 2>/dev/null | grep -E '^(filename|version|srcversion|vermagic):'
  dkms status 2>/dev/null | grep -i amdgpu
  for f in /usr/src/amdgpu-*/amd/amdgpu/amdgpu_dma_buf.c; do
    [ -f "$f" ] && { echo "$f:"; awk '/^static int amdgpu_dma_buf_pin\(/,/^}/' "$f"; }
  done
  echo "---- IOMMU per AMD GPU"
  for d in /sys/bus/pci/devices/*; do
    [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] && [ "$(cut -c1-6 "$d/class" 2>/dev/null)" = 0x1200 ] || continue
    echo "$(basename "$d") $(cat "$d/device") iommu_group $(cat "$d/iommu_group/type" 2>/dev/null || echo none)"
  done
  echo "---- dmesg (iommu, SR-IOV, virtualization; last 40)"
  (dmesg 2>&1 | grep -iE "iommu|sriov|sr-iov|virtual function|pf2vf|vf2pf|amdgpu.*virt|hypervisor" | tail -n 40) || true
  echo "---- known issues 2, 3: ROCm and HIP runtime (7.0-7.2.x: VMM sub-buffer access bug, uncached VMM in coarse pool)"
  echo "rocm $(cat /opt/rocm/.info/version 2>/dev/null)"
  command -v hipconfig >/dev/null && echo "hip $(hipconfig --version 2>/dev/null)"
  ls -l /opt/rocm/lib/libamdhip64.so* 2>/dev/null
  python3 -c "import torch, os; d = os.path.dirname(torch.__file__) + '/lib'; print('torch', torch.__version__, 'hip', torch.version.hip, 'bundled', [f for f in os.listdir(d) if 'amdhip' in f])" 2>/dev/null
  ;;
*)
  echo "usage: $0 info | host"
  exit 2
  ;;
esac
