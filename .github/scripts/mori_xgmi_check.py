#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Experiment: is there XGMI between the GPUs, and does peer traffic use it?

mori_xgmi_check.py check <mori_p2p_bw>
    What the host reports (PCI ids, sysfs XGMI hive, KFD io_link types), then measured
    peer reads (mori_p2p_bw), each with the amd-smi XGMI/PCIe counters that moved.
    Reads over XGMI scale with the number of peers; one PCIe link or host memory does not.
mori_xgmi_check.py snap <file>    amd-smi xgmi + pcie metrics snapshot
mori_xgmi_check.py delta <a> <b>  counters that changed between two snapshots
"""

import collections
import glob
import json
import os
import subprocess
import sys

# 0x75a0/0x75a3: MI350X/MI355X PF; 0x75b0/0x75b3: their SR-IOV VFs
PCI_KIND = {"0x75a0": "PF", "0x75a3": "PF", "0x75b0": "VF", "0x75b3": "VF"}
KFD_LINK = {"2": "PCIe", "11": "XGMI"}
TESTS = [
    ["pair", "1", "0"],
    ["pair", "3", "0"],
    ["pair", "2", "0"],
    ["pair", "0", "1"],
    ["pair", "0", "3"],
    ["pair", "3", "1"],
    ["fanin", "0"],
    ["fanin", "1"],
    ["fanin", "3"],
    ["fanout", "1"],
    ["fanout", "3"],
]


def snapshot() -> dict:
    out = {}
    for key, cmd in (
        ("xgmi", ["amd-smi", "xgmi", "--json"]),
        ("pcie", ["amd-smi", "metric", "--pcie", "--json"]),
    ):
        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, check=False
            )
            out[key] = json.loads(r.stdout)
        except Exception as e:  # noqa: BLE001
            out[key] = {"error": str(e)}
    return out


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


def deltas(a: dict, b: dict) -> list:
    before = {p: v for p, v, _ in leaves(a)}
    out = []
    for p, v, u in leaves(b):
        w = before.get(p)
        if isinstance(w, (int, float)) and isinstance(v, (int, float)) and v != w:
            out.append(("/".join(p), v - w, u))
    return out


def read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return "-"


def reported() -> None:
    print("---- sysfs per card: PCI id, XGMI hive, PCIe link, IOMMU")
    hives = collections.Counter()
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        if "-" in os.path.basename(card):
            continue
        dev = os.path.join(card, "device")
        if not os.path.exists(f"{dev}/vendor"):  # amdgpu_xcp_* partition nodes
            continue
        pid = read(f"{dev}/device")
        hive = read(f"{dev}/xgmi_hive_info/xgmi_hive_id")
        hives[hive] += 1
        print(
            f"{os.path.basename(card)} {os.path.basename(os.path.realpath(dev))}"
            f" {read(f'{dev}/vendor')}:{pid} ({PCI_KIND.get(pid, '?')})"
            f" hive {hive} phys {read(f'{dev}/xgmi_physical_id')}"
            f" pcie {read(f'{dev}/current_link_speed')} x{read(f'{dev}/current_link_width')}"
            f" numa {read(f'{dev}/numa_node')} iommu {read(f'{dev}/iommu_group/type')}"
        )
    print(f"hive ids (id: cards): {dict(hives)}")
    print("---- KFD io_links per GPU node (11 = XGMI, 2 = PCIe)")
    for node in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/*")):
        if read(f"{node}/gpu_id") in ("0", "-"):
            continue
        props = dict(
            ln.split(None, 1)
            for ln in read(f"{node}/properties").splitlines()
            if " " in ln
        )
        kinds = collections.Counter()
        for link in glob.glob(f"{node}/io_links/*/properties"):
            t = dict(ln.split(None, 1) for ln in read(link).splitlines() if " " in ln)
            kinds[KFD_LINK.get(t.get("type", ""), "type " + t.get("type", "?"))] += 1
        print(
            f"node {os.path.basename(node)} hive_id {props.get('hive_id', '-')}"
            f" sdma {props.get('num_sdma_engines', '-')}+xgmi {props.get('num_sdma_xgmi_engines', '-')}"
            f" io_links {dict(kinds)}"
        )


def measured(binary: str) -> None:
    print("---- HIP link type and P2P attributes")
    subprocess.run([binary, "matrix"], timeout=120, check=False)
    print("---- peer reads (256 MiB x 8 per peer), with the counters that moved")
    for t in TESTS:
        s0 = snapshot()
        r = subprocess.run(
            [binary, *t], capture_output=True, text=True, timeout=600, check=False
        )
        s1 = snapshot()
        print((r.stdout + r.stderr).rstrip() or f"{' '.join(t)}: no output")
        moved = sorted(deltas(s0, s1), key=lambda x: -abs(x[1]))[:8]
        print(
            "  counters: "
            + ("; ".join(f"{p} +{d} {u}" for p, d, u in moved) or "none moved")
        )


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)  # keep order with the child's output
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "snap":
        with open(sys.argv[2], "w") as f:
            json.dump(snapshot(), f)
    elif cmd == "delta":
        with open(sys.argv[2]) as fa, open(sys.argv[3]) as fb:
            a, b = json.load(fa), json.load(fb)
        d = deltas(a, b)
        for p, v, u in d:
            print(f"  {p}: +{v} {u}")
        print(f"  ({len(d)} counters changed)")
    elif cmd == "check" and len(sys.argv) > 2:
        reported()
        measured(sys.argv[2])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
