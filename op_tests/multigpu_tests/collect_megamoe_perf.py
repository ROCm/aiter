# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

r"""Collect the EP4 MegaMoE sweep into one resumable JSON file.

Run this controller on the remote HOST, from the repository root::

    python3 op_tests/multigpu_tests/collect_megamoe_perf.py \
        --container hyg_fyd1 --output my_code/megamoe_perf_sweep.json

The controller runs the repository benchmark and independent, single-kernel
HIP-graph scopes in separate container processes. No experimental overlay is
imported. GPU idle state is recorded once before and after each process; it
does not gate execution or round validation. Root->uniq locks cover the whole
round, with a seven-second handoff between processes.

Each model/token case has three benchmark rounds and three component rounds.
Every component round measures five separate graphs, not a whole-chain profile.
Non-communication graphs contain one kernel on each rank's local GPU; their
four-rank mean represents EP4's four expert partitions. Dispatch and scatter
also retain their real cross-rank completion protocol. Fixture preparation and
validation are outside the events. A failed case stops the sweep; rerun the
same command to resume, provided the workload sources have not changed.
Compatible collector upgrades preserve valid overall rounds and archive
isolated rounds whose capture/timing needs remeasurement.
A recorded source snapshot can isolate workers from concurrent source edits.

Host dependencies: Python, git, docker, sudo/fuser and rocm-smi in the container.
Worker dependencies are the existing repository/container dependencies, with
FlyDSL exactly 0.5.0. No process-level MPOL_BIND policy is applied.
"""

import argparse
import contextlib
import ctypes
import datetime
import hashlib
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT
TOKENS = (
    4096,
    4621,
    5119,
    5987,
    6144,
    6653,
    7177,
    7717,
    8192,
    10211,
    12289,
    14387,
    16384,
    20483,
    24593,
    28687,
    32768,
)
ANCHORS = (4096, 6144, 8192, 16384, 32768)
MODELS = {
    "h5120": {
        "hidden": 5120,
        "inter": 2304,
        "experts": 384,
        "topk": 6,
        "shared_type": "MXFP8",
        "fp8_shared_experts": 1,
        "mxfp4_shared_experts": 0,
    },
    "h7168": {
        "hidden": 7168,
        "inter": 2048,
        "experts": 256,
        "topk": 8,
        "shared_type": "MXFP4",
        "fp8_shared_experts": 0,
        "mxfp4_shared_experts": 1,
    },
}
SCOPES = (
    "dispatch",
    "shared",
    "routed_gemm1",
    "routed_gemm2",
    "reduce_scatter_rendezvous",
)
TIME_KEYS = ("per_layer_megamoe_us", "per_layer_us", *SCOPES)
METRIC_LABELS = {
    "per_layer_megamoe_us": "per_layer_megamoe_us",
    "per_layer_us": "per_layer_us",
    "dispatch": "Dispatch 单独执行",
    "shared": "Shared GEMM1→GEMM2 单独执行",
    "routed_gemm1": "Routed GEMM1",
    "routed_gemm2": "Routed GEMM2",
    "reduce_scatter_rendezvous": "Reduce/scatter + rendezvous",
}
ROUND_COUNT, WARMUP, ITERS, LAYERS, SEED = 3, 5, 20, 8, 0
COLLECTOR_NAME = "op_tests/multigpu_tests/collect_megamoe_perf.py"
# These exact predecessors share the workload sources. Their component rounds
# are archived and remeasured after the stale capture-stream fix.
COMPATIBLE_COLLECTOR_SHA256 = {
    "55854c88985f8c12c36de098070c30e9870c0a16732d5440bbe1438b9cdaee0b",
    "c83fb9d2967731d8965f0bb53faa1fe5d74f63a67417ef1342eb34754a2b0e2d",
    "ba55d391c72fb309064cbe0714aeb74a432e5fb03704b921c39bb309769a1c05",
    "d89d806206668d3ee04567edc9feea64bf76d8dd97d91c5eb1a3e011f772fe39",
    "7ef39e24f1d9eaff093694951f29eb5af4d9d597dccfc0c7eb7b787fef7a44a6",
    "3209d9e3867f2c3601c08f91c1152069484ddfef4b2400e3b80613c311656526",
    "eaa2d71fd1a49bd894d36c3967edcd5293222a7d53cf68d54c2668a1550c657c",
    "4657713d18d84e868c23c2b1c7da0538883a625094fc9172f06cc7849e20eb7c",
    "f576379a31bd74791c3ca88b8163147b4ad5f003bf8f20dedb3c4edce346679d",
    "366c8dd53d58cf5140b3ae36edbcf6145603501c009a9a8b10a514deb0004179",
}
COMPONENT_TIMING_REVISION = 2


class MetricError(RuntimeError):
    def __init__(self, metrics, reason):
        self.metrics = tuple(metrics)
        super().__init__(reason)


def workload_description(model, tokens):
    m = MODELS[model]
    return (
        f"EP4 / H{m['hidden']} / I{m['inter']} / E{m['experts']} routed + "
        f"{m['shared_type']} shared1/rank / topk{m['topk']} / "
        f"uniform routing / T{tokens}"
    )


def phase_metrics(phase):
    return TIME_KEYS[:2] if phase == "overall" else SCOPES


def positive_time(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("Timing must be a finite, positive number")
    return value


def aggregate_round_times(record):
    times = {}
    for metric in phase_metrics(record["phase"]):
        try:
            if record["phase"] == "overall":
                value = positive_time(record["summary"][metric])
                scope = "megamoe" if metric == TIME_KEYS[0] else "full"
                expected = (
                    statistics.mean(
                        positive_time(r["statistics"][scope]["median"])
                        for r in record["ranks"]
                    )
                    / LAYERS
                )
                if abs(value - expected) > 1e-6:
                    raise ValueError("Benchmark rank aggregation changed")
            else:
                value = statistics.mean(
                    upper_median(r["measurements"][metric]["raw_us"])
                    for r in record["ranks"]
                )
            times[metric] = positive_time(value)
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise MetricError((metric,), str(error)) from error
    return times


def unavailable_metrics(record):
    metrics = phase_metrics(record["phase"])
    if record.get("failed_metrics"):
        return record["failed_metrics"]
    ranks = record.get("ranks", [])
    if len(ranks) != 4:
        return list(metrics)
    missing = []
    for metric in metrics:
        try:
            if record["phase"] == "overall":
                positive_time(record.get("summary", {})[metric])
                scope = "megamoe" if metric == TIME_KEYS[0] else "full"
                for rank in ranks:
                    positive_time(rank["statistics"][scope]["median"])
            else:
                for rank in ranks:
                    upper_median(rank["measurements"][metric]["raw_us"])
        except (ValueError, KeyError, TypeError, OverflowError):
            missing.append(metric)
    if missing:
        return missing
    active = {r.get("active_metric") or r.get("active_scope") for r in ranks}
    # Complete timing samples are still unaccepted when their worker or
    # correctness validation fails. Report the active scope when available.
    return [metric for metric in metrics if metric in active] or list(metrics)


def failure_message(record):
    labels = "、".join(METRIC_LABELS[k] for k in record["failed_metrics"])
    return (
        f"规模：{record['workload']}；性能数据类别：{labels}；"
        f"第{record['round']}轮（{record['phase']}）；"
        f"原因：{record.get('validation_error', 'invalid measurement')}"
    )


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def upper_median(values):
    if len(values) != ITERS or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError(
            "A kernel round must contain 20 finite, positive HIP-event samples"
        )
    return sorted(values)[len(values) // 2]


def benchmark_arguments(model, tokens):
    m = MODELS[model]
    return [
        "-tpr",
        str(tokens),
        "--layers",
        str(LAYERS),
        "-e",
        str(m["experts"]),
        "-k",
        str(m["topk"]),
        "-hd",
        str(m["hidden"]),
        "-id",
        str(m["inter"]),
        "--fp8_shared_experts",
        str(m["fp8_shared_experts"]),
        "--mxfp4_shared_experts",
        str(m["mxfp4_shared_experts"]),
        "--fused_shared_experts",
        "0",
        "--routing",
        "uniform",
        "-q",
        "a4w4_mxfp4",
        "--dispatch_wire",
        "fp4",
        "--stage1_fused",
        "true",
        "--stage2_fused",
        "true",
        "--combine_quant",
        "none",
        "--rmsnorm_backend",
        "hip",
        "--profile_table",
        "0",
        "--warmup",
        str(WARMUP),
        "--iters",
        str(ITERS),
        "--acc_verify",
        "1",
        "--seed",
        str(SEED),
    ]


def source_fingerprint():
    if SOURCE_ROOT != ROOT:
        snapshot = json.loads((SOURCE_ROOT / "megamoe_perf_source.json").read_text())
        original = snapshot["source"]
        hashes = {
            name: hashlib.sha256((SOURCE_ROOT / name).read_bytes()).hexdigest()
            for name in original["sha256"]
        }
        if hashes[COLLECTOR_NAME] != hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest():
            raise RuntimeError(
                "Frozen worker and host collectors differ; synchronize both"
            )
        return {
            "commit": original["commit"],
            "branch": original["branch"],
            "sha256": hashes,
        }
    # Host-only git inspection; workers never execute git in the container.
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=ROOT, text=True
    ).strip()
    paths = [Path(__file__), ROOT / "op_tests/multigpu_tests/bench_mega_moe.py"]
    sources = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "aiter",
                "requirements.txt",
                ":(exclude)aiter/**/.codex_tmp/**",
                ":(exclude)aiter/ops/flydsl/kernels/uniq_comm/fused_shared_dispatch/**",
                ":(exclude)aiter/ops/flydsl/kernels/uniq_comm/route_taskqueue/**",
            ],
            cwd=ROOT,
        )
        .decode("utf-8")
        .split("\0")
    )
    excluded = {".codex_tmp", "fused_shared_dispatch", "route_taskqueue", "__pycache__"}
    for name in sources:
        path = ROOT / name
        if (
            name
            and path.is_file()
            and not excluded.intersection(path.relative_to(ROOT).parts)
            and path.suffix in (".py", ".cpp", ".h", ".hpp", ".json", ".csv", ".txt")
        ):
            paths.append(path)
    hashes = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(paths))
    }
    return {"commit": head, "branch": branch, "sha256": hashes}


def run_command(command, timeout=40):
    result = subprocess.run(
        command, text=True, capture_output=True, timeout=timeout, check=False
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def fuser(path):
    value = run_command(["sudo", "-n", "fuser", str(path)])
    if value["returncode"] not in (0, 1) or (
        value["returncode"] == 1 and value["stderr"].strip()
    ):
        raise RuntimeError("Unable to verify GPU ownership: " + json.dumps(value))
    value["pids"] = [int(v) for v in re.findall(r"\d+", value["stdout"])]
    return value


def gpu_devices():
    devices = []
    topology = Path("/sys/class/kfd/kfd/topology/nodes")
    if not topology.is_dir():
        raise RuntimeError("KFD topology is unavailable")
    for node in topology.iterdir():
        if not (node / "gpu_id").is_file() or int((node / "gpu_id").read_text()) == 0:
            continue
        properties = dict(
            line.split(maxsplit=1)
            for line in (node / "properties").read_text().splitlines()
            if len(line.split(maxsplit=1)) == 2
        )
        render = Path("/dev/dri/renderD" + properties["drm_render_minor"])
        device = (Path("/sys/class/drm") / render.name / "device").resolve()
        if not render.exists() or not device.is_dir():
            raise RuntimeError("Missing GPU render/sysfs device")
        devices.append(
            {
                "gpu_id": int((node / "gpu_id").read_text()),
                "render": str(render),
                "PCI": device.name,
                "sysfs": str(device),
            }
        )
    devices.sort(key=lambda v: v["PCI"])
    if len(devices) != 4:
        raise RuntimeError(
            f"This EP4 controller expects the four-GPU test host; found {len(devices)}"
        )
    return devices


def probe_gpus(container):
    report = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "idle": None,
        "verified": False,
    }
    try:
        devices = gpu_devices()
        helper = Path("/data/yanguahe/code/gpu_users.sh")
        if helper.exists():
            report["gpu_users"] = run_command(["bash", str(helper)])
            if report["gpu_users"]["returncode"] not in (0, 1):
                raise RuntimeError("gpu_users.sh failed")
        report["kfd"] = fuser("/dev/kfd")
        cards = []
        for identity in devices:
            sysfs = Path(identity["sysfs"])
            cards.append(
                {
                    **identity,
                    "ownership": fuser(identity["render"]),
                    "busy": int((sysfs / "gpu_busy_percent").read_text()),
                    "vram_used_bytes": int((sysfs / "mem_info_vram_used").read_text()),
                    "vram_total_bytes": int(
                        (sysfs / "mem_info_vram_total").read_text()
                    ),
                }
            )
        report["cards"] = cards
        # All four installed GPUs participate, so any KFD owner belongs to the
        # admitted device set. Do not query SMI while another workload is active.
        if report["kfd"]["pids"] or any(
            c["ownership"]["pids"]
            or c["busy"] != 0
            or c["vram_total_bytes"] <= 0
            or c["vram_used_bytes"] * 2 > c["vram_total_bytes"]
            for c in cards
        ):
            report.update(idle=False, verified=True)
            return report
        smi = run_command(
            [
                "docker",
                "exec",
                container,
                "rocm-smi",
                "--device",
                "0",
                "1",
                "2",
                "3",
                "--showuse",
                "--showmeminfo",
                "vram",
                "--json",
            ]
        )
        report["smi"] = smi
        if smi["returncode"] != 0:
            raise RuntimeError("Unable to record GPU idle state with rocm-smi")
        values = json.loads(smi["stdout"])
        if len(values) != 4:
            raise RuntimeError("Expected four rocm-smi device records")
        report["kfd_after_smi"] = fuser("/dev/kfd")
        report["idle"] = (
            all(
                int(v["GPU use (%)"]) == 0
                and int(v["VRAM Total Used Memory (B)"]) * 2
                <= int(v["VRAM Total Memory (B)"])
                for v in values.values()
            )
            and not report["kfd_after_smi"]["pids"]
        )
        report["verified"] = True
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.TimeoutExpired,
    ) as error:
        report["reason"] = str(error)
    return report


def reporting_update_only(previous, current):
    """Allow this known collector revision without mixing workload sources."""
    if {k: v for k, v in previous.items() if k != "sha256"} != {
        k: v for k, v in current.items() if k != "sha256"
    }:
        return False
    old, new = dict(previous["sha256"]), dict(current["sha256"])
    if old.pop(COLLECTOR_NAME, None) not in COMPATIBLE_COLLECTOR_SHA256:
        return False
    if new.pop(COLLECTOR_NAME, None) is None:
        return False
    return old == new


def resume_source(data, fingerprint):
    previous = data["source"]
    if previous == fingerprint:
        archive_legacy_components(data)
        return
    if not reporting_update_only(previous, fingerprint):
        raise RuntimeError(
            "Existing JSON belongs to different workload sources; choose a new --output"
        )
    old_hash = previous["sha256"][COLLECTOR_NAME]
    data.setdefault("collector_updates", []).append(
        {
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "previous_sha256": old_hash,
            "current_sha256": fingerprint["sha256"][COLLECTOR_NAME],
            "reason": "same workload and timing scopes; isolated graph verification, post-measurement GPU reference/cleanup and result metadata updated",
        }
    )
    for model in data["models"].values():
        for case in model["cases"].values():
            for rows in case["rounds"].values():
                for record in rows:
                    record.setdefault("collector_sha256", old_hash)
    data["source"] = fingerprint
    archive_legacy_components(data)


def archive_legacy_components(data):
    archived = 0
    for model in data["models"].values():
        for case in model["cases"].values():
            rows = case["rounds"]["components"]
            legacy = [
                r
                for r in rows
                if r.get("component_timing_revision", 1) < COMPONENT_TIMING_REVISION
            ]
            if not legacy:
                continue
            for record in legacy:
                record["superseded_reason"] = (
                    "Dispatch/shared reused an eager stream outside graph capture; "
                    "remeasure isolated scopes with a verified single-kernel graph"
                )
            case.setdefault("superseded_component_rounds", []).extend(legacy)
            rows[:] = [r for r in rows if r not in legacy]
            previous_summary = {
                k: case.pop(k) for k in ("times_us", "metrics", "work") if k in case
            }
            if previous_summary:
                case.setdefault("superseded_summaries", []).append(previous_summary)
            case["complete"] = False
            archived += len(legacy)
    if archived:
        data["complete"] = False
        print(
            f"ARCHIVED_COMPONENT_ROUNDS {archived}; overall rounds retained; "
            "isolated scopes will be remeasured",
            flush=True,
        )


def console_result(record):
    result = dict(record.get("times_us", {}))
    if record["phase"] == "overall":
        summary = record.get("summary", {})
        result.update({key: summary.get(key) for key in ("logits_diff", "logits_tol")})
    if not record["valid_performance"]:
        result["error"] = record.get("validation_error", "Round validation failed")
        result["failed_metrics"] = [
            METRIC_LABELS[k] for k in record.get("failed_metrics", ())
        ]
    return result


@contextlib.contextmanager
def gpu_locks(paths):
    import fcntl

    while True:
        streams = []
        try:
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = path.open("a+")
                streams.append(stream)
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            for stream in reversed(streams):
                stream.close()
            print("WAIT_GPU_LOCK", flush=True)
            time.sleep(6)
        except BaseException:
            for stream in reversed(streams):
                stream.close()
            raise
    try:
        yield
    finally:
        for stream in reversed(streams):
            stream.close()
        time.sleep(7)


def container_command(args, phase, model, tokens, case):
    env = {
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": str(SOURCE_ROOT),
        "AITER_MOE_EXPERT_BALANCE": "False",
        "MORI_GPU_ARCHS": "gfx1250",
        "FLYDSL_GPU_ARCH": "gfx1250",
        "MORI_AMD_SMI_PATH": "/opt/rocm/lib/libamd_smi.so.27",
        "ENABLE_CK": "0",
        "AITER_FORCE_A8W4": "0",
        "HIP_VISIBLE_DEVICES": "0,1,2,3",
        "AITER_BENCH_SMI": "0",
        "AITER_SMI_MONITOR": "0",
        "FLYDSL_DUMP_IR": "0",
        "AITER_LOG_MORE": "0",
        "DEBUG_HIP_GRAPH_CLASSIC_PATH": "0",
    }
    if phase == "overall":
        # rocBLAS can internally delegate to hipBLASLt even with PyTorch's
        # preferred cublas backend. Disable that delegation before startup
        # for the post-measurement GPU FP32 reference.
        env["ROCBLAS_USE_HIPBLASLT"] = "0"
    command = ["docker", "exec", "-w", str(SOURCE_ROOT)]
    for name, value in env.items():
        command += ["-e", name + "=" + value]
    launcher = (
        'import socket,runpy; socket.getfqdn=lambda name="": "localhost"; '
        'runpy.run_module("torch.distributed.run",run_name="__main__",alter_sys=True)'
    )
    return command + [
        args.container,
        "timeout",
        "--signal=TERM",
        "--kill-after=15",
        str(args.timeout),
        "python3",
        "-c",
        launcher,
        "--standalone",
        "--nproc_per_node=4",
        str(SOURCE_ROOT / COLLECTOR_NAME),
        "--worker",
        phase,
        "--model",
        model,
        "--token",
        str(tokens),
        "--case-dir",
        str(case),
    ]


def run_round(args, phase, model, tokens, number, fingerprint):
    locks = (
        Path("/data/yanguahe/code/gpu_activity.lock"),
        ROOT / ".codex_tmp/megamoe_sdma_opt_20261128/gpu_activity.lock",
    )
    # The .codex_tmp path is a shared lock file only, never a code dependency.
    with gpu_locks(locks), tempfile.TemporaryDirectory(
        prefix="megamoe_perf_", dir=args.output.parent
    ) as temporary:
        case = Path(temporary).resolve()
        assert case.is_relative_to(args.output.parent.resolve())
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        command = container_command(args, phase, model, tokens, case)
        log = case / "worker.log"
        record = {
            "phase": phase,
            "round": number,
            "workload": workload_description(model, tokens),
            "boot_id": boot,
            "command": command,
            "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "valid_performance": False,
            "gpu_idle_required": False,
            "collector_sha256": fingerprint["sha256"][COLLECTOR_NAME],
        }
        if phase == "components":
            record["component_timing_revision"] = COMPONENT_TIMING_REVISION
        try:
            if not Path("/sys/module/amdgpu").exists():
                loaded = run_command(
                    [
                        "sudo",
                        "-n",
                        "modprobe",
                        "amdgpu",
                        "gpu_recovery=1",
                        "halt_if_hws_hang=1",
                    ],
                    timeout=180,
                )
                record["driver_load"] = loaded
                if loaded["returncode"] != 0:
                    raise RuntimeError(
                        "Unable to load amdgpu with the required parameters"
                    )
            record["precheck"] = probe_gpus(args.container)
            if source_fingerprint() != fingerprint:
                raise RuntimeError(
                    "Source changed before measurement; use a fresh output JSON"
                )
            print("START", model, tokens, phase, number, flush=True)
            with log.open("w") as stream:
                completed = subprocess.run(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout + 120,
                    check=False,
                )
            record["returncode"] = completed.returncode
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            record["validation_error"] = str(error)
        if "precheck" not in record:
            record["precheck"] = probe_gpus(args.container)
        record["postcheck"] = probe_gpus(args.container)
        try:
            ranks = [case / f"rank{rank}.json" for rank in range(4)]
            record["ranks"] = [json.loads(p.read_text()) for p in ranks if p.is_file()]
            summary_file = case / "summary.json"
            if phase == "overall" and summary_file.is_file():
                summary = json.loads(summary_file.read_text())
                if len(summary) != 1:
                    raise RuntimeError("Expected one benchmark summary row")
                record["summary"] = summary[0]
            if record.get("validation_error"):
                raise RuntimeError(record["validation_error"])
            if record.get("returncode") != 0:
                raise RuntimeError(
                    f"Worker exited with returncode={record.get('returncode')}"
                )
            if len(record["ranks"]) != 4:
                raise RuntimeError("Expected four rank outputs")
            if sorted(r["rank"] for r in record["ranks"]) != list(range(4)):
                raise RuntimeError("Missing or duplicated rank output")
            if phase == "overall":
                summary = record.get("summary", {})
                if summary.get("accuracy") != "PASS":
                    raise RuntimeError("Benchmark accuracy did not pass")
                record["times_us"] = aggregate_round_times(record)
            else:
                record["times_us"] = aggregate_round_times(record)
                if not all(
                    r["checks"] and all(v is True for v in r["checks"].values())
                    for r in record["ranks"]
                ):
                    raise RuntimeError("Independent component validation failed")
                record["work"] = {
                    k: statistics.mean(r["work"][k] for r in record["ranks"])
                    for k in record["ranks"][0]["work"]
                }
            if (
                Path("/proc/sys/kernel/random/boot_id").read_text().strip() != boot
                or source_fingerprint() != fingerprint
            ):
                raise RuntimeError(
                    "Boot or source fingerprint changed during this round"
                )
            record["valid_performance"] = True
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            subprocess.SubprocessError,
        ) as error:
            record["validation_error"] = str(error)
            if isinstance(error, MetricError):
                record["failed_metrics"] = list(error.metrics)
        if not record["valid_performance"]:
            record["failed_metrics"] = unavailable_metrics(record)
            record["log_tail"] = (
                "\n".join(log.read_text(errors="replace").splitlines()[-160:])
                if log.is_file()
                else ""
            )
            details = [
                line.strip()
                for line in record["log_tail"].splitlines()
                if any(
                    marker in line
                    for marker in (
                        "Memory access fault",
                        "failed (exitcode:",
                        "AssertionError:",
                        "RuntimeError:",
                    )
                )
            ]
            if details:
                record["worker_error"] = " | ".join(details[:3])
                record["validation_error"] += "; " + record["worker_error"]
        record["finished_utc"] = datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat()
        if record["valid_performance"]:
            print(
                "PASS", model, tokens, phase, number, console_result(record), flush=True
            )
        else:
            print("FAIL", failure_message(record), console_result(record), flush=True)
        return record


def finish_case(case):
    phases = case["rounds"]
    if any(len(phases[p]) != ROUND_COUNT for p in ("overall", "components")):
        return
    if not all(r["valid_performance"] for rows in phases.values() for r in rows):
        return
    times = {
        k: statistics.median(
            r["times_us"][k]
            for r in phases["overall" if k in TIME_KEYS[:2] else "components"]
        )
        for k in TIME_KEYS
    }
    works = [r["work"] for r in phases["components"]]
    if any(w != works[0] for w in works[1:]):
        raise RuntimeError("Routing/FLOPs/bytes changed across component rounds")
    w = works[0]
    metrics = {
        "dispatch_peer_gb_s": w["dispatch_tx_bytes"] / (3 * times["dispatch"] * 1e3),
        "shared_tflops": w["shared_flops"] / (times["shared"] * 1e6),
        "routed_gemm1_tflops": w["routed_gemm1_flops"] / (times["routed_gemm1"] * 1e6),
        "routed_gemm2_tflops": w["routed_gemm2_flops"] / (times["routed_gemm2"] * 1e6),
        "scatter_peer_gb_s": w["scatter_logical_tx_bytes"]
        / (3 * times["reduce_scatter_rendezvous"] * 1e3),
    }
    case.update(complete=True, times_us=times, metrics=metrics, work=w)


def controller(args):
    global SOURCE_ROOT

    args.output = args.output.resolve()
    plan = {
        "models": args.models,
        "tokens": args.tokens,
        "rounds": ROUND_COUNT,
        "worker_processes": len(args.models) * len(args.tokens) * ROUND_COUNT * 2,
        "overall_rounds": len(args.models) * len(args.tokens) * ROUND_COUNT,
        "component_rounds": len(args.models) * len(args.tokens) * ROUND_COUNT,
        "isolated_kernel_measurements": len(args.models)
        * len(args.tokens)
        * ROUND_COUNT
        * len(SCOPES),
        "warmup": WARMUP,
        "iters": ITERS,
        "layers": LAYERS,
        "profile_table": 0,
        "flydsl": "0.5.0",
        "output": str(args.output),
    }
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    if sys.platform != "linux":
        raise RuntimeError("Run collection on the remote Linux host; plotting is local")
    if Path("/.dockerenv").is_file():
        raise RuntimeError("Run the controller on the host, outside the test container")
    source_root = args.source_root
    if source_root is None and args.output.is_file():
        source_root = json.loads(args.output.read_text()).get("source_snapshot_root")
    if source_root is not None:
        SOURCE_ROOT = Path(source_root).resolve()
        if not (SOURCE_ROOT / "megamoe_perf_source.json").is_file():
            raise RuntimeError("Missing frozen-workload manifest in --source-root")
    container = run_command(
        ["docker", "inspect", "--format", "{{.State.Running}}", args.container]
    )
    if container["returncode"] != 0 or container["stdout"].strip() != "true":
        raise RuntimeError(
            "The specified test container must already be running: "
            + json.dumps(container)
        )
    fingerprint = source_fingerprint()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        data = json.loads(args.output.read_text())
        if data["plan"] != plan:
            raise RuntimeError(
                "Existing JSON belongs to a different plan; choose a new --output"
            )
        resume_source(data, fingerprint)
    else:
        data = {
            "schema_version": 1,
            "complete": False,
            "plan": plan,
            "source": fingerprint,
            "statistics": {
                "benchmark": "original bench_mega_moe.py; rank-local upper median / 8, four-rank mean, three-round median",
                "components": "five separate single-kernel graphs; HIP event; 20-sample upper median per rank, four-rank mean, three-round median",
                "fits": "all 17 points; constrained least-squares rising line followed by a plateau",
                "scatter_bandwidth_basis": "live remote BF16 logical partial bytes, before reversible wire encoding",
                "gemm_flops_basis": "benchmark dense WMMA FLOPs for padded M rows; SiLU/quant ops excluded",
                "memory_policy": "unchanged; no process-level MPOL_BIND is set",
            },
            "models": {
                name: {
                    "configuration": {
                        "EP": 4,
                        "routing": "uniform",
                        "shared_per_rank": 1,
                        **MODELS[name],
                    },
                    "cases": {
                        str(t): {
                            "tokens_per_rank": t,
                            "token_group": "anchor" if t in ANCHORS else "non_aligned",
                            "complete": False,
                            "rounds": {"overall": [], "components": []},
                        }
                        for t in args.tokens
                    },
                }
                for name in args.models
            },
        }
    data["statistics"][
        "gpu_idle_policy"
    ] = "pre/post snapshots only; busy or unknown idle state does not gate execution or validation; root->uniq activity locks retained"
    data["statistics"]["component_timing_revision"] = COMPONENT_TIMING_REVISION
    data["statistics"].pop("reference_blas_policy", None)
    data["statistics"]["reference_policy"] = (
        "new overall rounds use the original GPU FP32 reference with "
        "hipBLAS/rocBLAS (preferred cublas; rocBLAS's internal hipBLASLt "
        "delegation disabled before worker startup) and per-primitive synchronization "
        "after both timing scopes; inputs, weights, routing and tolerance are unchanged"
    )
    for model in data["models"].values():
        for case in model["cases"].values():
            case["token_group"] = (
                "anchor" if case["tokens_per_rank"] in ANCHORS else "non_aligned"
            )
    if SOURCE_ROOT != ROOT:
        data["source_snapshot_root"] = str(SOURCE_ROOT)
    write_json(args.output, data)
    print("GPU_IDLE_POLICY record_only; activity_locks=enabled", flush=True)
    for model in args.models:
        for tokens in args.tokens:
            case = data["models"][model]["cases"][str(tokens)]
            for number in range(1, ROUND_COUNT + 1):
                for phase in ("overall", "components"):
                    rows = case["rounds"][phase]
                    existing = next(
                        (
                            r
                            for r in rows
                            if r["round"] == number and r["valid_performance"]
                        ),
                        None,
                    )
                    if existing is not None:
                        continue
                    try:
                        record = run_round(
                            args, phase, model, tokens, number, fingerprint
                        )
                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        TypeError,
                        RuntimeError,
                        subprocess.SubprocessError,
                    ) as error:
                        record = {
                            "phase": phase,
                            "round": number,
                            "workload": workload_description(model, tokens),
                            "valid_performance": False,
                            "gpu_idle_required": False,
                            "failed_metrics": list(phase_metrics(phase)),
                            "validation_error": str(error),
                            "precheck": {"idle": None, "verified": False},
                            "postcheck": {"idle": None, "verified": False},
                        }
                        print("FAIL", failure_message(record), flush=True)
                    previous = [r for r in rows if r["round"] == number]
                    if previous:
                        case.setdefault("failed_attempts", []).extend(previous)
                    rows[:] = [r for r in rows if r["round"] != number] + [record]
                    rows.sort(key=lambda r: r["round"])
                    if not record["valid_performance"]:
                        write_json(args.output, data)
                        raise RuntimeError(
                            "测试已中断；"
                            + failure_message(record)
                            + "；失败记录："
                            + str(args.output)
                        )
                    try:
                        finish_case(case)
                    except (ValueError, KeyError, TypeError, RuntimeError) as error:
                        case["validation_error"] = str(error)
                        failure = {
                            "phase": phase,
                            "round": number,
                            "workload": workload_description(model, tokens),
                            "failed_metrics": list(TIME_KEYS),
                            "validation_error": str(error),
                        }
                        print("FAIL", failure_message(failure), flush=True)
                        write_json(args.output, data)
                        raise RuntimeError(
                            "测试已中断；"
                            + failure_message(failure)
                            + "；失败记录："
                            + str(args.output)
                        ) from error
                    write_json(args.output, data)
    data["complete"] = all(
        c["complete"] for m in data["models"].values() for c in m["cases"].values()
    )
    write_json(args.output, data)
    print("SWEEP_COMPLETE", args.output, flush=True)


def worker_imports():
    import aiter
    import flydsl
    import torch

    from aiter.jit.utils.chip_info import get_gfx_runtime
    from op_tests.multigpu_tests import bench_mega_moe as bench

    if flydsl.__version__ != "0.5.0" or get_gfx_runtime() != "gfx1250":
        raise RuntimeError(
            f"Required FlyDSL 0.5.0/gfx1250; got {flydsl.__version__}/{get_gfx_runtime()}"
        )
    if (
        Path(bench.__file__).resolve()
        != ROOT / "op_tests/multigpu_tests/bench_mega_moe.py"
    ):
        raise RuntimeError("Imported benchmark is outside the selected repository")
    if Path(aiter.__file__).resolve() != ROOT / "aiter/__init__.py":
        raise RuntimeError("Imported aiter package is outside the selected repository")
    if torch.cuda.device_count() != 4:
        raise RuntimeError("Expected four visible GPUs")
    return torch, bench


def overall_worker(args):
    torch, bench = worker_imports()
    original_pipeline, original_emit = bench.DeviceMoEPipeline, bench._emit_table
    original_reference, original_dist = bench.RefModel, bench.Dist
    deferred_pipelines = []
    record = {
        "rank": int(os.environ["RANK"]),
        "statistics": {},
        "benchmark_arguments": benchmark_arguments(args.model, args.token),
    }

    def progress(stage):
        record["stage"] = stage
        write_json(args.case_dir / f"rank{record['rank']}.json", record)

    progress("initializing")

    class RecordingPipeline(original_pipeline):
        def setup(self, x0):
            progress("pipeline_setup")
            super().setup(x0)
            unique = getattr(self.mega, "_uniq", None)
            if (
                unique is None
                or self.fuse_shared_routed_expert
                or not unique.fuse_dispatch_shared
            ):
                raise RuntimeError(
                    "Benchmark did not select the four-stage separate shared/routed path"
                )
            record["shared_configuration"] = self.uniq_shared_configuration
            record["route_configuration"] = self.uniq_route_configuration
            progress("pipeline_ready")

        def _bench_graph(self, graph, warmup, iters, replays_per_sample=1):
            scope = "megamoe" if graph is self.graph_megamoe else "full"
            record["active_metric"] = (
                TIME_KEYS[0] if scope == "megamoe" else TIME_KEYS[1]
            )
            progress("timing_" + scope)
            result = super()._bench_graph(graph, warmup, iters, replays_per_sample)
            record["statistics"][scope] = result
            record["active_metric"] = None
            write_json(args.case_dir / f"rank{record['rank']}.json", record)
            return result

        def final_output(self):
            progress("accuracy_snapshot")
            result = super().final_output()
            progress("accuracy_snapshot_done")
            return result

        def teardown(self):
            # Keep graph pools, SDMA contexts and peer mappings alive while
            # the original benchmark evaluates its FP32 reference. Only the
            # cleanup lifetime changes; samples and reference math do not.
            torch.cuda.synchronize()
            if bench.dist.is_initialized():
                bench.dist.barrier()
            if self not in deferred_pipelines:
                deferred_pipelines.append(self)
            progress("resources_retained_for_reference")

    class RecordingReference(original_reference):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            self.reference_layer = 0

        def layer(self, x, ids, wts):
            record["reference_layer"] = self.reference_layer
            progress("fp32_reference_layer")
            result = super().layer(x, ids, wts)
            torch.cuda.synchronize()
            self.reference_layer += 1
            return result

        def _expert(self, g):
            record["reference_expert"] = int(g)
            progress("fp32_reference_weights")
            result = super()._expert(g)
            torch.cuda.synchronize()
            return result

        def _ffn(self, x, w1d, w2d):
            # Separate asynchronous input indexing from each original FP32
            # FFN primitive. This instrumentation is outside both timed graphs.
            record["reference_ffn_inputs"] = {
                name: {
                    "shape": list(value.shape),
                    "stride": list(value.stride()),
                    "device": str(value.device),
                    "dtype": str(value.dtype),
                    "data_ptr": value.data_ptr(),
                }
                for name, value in (("x", x), ("w1d", w1d), ("w2d", w2d))
            }
            progress("fp32_reference_ffn_input")
            torch.cuda.synchronize()
            progress("fp32_reference_ffn_gemm1")
            gate, up = (x @ w1d.t()).chunk(2, dim=-1)
            torch.cuda.synchronize()
            progress("fp32_reference_ffn_activation")
            activated = torch.nn.functional.silu(gate) * up
            torch.cuda.synchronize()
            progress("fp32_reference_ffn_gemm2")
            result = activated @ w2d.t()
            torch.cuda.synchronize()
            return result

        def run(self, x0, routings):
            record["reference_compute_device"] = str(x0.device)
            record["reference_rocblas_use_hipblaslt"] = os.environ.get(
                "ROCBLAS_USE_HIPBLASLT"
            )
            previous_blas = torch.backends.cuda.preferred_blas_library()
            record["reference_blas_backend_before"] = str(previous_blas)
            try:
                # Select hipBLAS/rocBLAS only for the post-measurement FP32 reference.
                # The hipBLASLt path has faulted at small, non-aligned expert rows.
                record["reference_blas_backend"] = str(
                    torch.backends.cuda.preferred_blas_library("cublas")
                )
                progress("fp32_reference")
                result = super().run(x0, routings)
                torch.cuda.synchronize()
                progress("fp32_reference_done")
                return result
            finally:
                torch.backends.cuda.preferred_blas_library(previous_blas)

    class RecordingDist(original_dist):
        def shutdown(self):
            torch.cuda.synchronize()
            if bench.dist.is_initialized():
                bench.dist.barrier()
            progress("cleanup")
            for pipeline in deferred_pipelines:
                original_pipeline.teardown(pipeline)
            deferred_pipelines.clear()
            torch.cuda.synchronize()
            if bench.dist.is_initialized():
                bench.dist.barrier()
            progress("cleanup_done")
            return super().shutdown()

    def emit(name, rows, *values, **kwargs):
        if name == "mega_moe summary":
            write_json(args.case_dir / "summary.json", rows)
            progress("accuracy_done")
        return original_emit(name, rows, *values, **kwargs)

    bench.DeviceMoEPipeline, bench._emit_table = RecordingPipeline, emit
    bench.RefModel, bench.Dist = RecordingReference, RecordingDist
    sys.argv = [
        str(ROOT / "op_tests/multigpu_tests/bench_mega_moe.py"),
        *record["benchmark_arguments"],
    ]
    bench.main()


def single_kernel_graph(graph):
    from aiter.ops.asm.asm_utils import load_hip

    hip = load_hip()
    hip.hipGraphGetNodes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    hip.hipGraphGetNodes.restype = ctypes.c_int
    hip.hipGraphNodeGetType.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    hip.hipGraphNodeGetType.restype = ctypes.c_int
    count = ctypes.c_size_t()
    status = hip.hipGraphGetNodes(graph.raw_cuda_graph(), None, ctypes.byref(count))
    if status != 0:
        raise RuntimeError(f"hipGraphGetNodes failed: {status}")
    if count.value != 1:
        raise RuntimeError(
            f"Expected one isolated kernel graph node, got {count.value}"
        )
    nodes = (ctypes.c_void_p * count.value)()
    status = hip.hipGraphGetNodes(graph.raw_cuda_graph(), nodes, ctypes.byref(count))
    if status != 0:
        raise RuntimeError(f"hipGraphGetNodes failed: {status}")
    node_type = ctypes.c_int()
    status = hip.hipGraphNodeGetType(nodes[0], ctypes.byref(node_type))
    if status != 0 or node_type.value != 0:  # hipGraphNodeTypeKernel
        raise RuntimeError(
            f"Expected a kernel node, got type={node_type.value}, status={status}"
        )
    return count.value


def event_scope(torch, context, callback, prepare=None):
    if prepare is not None:
        prepare()
    callback()  # JIT compilation/eager reference, outside the graph and events.
    torch.cuda.synchronize()
    context.comm.barrier()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(graph):
            callback()
        graph_nodes = single_kernel_graph(graph)
        graph.instantiate()
        for _ in range(WARMUP):
            if prepare is not None:
                prepare()
            graph.replay()
        torch.cuda.synchronize()
        context.comm.barrier()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
        stops = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
        for start, stop in zip(starts, stops):
            if prepare is not None:
                prepare()
            start.record()
            graph.replay()
            stop.record()
        stops[-1].synchronize()
        raw = [start.elapsed_time(stop) * 1000 for start, stop in zip(starts, stops)]
        context.comm.barrier()
        return {
            "raw_us": raw,
            "upper_median_us": upper_median(raw),
            "mean_us": statistics.mean(raw),
            "warmup": WARMUP,
            "iters": ITERS,
            "kernel_launches_per_replay": graph_nodes,
            "graph_nodes": graph_nodes,
            "timing": "HIP event around one isolated kernel graph",
        }
    finally:
        graph.reset()


def make_component_fixture(torch, bench, args):
    m, context = MODELS[args.model], bench.Dist()
    device = torch.device("cuda", context.local_rank)
    data_dist = bench.resolve_data_init("norm")
    spec = bench.resolve_spec("a4w4_mxfp4")
    spec["dispatch_wire"] = "fp4"
    w1, w2, sw1, sw2 = bench.make_shared_weights(
        m["experts"],
        m["hidden"],
        m["inter"],
        torch.bfloat16,
        device,
        n_shared=1,
        seed=bench._WEIGHT_SEED,
        data_dist=data_dist,
    )
    x = bench.fill(
        (args.token, m["hidden"]),
        data_dist,
        bench.make_generator(1000 + context.rank, device=device),
        dtype=torch.bfloat16,
        device=device,
    )
    routes = bench.make_routings(
        1,
        args.token,
        m["experts"],
        m["topk"],
        device,
        seed=4242 + 100 * context.rank,
        expert_balance=False,
        routing="uniform",
    )
    routes = bench.shared_dispatch_routings(routes, m["experts"] // 4, context.rank, 1)
    pipe = bench.DeviceMoEPipeline(
        context,
        m["experts"],
        m["hidden"],
        m["inter"],
        m["topk"],
        spec,
        1,
        w1,
        w2,
        sw1,
        sw2,
        routes,
        args.token,
        stage1_fused=True,
        stage2_fused=True,
        rmsnorm_backend="hip",
        fuse_shared_routed_expert=False,
        fuse_dispatch_shared_expert=True,
        shared_expert_compute_type="a8w8" if args.model == "h5120" else "a4w4",
    )
    pipe.setup(x)  # Allocation/configuration only; no full-chain benchmark/capture.
    unique = getattr(pipe.mega, "_uniq", None)
    if unique is None or not unique.fuse_dispatch_shared:
        raise RuntimeError("Missing four-stage unique-comm operator")
    return pipe, unique, pipe._rmsnorm(x), routes[0]


def isolated_roles(unique, ids, weights, gemm_weights):
    from aiter.ops.flydsl import uniq_moe_gfx1250 as module
    from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg

    if unique.hidden == 5120:
        from aiter.ops.flydsl.kernels.uniq_comm.shared8_dispatch_optimized import (
            build_shared8_dispatch_optimized as builder,
        )
    else:
        from aiter.ops.flydsl.kernels.uniq_comm.shared_dispatch import (
            build_shared128_fused as builder,
        )
    kernels = {
        "shared": builder(**unique._shared_kernel_config, role_mask=1),
        "dispatch": builder(**unique._shared_kernel_config, role_mask=2),
    }
    # Obtain the real production ABI without duplicating its raw-pointer list.
    captured, launch = [], module._run_compiled

    def capture(kernel, *values, **kwargs):
        captured.append((kernel, values, kwargs))

    module._run_compiled = capture
    try:
        unique._shared_dispatch_inputs(ids, weights, gemm_weights)
    finally:
        module._run_compiled = launch
    if len(captured) != 1 or captured[0][2]:
        raise RuntimeError("Production shared/dispatch ABI changed")
    values = captured[0][1]
    for kernel in kernels.values():
        if len(inspect.signature(kernel.func).parameters) != len(values):
            raise RuntimeError(
                "Role-mask kernel signature differs from the production ABI"
            )
    return {
        # Resolve the stream at each invocation, including graph capture.
        # Keeping the eager stream would launch outside the captured graph.
        name: (lambda kernel=kernel: launch(kernel, *values[:-1], current_stream_arg()))
        for name, kernel in kernels.items()
    }, kernels


def bit_check(torch, expected, actual, label):
    from aiter.test_common import checkAllclose

    left, right = (
        expected.contiguous().view(torch.uint8).flatten(),
        actual.contiguous().view(torch.uint8).flatten(),
    )
    if left.shape != right.shape:
        raise AssertionError(label + " shape mismatch")
    for first in range(0, left.numel(), 1 << 20):
        a, b = left[first : first + (1 << 20)], right[first : first + (1 << 20)]
        error = checkAllclose(a.float(), b.float(), rtol=0, atol=0, msg=label)
        if error != 0 or not torch.equal(a, b):
            raise AssertionError(label + " byte mismatch")


def sample_bytes(torch, tensor):
    data = tensor.view(torch.uint8).flatten()
    count = min(data.numel(), 65536)
    return torch.cat((data[:count], data[-count:])).clone()


def component_worker(args):
    record = {
        "rank": int(os.environ["RANK"]),
        "measurements": {},
        "checks": {},
        "active_scope": None,
        "status": "preparing",
    }
    rank_file = args.case_dir / f"rank{record['rank']}.json"
    write_json(rank_file, record)

    def progress(scope, status):
        # Persist progress only outside the HIP-event interval.
        record.update(active_scope=scope, status=status)
        write_json(rank_file, record)

    torch, bench = worker_imports()
    from aiter.test_common import checkAllclose

    pipe, unique, x, (ids, weights) = make_component_fixture(torch, bench, args)
    context = pipe.dist_ctx
    gemm_weights = unique._weights(pipe.w1_a, pipe.w2_a, pipe.w1_s, pipe.w2_s)
    roles, kernels = isolated_roles(unique, ids, weights, gemm_weights)
    prepare_dispatch = lambda: unique._quantize(x)
    # Individual preparation stages create actual routed inputs. No fused
    # dispatch/shared or whole-MegaMoE graph is run in this worker.
    prepare_dispatch()
    roles["dispatch"]()
    roles["shared"]()
    unique._route_inputs()
    unique._gemm(1, gemm_weights)
    unique._gemm(2, gemm_weights)
    torch.cuda.synchronize()
    pipe.comm.barrier()
    row_indices = sorted(
        set(
            [0, 1, args.token // 2, args.token - 2, args.token - 1]
            + [i * (args.token - 1) // 127 for i in range(128)]
        )
    )
    positions = torch.tensor(row_indices, dtype=torch.long, device=x.device)
    source = (
        unique.q[positions].cpu(),
        unique.qs[positions].cpu(),
        ids[positions, : unique.route_k].cpu(),
        weights[positions, : unique.route_k].cpu(),
    )
    dispatch_reference = context.gather_objects(source)
    eager = {
        "shared": sample_bytes(torch, unique.shared_out),
        "routed_gemm1": (
            sample_bytes(torch, unique.a2),
            sample_bytes(torch, unique.s2),
        ),
        "routed_gemm2": sample_bytes(torch, unique.grouped),
    }
    gemm_work = bench._standalone_moe_gemm_work(pipe)
    p2p_work = bench._standalone_moe_p2p_work(pipe, context.rank, 4)
    work = {
        "shared_flops": gemm_work["shared GEMM1+GEMM2"]["flops"],
        "routed_gemm1_flops": gemm_work["routed GEMM1"]["flops"],
        "routed_gemm2_flops": gemm_work["routed GEMM2"]["flops"],
        "dispatch_tx_bytes": p2p_work["dispatch"]["payload_bytes"]
        + p2p_work["dispatch"]["metadata_bytes"],
        "scatter_logical_tx_bytes": p2p_work["scatter"]["payload_bytes"],
        "scatter_tx_rows": p2p_work["scatter"]["tx_rows"],
        "routed_useful_rows": gemm_work["routed GEMM1"]["useful_rows"],
        "routed_padded_rows": gemm_work["routed GEMM1"]["padded_rows"],
    }
    callbacks = {
        **roles,
        "routed_gemm1": lambda: unique._gemm(1, gemm_weights),
        "routed_gemm2": lambda: unique._gemm(2, gemm_weights),
        "reduce_scatter_rendezvous": unique._reduce_and_scatter,
    }
    measurements = record["measurements"]
    record["work"] = work
    for scope in SCOPES:
        progress(scope, "timing")
        measurements[scope] = event_scope(
            torch,
            pipe,
            callbacks[scope],
            prepare_dispatch if scope == "dispatch" else None,
        )
        progress(None, "measured")
        print(
            "ISOLATED_KERNEL",
            context.rank,
            scope,
            measurements[scope]["upper_median_us"],
            flush=True,
        )
    progress("dispatch", "validating")
    for origin, reference in enumerate(dispatch_reference):
        received = [
            unique.recv_q[origin * args.token + positions],
            unique.recv_s[origin * args.token + positions],
            unique.recv_ids[origin * args.token + positions],
            unique.recv_weights[origin * args.token + positions],
        ]
        for expected, actual in zip(reference, received):
            bit_check(
                torch, expected.to(x.device), actual, "dispatch sampled source bytes"
            )
    record["checks"]["dispatch_sampled_bytes"] = True
    progress("shared", "validating")
    bit_check(
        torch,
        eager["shared"],
        sample_bytes(torch, unique.shared_out),
        "shared replay stability",
    )
    record["checks"]["shared_eager_replay_stability"] = True
    progress("routed_gemm1", "validating")
    bit_check(
        torch,
        eager["routed_gemm1"][0],
        sample_bytes(torch, unique.a2),
        "G1 replay payload stability",
    )
    bit_check(
        torch,
        eager["routed_gemm1"][1],
        sample_bytes(torch, unique.s2),
        "G1 replay scales stability",
    )
    record["checks"]["G1_eager_replay_stability"] = True
    progress("routed_gemm2", "validating")
    bit_check(
        torch,
        eager["routed_gemm2"],
        sample_bytes(torch, unique.grouped),
        "G2 replay stability",
    )
    record["checks"]["G2_eager_replay_stability"] = True
    progress("reduce_scatter_rendezvous", "validating")
    # Independent sampled FP32 reduce -> BF16 partial reference, followed by
    # the existing decoder/combine outside the measured scatter event.
    local_partials = []
    for origin in range(4):
        mapping = unique.routes[origin * args.token + positions]
        partial = torch.zeros(
            (len(positions), unique.hidden), dtype=torch.float32, device=x.device
        )
        for slot in range(unique.route_k):
            valid = mapping[:, slot] >= 0
            partial[valid] += unique.grouped[0, mapping[valid, slot].long()].float()
        local_partials.append(partial.to(torch.bfloat16).cpu())
    all_partials = context.gather_objects(local_partials)
    expected = torch.zeros(
        (len(positions), unique.hidden), dtype=torch.float32, device=x.device
    )
    for peer in range(4):
        expected += all_partials[peer][context.rank].to(x.device).float()
    expected += unique.shared_out[0, positions].float()
    expected = expected.to(torch.bfloat16)
    unique._final_combine(ids)
    torch.cuda.synchronize()
    error = checkAllclose(
        expected.float(),
        unique.output[positions].float(),
        rtol=1e-2,
        atol=1e-2,
        msg="sampled independent reduce/scatter/combine reference",
    )
    if error != 0:
        raise AssertionError("Scatter reference check failed")
    record.update(
        flydsl="0.5.0",
        gemm_work=gemm_work,
        p2p_work=p2p_work,
        kernel_configuration={
            name: kernel.fused_info for name, kernel in kernels.items()
        },
        lossless_scatter=unique.lossless_scatter,
        routing_layer=0,
        validation_sample_rows=row_indices,
        checks={
            "dispatch_sampled_bytes": True,
            "shared_eager_replay_stability": True,
            "G1_eager_replay_stability": True,
            "G2_eager_replay_stability": True,
            "sampled_scatter_reference": True,
        },
        numerical_accuracy_note="GEMM numerical accuracy is checked by the independent eight-layer benchmark rounds",
        active_scope=None,
        status="complete",
    )
    write_json(rank_file, record)
    pipe.comm.barrier()
    pipe.teardown()
    context.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--container", default="hyg_fyd1")
    parser.add_argument(
        "--source-root",
        type=Path,
        help="use a frozen workload workspace; the output JSON remembers this directory",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "my_code/megamoe_perf_sweep.json"
    )
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODELS), default=list(MODELS)
    )
    parser.add_argument("--tokens", nargs="+", type=int, default=list(TOKENS))
    parser.add_argument(
        "--timeout", type=int, default=1800, help="per worker-process timeout, seconds"
    )
    parser.add_argument(
        "--plan", action="store_true", help="print the fixed sweep without GPU work"
    )
    parser.add_argument(
        "--worker", choices=("overall", "components"), help=argparse.SUPPRESS
    )
    parser.add_argument("--model", choices=tuple(MODELS), help=argparse.SUPPRESS)
    parser.add_argument("--token", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--case-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.model is None or args.token is None or args.case_dir is None:
            parser.error("worker arguments are incomplete")
        (overall_worker if args.worker == "overall" else component_worker)(args)
    else:
        if args.timeout <= 0:
            parser.error("--timeout must be positive")
        if len(set(args.tokens)) != len(args.tokens) or any(
            t not in TOKENS for t in args.tokens
        ):
            parser.error(
                "--tokens must be distinct values from the requested 17-size sweep"
            )
        if len(set(args.models)) != len(args.models):
            parser.error("--models must be distinct")
        controller(args)


if __name__ == "__main__":
    main()
