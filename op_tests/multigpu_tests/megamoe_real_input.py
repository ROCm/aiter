# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Read real ATOM MoE snapshots and time the production MegaMoE benchmark.

Snapshots store bytes, not pickled model objects. IOD-placed routed weights are
inverted on the CPU and passed through the normal placement API on the new GPU
allocation. The original phase table must not be reused as a new physical map.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np
import torch


def _digest(byte):
    return hashlib.sha256(memoryview(byte.contiguous().numpy()).cast("B")).hexdigest()


def _bytes(value):
    byte = value["bytes"]
    if byte.device.type != "cpu" or byte.dtype != torch.uint8 or _digest(byte) != value["sha256"]:
        raise ValueError("A real-input tensor payload failed its SHA256 or byte ABI check")
    return byte.contiguous()


def _dtype(value):
    name = value.removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported snapshot dtype: {value}")
    return dtype


def _tensor(value, device):
    # Copy byte tensors before viewing float8/packed formats, whose numerical
    # conversion operations need not exist on the CPU.
    result = _bytes(value).to(device).view(_dtype(value["dtype"])).reshape(value["shape"])
    if list(result.stride()) != value["stride"]:
        raise ValueError("The real-input path currently requires its original contiguous tensor ABI")
    return result


def unplace_routed_pair(weight, scale, phase, placement):
    """Invert iod_locality._place without reading or probing a GPU.

    Each phase mask identifies the saved physical granule of its logical unit.
    The masks are data-layout metadata here, independent of the new allocation.
    Work in small unit batches to avoid materializing a second large index map.
    """
    N, K = placement["N"], placement["K"]
    tn, tk = placement["tile"]
    group = placement["group"]
    E, nt, kt, rows = weight["shape"][0], N // tn, K // tk, tn // 32
    if tn * tk != 65536 or K % (2 * tk) or nt % group or group < 1:
        raise ValueError("Unsupported saved IOD placement geometry")
    masks = _bytes(phase).numpy().reshape(-1).view(np.uint32).reshape(E * nt, 4)
    wm = masks[:, 0].astype(np.uint64) | (masks[:, 1].astype(np.uint64) << np.uint64(32))
    sm = masks[:, 2].astype(np.uint64) | (masks[:, 3].astype(np.uint64) << np.uint64(32))
    units = np.arange(E * nt, dtype=np.int64)
    expert, n = units // nt, units % nt
    gi, remainder = n // group, n % group
    lu = gi // 2 * group + remainder
    ng = nt // group
    if ng % 2:
        if group % 2:
            raise ValueError("An odd final IOD group needs an even group width")
        lu = np.where(gi == ng - 1, ng // 2 * group + remainder % (group // 2), lu)
    lu += expert * (nt // 2)
    wb = _bytes(weight).numpy().reshape(-1, 16384)
    sb = _bytes(scale).numpy().reshape(-1, 16384)
    out_w = np.empty((E * nt, tn * K // 2), dtype=np.uint8)
    out_s = np.empty((E * nt, rows * K), dtype=np.uint8)
    j = np.arange(2 * kt, dtype=np.int64)
    for lo in range(0, E * nt, 8):
        hi = min(lo + 8, E * nt)
        bits = ((wm[lo:hi, None] >> j.astype(np.uint64)) & np.uint64(1)).astype(np.int64)
        indices = 2 * (lu[lo:hi, None] * (2 * kt) + j) + bits
        tiled = wb[indices].reshape(hi - lo, kt // 2, 2, 2, rows, tk * 8)
        out_w[lo:hi] = tiled.transpose(0, 2, 4, 1, 3, 5).reshape(hi - lo, -1)
        offsets = lu[lo:hi, None] * kt * 2048 + np.arange(kt, dtype=np.int64) * 2048
        granules = offsets // 16384
        shift = granules - (lu[lo:hi, None] * kt * 2048 // 16384)
        bits = ((sm[lo:hi, None] >> shift.astype(np.uint64)) & np.uint64(1)).astype(np.int64)
        indices = 2 * granules + bits
        in_granule = offsets % 16384
        stages = sb[indices[:, :, None], in_granule[:, :, None] + np.arange(2048)]
        out_s[lo:hi] = stages.reshape(hi - lo, kt, rows, tk).transpose(0, 2, 1, 3).reshape(hi - lo, -1)
    return (torch.from_numpy(out_w.reshape(weight["byte_shape"])),
            torch.from_numpy(out_s.reshape(scale["byte_shape"])))


def _runtime_arguments(meta):
    # ATOM _record_tr_graphs records all ranks at the token bucket width;
    # MoriV2ModularKernel._recv_bound sums those execution counts. A replay
    # does not enter Python: the observer's last scalar kwargs can describe a
    # different bucket, whereas the copied GPU width identifies this graph.
    arguments = dict(meta["scalar_arguments"])
    bound = sum(meta["token_counts"])
    bound = bound if bound < 4 * meta["capacity"] else None
    if meta["execution"] != "token_graph" and arguments.get("recv_token_bound") != bound:
        raise ValueError("The eager snapshot disagrees with ATOM's runtime recv-bound policy")
    arguments["recv_token_bound"] = bound
    return arguments


def _check_weight_identity(meta, cached):
    expected = meta.get("canonical_weight_sha256")
    if expected is not None:
        actual = {**cached["canonical_weight_sha256"], **cached["shared_weight_sha256"]}
        if actual != expected:
            raise ValueError("The replay weights differ from the paired actual-model canonical bytes")


def load_real_input(directory, rank, device, weight_cache=None, allocation_cache=None):
    directory = Path(directory)
    path = directory / f"rank{rank}.pt"
    frame = torch.load(path, map_location="cpu", weights_only=True)
    meta = frame["metadata"]
    ordinal = meta.get("layer_ordinal_1based")
    prefixes = meta.get("target_moe_layer_prefixes", [])
    layer = re.search(r"(?:^|\.)layers\.(\d+)\.ffn$", meta.get("layer_prefix", ""))
    if (meta["status"] != "PASS" or meta["rank"] != rank
            or not isinstance(ordinal, int) or not 1 <= ordinal <= len(prefixes)
            or prefixes[ordinal - 1] != meta["layer_prefix"]
            or layer is None or int(layer.group(1)) != meta["layer_id_0based"]
            or not meta.get("placed_layout_recorded")
            or meta["gpu_copy_counters"] != [1, 1, 1]):
        raise ValueError("Incomplete real MoE snapshot, wrong layer identity or missing weight-layout metadata")
    weight_path = Path(meta["weight_file"])
    if not weight_path.exists():
        weight_path = directory / weight_path.name
    cache_key = str(weight_path.resolve())
    if weight_cache is not None and cache_key in weight_cache:
        cached = weight_cache[cache_key]
        if cached["layer_prefix"] != meta["layer_prefix"]:
            raise ValueError("A cached weight allocation belongs to another MoE layer")
        _check_weight_identity(meta, cached)
        tensors = {name: _tensor(value, device) for name, value in frame["tensors"].items()}
        return dict(cached, metadata=meta, tensors=tensors,
            shared_prequant=((tensors["shared_prequant_codes"], tensors["shared_prequant_scales"])
                             if meta.get("shared_prequant_present") else None),
            runtime_scalar_arguments=_runtime_arguments(meta),
            snapshot=str(path), weight_file=str(weight_path))
    stored = torch.load(weight_path, map_location="cpu", weights_only=True)
    if stored["rank"] != rank or stored["layer_prefix"] != meta["layer_prefix"]:
        raise ValueError("Real frame and post-load weights belong to different ranks/layers")
    values, canonical_hashes, placed = stored["tensors"], {}, {}
    canonical = {}
    from aiter.ops.flydsl import iod_locality

    for name, scale_name, place in (("w1", "w1_scale", iod_locality.place_w13),
                                    ("w2", "w2_scale", iod_locality.place_w2)):
        info = stored["placement"].get(name)
        if info:
            w, s = unplace_routed_pair(values[name], values[scale_name], values[info["table_key"]], info)
            canonical_hashes[name], canonical_hashes[scale_name] = _digest(w), _digest(s)
        else:
            w, s = _bytes(values[name]), _bytes(values[scale_name])
            canonical_hashes[name], canonical_hashes[scale_name] = values[name]["sha256"], values[scale_name]["sha256"]
        canonical[name], canonical[scale_name] = w, s
    shared_names = ("shared_w13", "shared_w2", "shared_w13_scale", "shared_w2_scale")
    shared_hashes = {name: values[name]["sha256"] for name in shared_names}
    allocation_key = (stored["layer_prefix"], rank, tuple(sorted(canonical_hashes.items())),
                      tuple(sorted(shared_hashes.items())))
    cached = None if allocation_cache is None else allocation_cache.get(allocation_key)
    if cached is None:
        routed = {}
        for name, scale_name, place in (("w1", "w1_scale", iod_locality.place_w13),
                                       ("w2", "w2_scale", iod_locality.place_w2)):
            w = canonical[name].to(device).view(_dtype(values[name]["dtype"])).reshape(values[name]["shape"])
            s = canonical[scale_name].to(device).view(_dtype(values[scale_name]["dtype"])).reshape(values[scale_name]["shape"])
            # Probe/register the newly allocated storage through the ordinary
            # post-load API; old phase tables only decoded the saved bytes.
            placed[name] = bool(place(w, s, experts_cnt=96)) if name in stored["placement"] else False
            routed[name], routed[scale_name] = w, s
        shared = tuple(_tensor(values[name], device) for name in shared_names)
        cached = {"routed_weights": tuple(routed[name] for name in ("w1", "w2", "w1_scale", "w2_scale")),
                  "shared_weights": shared, "canonical_weight_sha256": canonical_hashes,
                  "shared_weight_sha256": shared_hashes, "restored_iod_placement": placed}
        if allocation_cache is not None:
            allocation_cache[allocation_key] = cached
    tensors = {name: _tensor(value, device) for name, value in frame["tensors"].items()}
    n = meta["execution_width"]
    if (tuple(tensors["x"].shape) != (n, 5120) or tensors["x"].dtype != torch.bfloat16
            or tuple(tensors["ids"].shape) != (n, 6) or tensors["ids"].dtype != torch.int32
            or tensors["weights"].shape != tensors["ids"].shape
            or tensors["weights"].dtype != torch.float32
            or len(meta["token_counts"]) != 4 or meta["token_counts"][rank] != n):
        raise ValueError("The real routed-only input does not match the EP4 DSV4.1 ABI")
    prequant = ((tensors["shared_prequant_codes"], tensors["shared_prequant_scales"])
                if meta.get("shared_prequant_present") else None)
    result = dict(cached, metadata=meta, tensors=tensors, shared_prequant=prequant,
                  runtime_scalar_arguments=_runtime_arguments(meta),
                  snapshot=str(path), weight_file=str(weight_path))
    _check_weight_identity(meta, cached)
    if weight_cache is not None:
        weight_cache[cache_key] = {name: result[name] for name in
            ("routed_weights", "shared_weights", "canonical_weight_sha256", "shared_weight_sha256", "restored_iod_placement")}
        weight_cache[cache_key]["layer_prefix"] = meta["layer_prefix"]
    return result


def _summary(raw):
    return {"raw_us": list(raw), "upper_median_us": sorted(raw)[len(raw) // 2],
            "mean_us": statistics.mean(raw), "median_us": statistics.median(raw),
            "min_us": min(raw), "max_us": max(raw)}


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def run_real_benchmark(args, Pipeline, Dist):
    import flydsl
    from op_tests.multigpu_tests import bench_mega_moe as bench

    context = Dist()
    pipe = None
    try:
        if context.world != 4:
            raise ValueError("Real ATOM layer replay requires four ranks")
        if flydsl.__version__ != "0.5.3":
            raise ValueError(f"Real ATOM replay requires FlyDSL 0.5.3, got {flydsl.__version__}")
        device = torch.device("cuda", context.local_rank)
        spec = bench.resolve_spec("a4w4_mxfp4")
        spec.update(dispatch_wire="fp4", atom_call_path=True, swiglu_limit=10.0)
        root = Path(args.real_moe_input).resolve()
        if (root / f"rank{context.rank}.pt").is_file():
            directories = [root]
        else:
            index = json.loads((root / "real_moe_dataset.json").read_text())
            directories = [root / entry["directory"] for entry in index["cases"]]
        selected = args.real_moe_cases.split(",") if args.real_moe_cases else None
        if selected is not None:
            if len(selected) != len(set(selected)) or any(not name for name in selected):
                raise ValueError("Real-input replay IDs must be unique and nonempty")
            by_replay_id = {}
            for directory in directories:
                metadata = json.loads((directory / f"rank{context.rank}.json").read_text())
                replay_id = metadata.get("replay_id", metadata["case_id"])
                if replay_id in by_replay_id:
                    raise ValueError("The real-input dataset contains a repeated replay ID")
                by_replay_id[replay_id] = directory
            if set(selected) - by_replay_id.keys():
                raise ValueError("The requested real-input replay ID is missing")
            # Preserve the requested order so interleaved A/B rounds can also
            # reverse their case order without changing the timed call.
            directories = [by_replay_id[name] for name in selected]
        cache, allocation_cache, summaries = {}, {}, []
        for directory in directories:
            # Metadata is CPU-only. Every rank selects the same original case.
            leaf_meta = json.loads((directory / f"rank{context.rank}.json").read_text())
            replay_id = leaf_meta.get("replay_id", leaf_meta["case_id"])
            data = load_real_input(directory, context.rank, device, cache, allocation_cache)
            meta, tensors = data["metadata"], data["tensors"]
            execution = "graph" if meta["execution"] == "token_graph" else "eager"
            routing = [(tensors["ids"], tensors["weights"])] * args.layers
            if pipe is not None and pipe.capacity != meta["capacity"]:
                # A changed capacity needs another fixed communication arena.
                torch.cuda.synchronize()
                context.gather_objects(replay_id)
                pipe.teardown()
                pipe = None
            if pipe is None:
                pipe = Pipeline(context, 384, 5120, 2304, 6, spec, args.layers,
                    None, None, None, None, routing, meta["execution_width"],
                    stage1_fused=True, stage2_fused=True, combine_quant="none",
                    rmsnorm_backend=args.rmsnorm_backend, fuse_shared_routed_expert=False,
                    shared_expert_compute_type="a8w8", megamoe_backend=args.megamoe_backend,
                    atom_call_path=True, capacity=meta["capacity"], execution_mode=execution,
                    real_inputs=data)
                pipe.setup(tensors["x"])
            else:
                torch.cuda.synchronize()
                context.gather_objects(replay_id)
                old = pipe.graph_megamoe
                old_layers = pipe.graph
                pipe.graph = pipe.out_static = pipe.x0_static = None
                pipe.graph_megamoe = pipe.out_megamoe_static = pipe.xn_megamoe_static = None
                if hasattr(old, "reset"):
                    old.reset()
                if hasattr(old_layers, "reset"):
                    old_layers.reset()
                del old, old_layers
                changed_weights = pipe.w1_a.data_ptr() != data["routed_weights"][0].data_ptr()
                pipe.ct, pipe.real_inputs, pipe.routings = meta["execution_width"], data, routing
                pipe.token_counts, pipe.execution_mode = tuple(meta["token_counts"]), execution
                pipe.w1_a, pipe.w2_a, pipe.w1_s, pipe.w2_s = data["routed_weights"]
                if changed_weights:
                    # ATOM uses one fixed-capacity MegaMoE operator per model,
                    # with different layer weights passed to forward. Refresh
                    # the shared Expert and binding outside both timed scopes;
                    # retain that model's arena, epochs and compiled handles.
                    pipe._setup_atom_shared()
            summary = _measure_real_case(args, context, pipe, data)
            if context.rank == 0:
                summaries.append(summary)
        if not directories or (selected is not None and set(s["replay_id"] for s in summaries) != set(selected) and context.rank == 0):
            raise ValueError("The real-input case selection is incomplete")
        if context.rank == 0 and args.real_moe_output:
            _save(Path(args.real_moe_output) / "batch_summary.json", {"status": "PASS", "cases": summaries,
                   "weight_allocation_reused_within_layer": True, "fixed_arena_reused_across_layers": True,
                   "process_mpol_bind": False})
    finally:
        if pipe is not None:
            pipe.teardown()
        context.shutdown()


def _measure_real_case(args, context, pipe, data):
    import flydsl

    if args.stage_pair_timing:
        return _measure_real_stage_pairs(args, context, pipe, data)
    meta, tensors = data["metadata"], data["tensors"]
    execution = pipe.execution_mode
    pipe.capture(tensors["x"])
    pipe.bench(warmup=args.warmup, iters=args.iters)
    full_scope_finite = bool(torch.isfinite(pipe.out_static[:meta["effective_input_rows"]]).all())
    pipe.capture_megamoe(tensors["x"])
    pipe.bench_megamoe(warmup=args.warmup, iters=args.iters)
    n = meta["effective_input_rows"]
    output = pipe.out_megamoe_static[:n]
    expected = tensors["expected"][:n]
    difference = output.float() - expected.float()
    relative = (difference.square().sum() / expected.float().square().sum().clamp_min(1e-30)).sqrt().item()
    checks = {"rel_l2_vs_actual_atom": relative, "full_scope_output_finite": full_scope_finite,
              "max_abs_error": difference.abs().max().item(),
              "mean_abs_error": difference.abs().mean().item(),
              "bf16_bit_equal": torch.equal(output.view(torch.uint8), expected.view(torch.uint8)),
              "bf16_different_elements": int((output.view(torch.int16) != expected.view(torch.int16)).sum()),
              "output_sha256": _digest(output.contiguous().view(torch.uint8).cpu())}
    tolerance = 0.01 if args.logits_tol is None else args.logits_tol
    passed = relative < tolerance and full_scope_finite
    rank = {"status": "PASS" if passed else "FAIL", "rank": context.rank,
        "backend": pipe.actual_backend, "case_id": meta["case_id"], "layer_prefix": meta["layer_prefix"],
        "replay_id": meta.get("replay_id", meta["case_id"]),
        "layer_ordinal_1based": meta["layer_ordinal_1based"],
        "flydsl": flydsl.__version__, "execution": execution, "capacity": meta["capacity"],
        "execution_width": meta["execution_width"], "effective_input_rows": n,
        "token_counts": meta["token_counts"], "layers_replayed_per_sample": args.layers,
        "cpu": _summary(pipe.benchmark_samples["megamoe"]),
        "device": _summary(pipe.benchmark_samples["megamoe_device"]), "checks": checks,
        "layers_cpu": _summary(pipe.benchmark_samples["layers"]),
        "layers_device": _summary(pipe.benchmark_samples["layers_device"]),
        "snapshot": data["snapshot"], "weight_file": data["weight_file"],
        "canonical_weight_sha256": data["canonical_weight_sha256"],
        "shared_weight_sha256": data["shared_weight_sha256"],
        "restored_iod_placement": data["restored_iod_placement"],
        "observed_last_python_scalar_arguments": meta["scalar_arguments"],
        "runtime_scalar_arguments": data["runtime_scalar_arguments"],
        "input_sha256": {name: meta["tensors"][name]["sha256"] for name in ("x", "ids", "weights")},
        "shared_prequant_present": meta["shared_prequant_present"],
        "initial_shared_configuration": pipe.uniq_shared_configuration,
        "shared_configuration": (
            dict(pipe.mega._uniq._active_plan["kernels"]["shared_dispatch"].fused_info)
            if pipe.actual_backend == "four-stage"
            else pipe.uniq_shared_configuration
        ),
        "configuration": (pipe.mega._uniq._active_plan["configuration"].bucket
                          if pipe.actual_backend == "four-stage" else None)}
    gathered = context.gather_objects(rank)
    output_root = (Path(args.real_moe_output) / rank["replay_id"] if args.real_moe_output else None)
    if args.real_moe_output:
        _save(output_root / f"rank{context.rank}.json", rank)
    summary = None
    if context.rank == 0:
        summary = {"status": "PASS" if all(r["status"] == "PASS" for r in gathered) else "FAIL",
            "case_id": meta["case_id"], "replay_id": rank["replay_id"],
            "layer_prefix": meta["layer_prefix"], "layer_ordinal_1based": meta["layer_ordinal_1based"],
            "backend": pipe.actual_backend,
            "per_layer_megamoe_us": statistics.mean(r["cpu"]["upper_median_us"] for r in gathered) / args.layers,
            "per_layer_megamoe_device_us": statistics.mean(r["device"]["upper_median_us"] for r in gathered) / args.layers,
            "per_layer_megamoe_mean_us": statistics.mean(r["cpu"]["mean_us"] for r in gathered) / args.layers,
            "per_layer_megamoe_device_mean_us": statistics.mean(r["device"]["mean_us"] for r in gathered) / args.layers,
            "per_layer_us": statistics.mean(r["layers_cpu"]["upper_median_us"] for r in gathered) / args.layers,
            "per_layer_device_us": statistics.mean(r["layers_device"]["upper_median_us"] for r in gathered) / args.layers,
            "per_layer_mean_us": statistics.mean(r["layers_cpu"]["mean_us"] for r in gathered) / args.layers,
            "per_layer_device_mean_us": statistics.mean(r["layers_device"]["mean_us"] for r in gathered) / args.layers,
            "execution": execution, "effective_token_counts": meta["effective_token_counts"],
            "execution_token_counts": meta["token_counts"], "flydsl": flydsl.__version__,
            "measurement": "real_MegaMoE_only_and_residual_chain_no_profiler",
            "layer_scope": "N-layer residual chain starting from the normalized real input; fresh shared prequant per layer; no second RMSNorm",
            "ranks": gathered}
        if args.real_moe_output:
            _save(output_root / "summary.json", summary)
        print("REAL_MOE_RESULT " + json.dumps({key: value for key, value in summary.items() if key != "ranks"}), flush=True)
    if any(r["status"] != "PASS" for r in gathered):
        raise AssertionError(f"Real layer output differs from ATOM: {[r['checks'] for r in gathered]}")
    return summary


def _measure_real_stage_pairs(args, context, pipe, data):
    """Report paired intervals, keeping their raw per-invocation HIP samples."""
    import flydsl

    meta, tensors = data["metadata"], data["tensors"]
    pipe.capture_stage_pairs(tensors["x"])
    pipe.bench_stage_pairs(warmup=args.warmup, iters=args.iters)
    n = meta["effective_input_rows"]
    output, expected = pipe.out_megamoe_static[:n], tensors["expected"][:n]
    difference = output.float() - expected.float()
    relative = (difference.square().sum() / expected.float().square().sum().clamp_min(1e-30)).sqrt().item()
    finite = bool(torch.isfinite(output).all())
    checks = {
        "rel_l2_vs_actual_atom": relative, "output_finite": finite,
        "max_abs_error": difference.abs().max().item(),
        "mean_abs_error": difference.abs().mean().item(),
        "bf16_bit_equal": torch.equal(output.view(torch.uint8), expected.view(torch.uint8)),
        "bf16_different_elements": int((output.view(torch.int16) != expected.view(torch.int16)).sum()),
        "output_sha256": _digest(output.contiguous().view(torch.uint8).cpu()),
    }
    tolerance = 0.01 if args.logits_tol is None else args.logits_tol
    replay_id = meta.get("replay_id", meta["case_id"])
    rank = {
        "status": "PASS" if finite and relative < tolerance else "FAIL",
        "rank": context.rank, "backend": pipe.actual_backend,
        "case_id": meta["case_id"], "replay_id": replay_id,
        "layer_prefix": meta["layer_prefix"], "layer_ordinal_1based": meta["layer_ordinal_1based"],
        "flydsl": flydsl.__version__, "execution": pipe.execution_mode,
        "capacity": meta["capacity"], "execution_width": meta["execution_width"],
        "effective_input_rows": n, "effective_token_counts": meta["effective_token_counts"],
        "token_counts": meta["token_counts"], "moe_calls_per_sample": 1,
        "iters": args.iters, "warmup": args.warmup, "checks": checks,
        "front": _summary(pipe.benchmark_samples["stage_front_device"]),
        "rear": _summary(pipe.benchmark_samples["stage_rear_device"]),
        "total": _summary(pipe.benchmark_samples["stage_total_device"]),
        "snapshot": data["snapshot"], "weight_file": data["weight_file"],
        "canonical_weight_sha256": data["canonical_weight_sha256"],
        "shared_weight_sha256": data["shared_weight_sha256"],
        "restored_iod_placement": data["restored_iod_placement"],
        "runtime_scalar_arguments": data["runtime_scalar_arguments"],
        "input_sha256": {name: meta["tensors"][name]["sha256"] for name in ("x", "ids", "weights")},
        "fresh_shared_input_quant_included": True,
        "boundary": "after_routed_GEMM1_before_GEMM2",
        "explicit_hip_graph_event_nodes": pipe._stage_pair_graph_event_nodes,
        "event_record_method": (
            "hipGraphAddEventRecordNode" if pipe.execution_mode == "graph" else "hipEventRecord"
        ),
        "shared_configuration": (
            dict(pipe.mega._uniq._active_plan["kernels"]["shared_dispatch"].fused_info)
            if pipe.actual_backend in ("four-stage", "a-front-b-rear") else pipe.uniq_shared_configuration
        ),
        "hybrid_configuration": (pipe._front_a_rear_b.configuration
                                 if pipe.actual_backend == "a-front-b-rear" else None),
    }
    gathered = context.gather_objects(rank)
    output_root = Path(args.real_moe_output) / replay_id if args.real_moe_output else None
    if output_root is not None:
        _save(output_root / f"rank{context.rank}.json", rank)
    summary = None
    if context.rank == 0:
        summary = {
            "status": "PASS" if all(item["status"] == "PASS" for item in gathered) else "FAIL",
            "case_id": meta["case_id"], "replay_id": replay_id,
            "layer_prefix": meta["layer_prefix"], "layer_ordinal_1based": meta["layer_ordinal_1based"],
            "backend": pipe.actual_backend, "execution": pipe.execution_mode,
            "effective_token_counts": meta["effective_token_counts"],
            "execution_token_counts": meta["token_counts"], "flydsl": flydsl.__version__,
            "front_us": statistics.mean(item["front"]["upper_median_us"] for item in gathered),
            "rear_us": statistics.mean(item["rear"]["upper_median_us"] for item in gathered),
            "total_us": statistics.mean(item["total"]["upper_median_us"] for item in gathered),
            "measurement": "full_real_MoE_call_two_contiguous_HIP_intervals_no_profiler",
            "statistics": "rank_local_upper_median_then_four_rank_mean",
            "fresh_shared_input_quant_included": True, "moe_calls_per_sample": 1,
            "ranks": gathered,
        }
        if output_root is not None:
            _save(output_root / "summary.json", summary)
        print("REAL_MOE_STAGE_PAIRS " + json.dumps({key: value for key, value in summary.items() if key != "ranks"}), flush=True)
    if any(item["status"] != "PASS" for item in gathered):
        raise AssertionError(f"Real stage-pair output differs from ATOM: {[item['checks'] for item in gathered]}")
    return summary
