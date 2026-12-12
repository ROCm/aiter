# SPDX-License-Identifier: MIT
"""Check gfx1151 public dispatch against portable configs from the Qwen tuning table."""

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open

from aiter.ops.flydsl import gemm_mxfp4_w4a16 as gemm
from aiter.ops.flydsl import gemm_mxfp4_w4a16_config as selector
from op_tests.tuners.tune_mxfp4_w4a16 import _make_problem

# The checkpoint stores each constituent of a fused projection separately.
PROJECTIONS = {
    "gate/up": (0, ("mlp.gate_proj", "mlp.up_proj")),
    "down": (0, ("mlp.down_proj",)),
    "QKVZ": (0, ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")),
    "BA": (0, ("linear_attn.in_proj_b", "linear_attn.in_proj_a")),
    "QKV": (3, ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    "out": (3, ("self_attn.o_proj",)),
}


def load_weights(checkpoint, layer, parts):
    prefix = f"model.language_model.layers.{layer}"
    with safe_open(checkpoint, framework="pt") as handle:
        return [
            torch.cat(
                [handle.get_tensor(f"{prefix}.{part}.{suffix}") for part in parts]
            ).cuda()
            for suffix in ("weight", "weight_scale")
        ]


@torch.inference_mode()
def measure(name, m, weights, scales, prepared, args):
    n, k = prepared.n, prepared.k
    shape = (m, n, k)
    arch = gemm.get_gfx_runtime_for_device(weights.device)
    cus = gemm.get_cu_num_device(weights.device.index)
    if (arch, cus) != ("gfx1151", 40):
        raise ValueError(f"This sweep requires gfx1151 with 40 CUs, found {arch}/{cus}")
    rows = selector._read_tuned_configs(arch, n, k)
    if not rows or m in rows:
        raise ValueError(f"Expected an off-grid M on a measured projection, got {shape}")
    selected = selector.select_mxfp4_w4a16_config(arch, *shape, cus)
    configs = {"selected": selected, "prior": selector._heuristic_config(*shape, cus)}
    for anchor, row in sorted(rows.items()):
        # Small-M configs launch many more workgroups on long prefills.
        if m > 1024 and anchor < 128:
            continue
        config = selector._transfer_config(row, shape)
        if config is not None and config not in configs.values():
            configs[f"M{anchor}"] = config

    x, out, expected = _make_problem(shape, "cuda", weights, scales)
    graphs = {}
    for label, config in configs.items():

        def launch():
            gemm.flydsl_gemm_mxfp4_w4a16(
                x, prepared, out=out, config=None if label == "selected" else config
            )

        out.fill_(float("nan"))
        launch()
        torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)
        graphs[label] = graph

    samples = {label: [] for label in graphs}
    for block in range(args.blocks):
        # Rotate the starting arm and reverse alternate blocks.
        labels = list(graphs)
        offset = (block // 2) % len(labels)
        order = labels[offset:] + labels[:offset]
        for label in reversed(order) if block % 2 else order:
            graph = graphs[label]
            graph.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(args.replays):
                graph.replay()
            end.record()
            end.synchronize()
            samples[label].append(start.elapsed_time(end) * 1000 / args.replays)

    return {
        "name": name,
        "shape": shape,
        "arch": arch,
        "cu_count": cus,
        "configs": {label: asdict(config) for label, config in configs.items()},
        "samples": samples,
        "us": {label: statistics.median(v) for label, v in samples.items()},
        "blocks": args.blocks,
        "replays": args.replays,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="model.safetensors")
    parser.add_argument("--output", type=Path, required=True, help="directory for per-shape JSON")
    parser.add_argument("--m", type=int, nargs="+", required=True)
    parser.add_argument("--projection", choices=PROJECTIONS, nargs="+", default=list(PROJECTIONS))
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--replays", type=int, default=4)
    args = parser.parse_args()
    if min(args.blocks, args.replays, *args.m) < 1:
        parser.error("M, blocks and replays must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.projection:
        weights, scales = load_weights(args.checkpoint, *PROJECTIONS[name])
        prepared = gemm.prepare_gemm_mxfp4_w4a16_weight(weights, scales)
        for m in args.m:
            record = measure(name, m, weights, scales, prepared, args)
            dest = args.output / f"{m}-{prepared.n}-{prepared.k}.json"
            dest.write_text(json.dumps(record, indent=2) + "\n")
            print(record["shape"], record["us"], flush=True)


if __name__ == "__main__":
    main()
