# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-rank gfx1250 DSV4.1 Flash A4W4 IOD comparison, without communication.

Run from the repository root on a LOC1 system:
    AITER_MOE_EXPERT_BALANCE=false python op_tests/flydsl_tests/bench_dsv41_ep16_iod.py

Set balance=true for round-robin routing. Fake EP16 routes 960 inputs to
six of the 24 local experts each. Compare the defaults and a control with
the K4 launch recipe on both sides, without changing the off-side weights.
The last case models 960 already dispatched routes, using the EP CSV row
but not the remote scatter. Each child process packs just one W13/W2 pair.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch


def measure(func):
    import torch

    for _ in range(5):
        func()
    graph = torch.cuda.CUDAGraph()
    repeats = 10
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(repeats):
            output = func()
    for _ in range(10):
        graph.replay()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(51):
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000 / repeats)
    return output, median(times)


def run_seed(seed):
    import test_flydsl_grouped_gemm as runner
    import torch

    from aiter import test_common
    from aiter.ops.flydsl import grouped_moe_gfx1250 as gm
    from aiter.ops.flydsl import iod_locality as iod

    runner.set_data_format("a4w4")
    fused = runner.fused_moe
    lookup = gm._find_grouped_config
    shuffle = runner.moe_shuffle_weight_scale
    enabled = int(os.environ["AITER_IOD_PLACE"])
    packed = {}

    def shared(w, scale, *args, **kwargs):
        key = "W13" if kwargs.get("gate_up") else "W2"
        if key not in packed:
            packed[key] = shuffle(w, scale, *args, **kwargs)
        return packed[key]

    def case(k, *, matched=False):
        record = {}
        mask = torch.zeros(385, dtype=torch.int32, device="cuda")
        mask[:24] = 1
        count = torch.tensor([960], dtype=torch.int32, device="cuda")

        def invoke(*args, **kwargs):
            kwargs.update(expert_mask=mask, num_local_tokens=count)
            if "route_hash" not in record:
                hist = torch.bincount(args[4].flatten().long(), minlength=24).tolist()
                assert len(hist) == 24 and sum(hist) == 960 * k
                assert (hist == [40 * k] * 24) == runner.AITER_MOE_EXPERT_BALANCE
                record["load"] = [min(hist), max(hist)]
                digest = hashlib.sha256()
                for tensor in (args[4], args[3]):
                    digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
                record["route_hash"] = digest.hexdigest()
            return fused(*args, **kwargs)

        def config(**keys):
            assert keys["token_num"] == 1024 and keys["topk"] == -1
            assert keys["experts"] == 24 and "float4" in str(keys["q_dtype_a"])
            if k == 1:
                keys["ep_fused"] = True
            elif matched:
                # Change only the CSV lookup, not the weight reader or IOD grid.
                keys["iod_k4"] = True
            row = lookup(**keys)
            if k == 1:
                assert row and row["token"] == "1024" and row["expert"] == "24"
            elif enabled or matched:
                assert keys["iod_k4"] and row in iod.k4_schedules()
                record["iod_workers"] = int(row["iod_workers"])
            return row

        def bench(fn, **kwargs):
            calls = []
            with patch.object(gm, "kernel_bench_callable", calls):
                fn()
            kernels = dict(calls)
            f, g = kernels["gemm1"], kernels["gemm2"]
            record["tiles"] = []
            for key, kernel in (("W13", f), ("W2", g)):
                w, scale = packed[key]
                assert kernel.args[2].data_ptr() == w.data_ptr()
                tm, tn, tk = (kernel.keywords["tile_" + x] for x in "mnk")
                record["tiles"].append([tm, tn, tk])
                if k == 6 and (enabled or matched):
                    assert (
                        kernel.keywords.get("iod_workers", 0) == record["iod_workers"]
                    )
                layout = iod.lookup(
                    w, scale, w.shape[1], w.shape[2] * 2, tn, tk, grouped=True
                )
                assert layout == ((138, 4) if enabled else (0, 0)), layout

            def pair():
                f()
                return g()

            output, record["graph"] = measure(fn)
            result = output.clone()
            for name, func in (("pair", pair), ("g1", f), ("g2", g)):
                _, record[name] = measure(func)
            return result, record["graph"]

        with (
            patch.object(runner, "fused_moe", invoke),
            patch.object(runner, "moe_shuffle_weight_scale", shared),
            patch.object(gm, "_find_grouped_config", config),
            patch.object(test_common, "run_perftest", bench),
        ):
            out, ref, _, _ = runner._run_grouped_via_fused_moe(
                experts=24,
                tokens=960,
                topk=k,
                model_dim=5120,
                inter_dim=2304,
                data_format="a4w4",
                activation=runner.ActivationType.Silu,
                bench=True,
                use_bias=False,
                seed=seed,
            )
        record["diff"] = runner._logits_diff(out, ref)
        assert record["diff"] < 0.01
        record["hash"] = hashlib.sha256(
            out.contiguous().view(torch.uint8).cpu().numpy()
        ).hexdigest()
        return record

    with torch.cuda.stream(torch.cuda.Stream()):
        default = case(6)
        return {
            "fake_ep16_defaults": default,
            "fake_ep16_matched": default if enabled else case(6, matched=True),
            "received_routes": case(1),
        }


def compare():
    cfg = Path(__file__).resolve().parents[2] / "aiter/configs/model_configs"
    env = dict(
        os.environ,
        AITER_MOE_EXPERT_BALANCE=os.getenv("AITER_MOE_EXPERT_BALANCE", "true"),
        AITER_MOE_NUM_EXPERT_ACTIVATED="0",
        AITER_FLYDSL_AOT_WARM_UP="0",
        AITER_USE_GROUPED_GEMM="1",
        AITER_CONFIG_GROUPED_FMOE=str(cfg / "dsv41_flash_tuned_grouped_fmoe.csv"),
        FLYDSL_RUNTIME_RUN_ONLY="0",
    )
    # Exercise the installed defaults, not a tuning shell's overrides.
    for key in (
        "EXP_W13",
        "EXP_W2",
        "AITER_MOE_LOC_PW",
        "AITER_CONFIG_MOE_IOD",
        "AITER_CONFIG_MOE_IOD_SCHEDULE",
    ):
        env.pop(key, None)
    trials = []
    with TemporaryDirectory() as temp:
        for seed, order in zip((51, 52, 53, 54), ("01", "10", "10", "01")):
            trial = {}
            for iod in order:
                path = Path(temp) / f"{seed}_{iod}.json"
                subprocess.run(
                    [sys.executable, __file__, "--worker", str(seed), str(path)],
                    env=dict(env, AITER_IOD_PLACE=iod),
                    check=True,
                )
                trial[iod] = json.loads(path.read_text())
            trials.append(trial)
    for mode in ("fake_ep16_defaults", "fake_ep16_matched", "received_routes"):
        for trial in trials:
            off, on = trial["0"][mode], trial["1"][mode]
            for key in ("route_hash", "hash"):
                assert off[key] == on[key], (mode, key)
            if mode != "fake_ep16_defaults":
                assert off["tiles"] == on["tiles"], mode
        print(mode, "tiles off/on:", off["tiles"], on["tiles"])
        print(mode, "expert loads:", [t["0"][mode]["load"] for t in trials])
        for metric in ("graph", "pair", "g1", "g2"):
            a, b = ([t[i][mode][metric] for t in trials] for i in "01")
            drops = [round((1 - y / x) * 100, 3) for x, y in zip(a, b)]
            print(
                f"{metric}: off={median(a):.3f} us on={median(b):.3f} us "
                f"reduction={1 - median(b) / median(a):.2%} per-seed %={drops}"
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        Path(sys.argv[3]).write_text(json.dumps(run_seed(int(sys.argv[2]))))
    else:
        compare()
