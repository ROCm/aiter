# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
test_gemm_codegen.py — unit tests for gfx-aware GEMM build targeting and dispatch.

Covers:
  - get_build_targets() build-time target selection (chip_info.py)
  - gen_instances filter: CSV row selection per (gfx, cu_num) target
  - write_lookup_header: C++ key format in generated lookup headers
  - Runtime dispatch key selection in gemm_op_a8w8.py et al.

No GPU kernel execution or .so compilation required.  All tests run on CPU
using only pandas and the chip_info / gemm_op_a8w8 Python layers.

Scenarios:
  1. get_build_targets() — env-driven target selection
  2. gen_instances filter — CSV row selection per target GPU
  3. write_lookup_header — C++ key format in generated lookup header
  4. Runtime dispatch key selection — (gfx, cu_num, M, N, K) lookup

Usage:
    python op_tests/test_gemm_codegen.py
    GPU_ARCHS=gfx942 python op_tests/test_gemm_codegen.py
"""

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import textwrap
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

# Ensure the repo-local aiter is imported, not any system/site-packages install.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
# Import arch constants directly from build_targets — no torch dependency.
sys.path.insert(0, os.path.join(_REPO_ROOT, "aiter", "jit", "utils"))
import pandas as pd
from build_targets import (
    GFX_CU_NUMS_MAP,
    filter_tune_df,
    get_build_targets_env,
    target_num_xcds,
)

REPRO_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "configs",
    "gemm_codegen_gfx_filter.csv",
)
REPRO_BPRESHUFFLE_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "configs",
    "gemm_codegen_gfx_filter_bpreshuffle.csv",
)

# GPU targets used throughout this test.  cu_num values match GFX_CU_NUMS_MAP
# in aiter/jit/utils/build_targets.py (re-exported via chip_info.py) — update
# here if that mapping changes.
TARGET_A = ("gfx942", 304)  # MI300X
TARGET_B = ("gfx950", 256)  # MI350
TARGET_C = ("gfx942", 80)  # MI308X — gfx942 with CU_NUM override
TARGETS_GFX942 = [TARGET_A, ("gfx942", 228), TARGET_C]
TARGETS_GFX950 = [TARGET_B, ("gfx950", 128)]

# ---------------------------------------------------------------------------
# Minimal test harness (no external test framework required)
# ---------------------------------------------------------------------------

_passed = _failed = 0


def _check(name: str, condition: bool, detail: str = "") -> None:
    global _passed, _failed
    if condition:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        msg = f"  FAIL  {name}"
        if detail:
            msg += f"\n        {detail}"
        print(msg)


def _section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Section 1: get_build_targets()
# ---------------------------------------------------------------------------


def test_get_build_targets():
    _section("1. get_build_targets() — env-driven target selection")

    orig_archs = os.environ.pop("GPU_ARCHS", None)
    orig_cu = os.environ.pop("CU_NUM", None)

    try:
        # 1.1 Single known arch expands to every listed CU count
        os.environ["GPU_ARCHS"] = TARGET_A[0]
        t = get_build_targets_env()
        _check(
            f"GPU_ARCHS={TARGET_A[0]} → {TARGETS_GFX942}", t == TARGETS_GFX942, str(t)
        )

        # 1.2 CU_NUM override (MI308X: gfx942 but cu_num=80)
        os.environ["GPU_ARCHS"] = TARGET_C[0]
        os.environ["CU_NUM"] = str(TARGET_C[1])
        t = get_build_targets_env()
        _check(
            f"GPU_ARCHS={TARGET_C[0]} + CU_NUM={TARGET_C[1]} → [{TARGET_C}]",
            t == [TARGET_C],
            str(t),
        )
        del os.environ["CU_NUM"]

        # 1.3 Second known arch
        os.environ["GPU_ARCHS"] = TARGET_B[0]
        t = get_build_targets_env()
        _check(
            f"GPU_ARCHS={TARGET_B[0]} → {TARGETS_GFX950}", t == TARGETS_GFX950, str(t)
        )

        # 1.4 Multi-arch (semicolon-separated)
        os.environ["GPU_ARCHS"] = f"{TARGET_A[0]};{TARGET_B[0]}"
        t = get_build_targets_env()
        _check(
            f"GPU_ARCHS={TARGET_A[0]};{TARGET_B[0]} → every listed pair of both",
            t == [*TARGETS_GFX942, *TARGETS_GFX950],
            str(t),
        )

        # 1.5 Unknown arch raises RuntimeError
        os.environ["GPU_ARCHS"] = "gfx999"
        raised = False
        try:
            get_build_targets_env()
        except RuntimeError:
            raised = True
        _check("GPU_ARCHS=gfx999 → RuntimeError", raised)

        # 1.6 Separator-only GPU_ARCHS raises RuntimeError
        os.environ["GPU_ARCHS"] = " ; "
        raised = False
        try:
            get_build_targets_env()
        except RuntimeError:
            raised = True
        _check("GPU_ARCHS=' ; ' → RuntimeError", raised)

        # 1.7 GFX_CU_NUMS_MAP lists every fixture target, full GPU first
        for gfx, cu_num in (TARGET_A, TARGET_B, TARGET_C):
            cu_nums = GFX_CU_NUMS_MAP.get(gfx, ())
            _check(
                f"GFX_CU_NUMS_MAP lists {gfx}/cu_num={cu_num}",
                cu_num in cu_nums,
                str(cu_nums),
            )
        for gfx, cu_num in (TARGET_A, TARGET_B):
            cu_nums = GFX_CU_NUMS_MAP.get(gfx, ())
            _check(
                f"GFX_CU_NUMS_MAP lists {gfx}/cu_num={cu_num} first",
                cu_nums[:1] == (cu_num,),
                str(cu_nums),
            )

        # 1.8 Live GPU fallback — requires torch and a GPU; skipped otherwise
        del os.environ["GPU_ARCHS"]
        try:
            from aiter.jit.utils.chip_info import get_build_targets

            t = get_build_targets()
            _check(
                "No GPU_ARCHS + live GPU → single (gfx, cu_num) pair",
                len(t) == 1 and isinstance(t[0], tuple) and len(t[0]) == 2,
                str(t),
            )
        except (ImportError, ModuleNotFoundError):
            print("  SKIP  No GPU_ARCHS + live GPU (torch not available)")
        except RuntimeError:
            print("  SKIP  No GPU_ARCHS + live GPU (no GPU detected — expected in CI)")

    finally:
        if orig_archs is not None:
            os.environ["GPU_ARCHS"] = orig_archs
        elif "GPU_ARCHS" in os.environ:
            del os.environ["GPU_ARCHS"]
        if orig_cu is not None:
            os.environ["CU_NUM"] = orig_cu
        elif "CU_NUM" in os.environ:
            del os.environ["CU_NUM"]


# ---------------------------------------------------------------------------
# Section 2: gen_instances filter — uses filter_tune_df from build_targets
# ---------------------------------------------------------------------------


def test_gen_instances_filter(
    csv_path=None, target_a=TARGET_A, target_b=TARGET_B, label=""
):
    """Verify gen_instances filter behaviour against a repro CSV."""
    if csv_path is None:
        csv_path = REPRO_CSV
    pfx = f"[{label}] " if label else ""

    _section(
        f"2. gen_instances filter — CSV row selection per target{' (' + label + ')' if label else ''}"
    )

    if not os.path.exists(csv_path):
        print(f"  SKIP  repro CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    gfx_a, cu_a = target_a
    gfx_b, cu_b = target_b

    # 2.1 gfx column present (fix applied to CSV)
    _check(f"{pfx}repro CSV has 'gfx' column", "gfx" in df.columns)

    # 2.2 Bug scenario: no filter compiles all rows (last-writer-wins)
    _check(
        f"{pfx}unfiltered CSV has rows for multiple gfx targets (bug: all compiled)",
        df["gfx"].nunique() > 1,
        f"gfx targets found: {df['gfx'].unique().tolist()}",
    )

    # 2.3 Fix: filter for target_a selects only those rows
    filtered = filter_tune_df(df, [target_a])
    _check(
        f"{pfx}{gfx_a}/cu_num={cu_a} filter keeps only {gfx_a} rows",
        len(filtered) > 0
        and all(filtered["gfx"] == gfx_a)
        and all(filtered["cu_num"] == cu_a),
        f"rows={len(filtered)}, gfx={filtered['gfx'].unique().tolist()}",
    )

    # 2.4 Fix: filter for target_b selects only those rows
    filtered = filter_tune_df(df, [target_b])
    _check(
        f"{pfx}{gfx_b}/cu_num={cu_b} filter keeps only {gfx_b} rows",
        len(filtered) > 0
        and all(filtered["gfx"] == gfx_b)
        and all(filtered["cu_num"] == cu_b),
        f"rows={len(filtered)}",
    )

    # 2.5 Multi-arch filter is the union of per-arch filters
    n_a = len(filter_tune_df(df, [target_a]))
    n_b = len(filter_tune_df(df, [target_b]))
    n_multi = len(filter_tune_df(df, [target_a, target_b]))
    _check(
        f"{pfx}multi-arch filter row count equals sum of individual filters",
        n_multi == n_a + n_b,
        f"multi={n_multi}, {gfx_a}/{cu_a}={n_a}, {gfx_b}/{cu_b}={n_b}",
    )

    # 2.6 Expanding an arch to its listed CU counts keeps every row of that arch
    arch_targets = [(gfx_a, cu_num) for cu_num in GFX_CU_NUMS_MAP[gfx_a]]
    filtered = filter_tune_df(df, arch_targets)
    expected = df[df["gfx"] == gfx_a]
    _check(
        f"{pfx}{gfx_a}/listed cu_nums filter keeps every {gfx_a} row",
        filtered.index.equals(expected.index),
        f"rows={len(filtered)}, cu_num={sorted(filtered['cu_num'].unique().tolist())}",
    )

    # 2.7 All MNK shapes in the repro CSV have different kernelIds across gfx targets
    grp = df.groupby(["M", "N", "K"])["kernelId"].nunique()
    shapes_with_diff = grp[grp > 1]
    _check(
        f"{pfx}repro CSV has shapes with different kernelIds across gfx targets",
        len(shapes_with_diff) > 0,
        f"shapes with diverging kernelIds: {len(shapes_with_diff)}/{len(grp)}",
    )

    # 2.8 Contamination: the two targets share MNK shapes with different kernelIds
    d_a = filter_tune_df(df, [target_a]).set_index(["M", "N", "K"])
    d_b = filter_tune_df(df, [target_b]).set_index(["M", "N", "K"])
    common = d_a.index.intersection(d_b.index)
    if len(common) > 0:
        n_diff = sum(
            d_a.loc[idx, "kernelId"] != d_b.loc[idx, "kernelId"] for idx in common
        )
        _check(
            f"{pfx}shared MNK shapes have different kernelIds across {gfx_a}/{cu_a} and {gfx_b}/{cu_b}",
            n_diff > 0,
            f"{n_diff}/{len(common)} shared shapes have diverging kernelIds",
        )
    else:
        print(
            f"  SKIP  no MNK overlap between {gfx_a}/{cu_a} and {gfx_b}/{cu_b} in repro CSV"
        )


# ---------------------------------------------------------------------------
# Section 3: Python runtime dispatch key selection
# Tests get_CKGEMM_config() using unique temp CSV files to avoid polluting
# the module-level cache used by the real config files.
# ---------------------------------------------------------------------------


def _make_temp_csv(content: str) -> str:
    # delete=False on purpose: the path outlives the handle.
    f = tempfile.NamedTemporaryFile(  # noqa: SIM115
        mode="w", suffix=".csv", delete=False, prefix="test_gemm_codegen_"
    )
    f.write(textwrap.dedent(content).strip() + "\n")
    f.close()
    return f.name


def test_runtime_dispatch_key():
    _section("4. Runtime dispatch — (gfx, cu_num, M, N, K) lookup key")

    try:
        import aiter.ops.gemm_op_a8w8 as _mod
        from aiter.ops.gemm_op_a8w8 import get_CKGEMM_config
    except Exception as e:  # noqa: BLE001  blanket catch is intentional here
        print(f"  SKIP  could not import get_CKGEMM_config ({e})")
        return

    # get_CKGEMM_config() uses get_gfx_runtime() which always detects the live GPU
    # via rocminfo — GPU_ARCHS is intentionally ignored at runtime.  Derive the
    # test CSV rows from the actual live GPU so the test is correct on any runner.
    try:
        from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

        gfx = get_gfx_runtime()
        cu_num = get_cu_num()
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP  runtime dispatch tests require a live GPU ({e})")
        return

    # Pick a "wrong" target that is guaranteed to differ from the live GPU.
    wrong_target = TARGET_B if gfx != TARGET_B[0] else TARGET_A
    wrong_gfx, wrong_cu_num = wrong_target

    csv_with_gfx = wrong_gfx_csv = old_csv = None
    try:
        # 3.1 New CSV schema (gfx column present) — correct target is found
        csv_with_gfx = _make_temp_csv(f"""
            gfx,cu_num,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio
            {gfx},{cu_num},128,1280,8192,42,0,10.0,correct_kernel,100.0,500.0,0.0
            {wrong_gfx},{wrong_cu_num},128,1280,8192,99,0,10.0,wrong_kernel,100.0,500.0,0.0
        """)
        _mod._CKGEMM_CONFIG_CACHE = {}
        cfg = get_CKGEMM_config(128, 1280, 8192, tuned_file=csv_with_gfx)
        _check(
            "new CSV (gfx column): shape tuned for this gfx is found",
            cfg is not None,
            "returned None",
        )
        if cfg is not None:
            _check(
                "new CSV: kernelId matches this gfx target, not the other",
                cfg.get("kernelId") == 42,
                f"expected kernelId=42, got {cfg.get('kernelId')}",
            )

        # 3.2 Shape tuned only for a different gfx returns None on this target
        wrong_gfx_csv = _make_temp_csv(f"""
            gfx,cu_num,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio
            {wrong_gfx},{wrong_cu_num},128,1280,8192,99,0,10.0,wrong_kernel,100.0,500.0,0.0
        """)
        _mod._CKGEMM_CONFIG_CACHE = {}
        cfg = get_CKGEMM_config(128, 1280, 8192, tuned_file=wrong_gfx_csv)
        _check(
            f"new CSV: shape tuned only for {wrong_gfx} returns None on {gfx}",
            cfg is None,
            f"expected None, got {cfg}",
        )

        # 3.3 Old CSV (no gfx column) falls back to cu_num-only key with a warning
        old_csv = _make_temp_csv(f"""
            cu_num,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio
            {cu_num},128,1280,8192,7,0,10.0,old_kernel,100.0,500.0,0.0
        """)
        import io
        import logging

        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        logging.getLogger("aiter").addHandler(handler)
        _mod._CKGEMM_CONFIG_CACHE = {}
        cfg = get_CKGEMM_config(128, 1280, 8192, tuned_file=old_csv)
        logging.getLogger("aiter").removeHandler(handler)

        _check(
            "old CSV (no gfx column): shape still found via cu_num fallback",
            cfg is not None and cfg.get("kernelId") == 7,
            f"cfg={cfg}",
        )
        _check(
            "old CSV (no gfx column): deprecation warning is logged",
            "gfx" in buf.getvalue().lower(),
            f"log output: {buf.getvalue()!r}",
        )

    finally:
        get_CKGEMM_config.cache_clear()
        _mod._CKGEMM_CONFIG_CACHE = {}
        _mod._CKGEMM_HAS_GFX = {}
        for path in [csv_with_gfx, wrong_gfx_csv, old_csv]:
            if path:
                try:
                    os.unlink(path)
                except Exception:  # noqa: BLE001,S110
                    pass


def test_write_name_keyed_lookup_header():
    _section("5. write_name_keyed_lookup_header — name-keyed C++ key format")

    from chip_info import write_name_keyed_lookup_header

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

    # Two distinct shapes mapping to the same kernel name + a different kernel
    # exercise the dedup logic.  The negative-int default_dict entry must be
    # skipped (it's a heuristic the dispatch references by symbol, not via
    # the registry).
    k_a = _FakeKernel("a8w8_blockscale_kernel_alpha")
    k_b = _FakeKernel("a8w8_blockscale_kernel_beta")
    k_default = _FakeKernel("default_heuristic")
    kernels_dict = {
        ("gfx942", 304, 128, 4096, 4096): k_a,
        ("gfx942", 304, 256, 4096, 4096): k_a,  # duplicate name → must dedupe
        ("gfx942", 304, 512, 4096, 4096): k_b,
        -1: k_default,  # default_dict entry — must be skipped
    }

    LOOKUP_head = "#ifdef USE_ROCM\n#define GENERATE_LOOKUP_TABLE(DTYPE, ETYPE) {\\\n"
    LOOKUP_template = '   {{"{kernel_name}", {kernel_name}<DTYPE, ETYPE>}},\\\n'
    LOOKUP_end = "}\n#endif\n"

    path = None
    try:
        # delete=False on purpose: the path outlives the handle.
        f = tempfile.NamedTemporaryFile(  # noqa: SIM115
            mode="w", suffix=".h", delete=False
        )
        path = f.name
        f.close()
        write_name_keyed_lookup_header(
            path, kernels_dict, LOOKUP_head, LOOKUP_template, LOOKUP_end
        )
        with open(path) as f:
            content = f.read()

        _check(
            "name-keyed: kernel alpha is registered with quoted string key",
            '{"a8w8_blockscale_kernel_alpha", a8w8_blockscale_kernel_alpha<DTYPE, ETYPE>}'
            in content,
            f"not found in output:\n{content}",
        )
        _check(
            "name-keyed: kernel beta is registered with quoted string key",
            '{"a8w8_blockscale_kernel_beta", a8w8_blockscale_kernel_beta<DTYPE, ETYPE>}'
            in content,
            f"not found in output:\n{content}",
        )
        _check(
            "name-keyed: kernel alpha is deduped (registered exactly once)",
            content.count('"a8w8_blockscale_kernel_alpha"') == 1,
            f"alpha appears {content.count('a8w8_blockscale_kernel_alpha')} times "
            f"in output:\n{content}",
        )
        _check(
            "name-keyed: default_dict (-1) entry is skipped",
            "default_heuristic" not in content,
            f"default_heuristic unexpectedly in output:\n{content}",
        )
        _check(
            "name-keyed: no tuple-style C++ keys leak through",
            '{"gfx942", 304' not in content and "{304" not in content,
            f"tuple-style key found in output:\n{content}",
        )
    finally:
        if path:
            try:
                os.unlink(path)
            except Exception:  # noqa: BLE001,S110
                pass


def test_blockscale_kernel_name_forwarding():
    _section("6. Python -> C++ kernelName forwarding for blockscale GEMM")

    try:
        import aiter.ops.gemm_op_a8w8 as a8w8_mod
        from aiter.ops.gemm_op_a8w8 import get_CKGEMM_config
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP  could not import gemm_op_a8w8 ({e})")
        return

    try:
        from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

        gfx = get_gfx_runtime()
        cu_num = get_cu_num()
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP  forwarding tests require a live GPU for gfx detection ({e})")
        return

    # Stub torch.empty so we don't allocate device memory; the recorded calls
    # below short-circuit before any kernel actually runs.
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP  torch unavailable ({e})")
        return

    csv_paths = []
    saved = {
        "ck": a8w8_mod.gemm_a8w8_blockscale_ck,
        "cktile": a8w8_mod.gemm_a8w8_blockscale_cktile,
        "cache": dict(a8w8_mod._CKGEMM_CONFIG_CACHE),
        "has_gfx": dict(a8w8_mod._CKGEMM_HAS_GFX),
    }
    record = {}

    def fake_ck(*args, **kwargs):
        record["libtype"] = "ck"
        record["kwargs"] = dict(kwargs)
        return args[4]  # Y

    def fake_cktile(*args, **kwargs):
        record["libtype"] = "cktile"
        record["kwargs"] = dict(kwargs)
        return args[4]  # Y

    AITER_CONFIGS = a8w8_mod.AITER_CONFIGS

    @contextlib.contextmanager
    def _override_blockscale_csv(csv_path):
        """Temporarily replace AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE with a
        property that returns ``csv_path``.  The attribute is a @property on
        the AITER_CONFIG class with no setter, so we swap the descriptor on
        the class itself and restore it on exit.
        """
        cls = type(AITER_CONFIGS)
        saved = cls.__dict__["AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE"]
        cls.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE = property(
            lambda self, _p=csv_path: _p
        )
        try:
            yield
        finally:
            cls.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE = saved

    try:
        a8w8_mod.gemm_a8w8_blockscale_ck = fake_ck
        a8w8_mod.gemm_a8w8_blockscale_cktile = fake_cktile

        m, n, k = 32, 128, 256

        # 6.1 ck row → kernelName forwarded to gemm_a8w8_blockscale_ck
        csv_ck = _make_temp_csv(f"""
            gfx,cu_num,M,N,K,kernelId,libtype,splitK,us,kernelName,tflops,bw,errRatio
            {gfx},{cu_num},{m},{n},{k},0,ck,2,10.0,my_tuned_ck_kernel,100.0,500.0,0.0
        """)
        csv_paths.append(csv_ck)
        a8w8_mod._CKGEMM_CONFIG_CACHE = {}
        a8w8_mod._CKGEMM_HAS_GFX = {}
        get_CKGEMM_config.cache_clear()

        cfg = get_CKGEMM_config(m, n, k, tuned_file=csv_ck)
        _check(
            "ck CSV: get_CKGEMM_config returns kernelName from CSV",
            cfg is not None and cfg.get("kernelName") == "my_tuned_ck_kernel",
            f"cfg={cfg}",
        )

        XQ = torch.empty(m, k, dtype=torch.float8_e4m3fn, device="cpu")
        WQ = torch.empty(n, k, dtype=torch.float8_e4m3fn, device="cpu")
        x_scale = torch.empty(m, k // 128, dtype=torch.float32, device="cpu")
        w_scale = torch.empty(
            (n + 127) // 128, k // 128, dtype=torch.float32, device="cpu"
        )

        with _override_blockscale_csv(csv_ck):
            record.clear()
            a8w8_mod.gemm_a8w8_blockscale(
                XQ, WQ, x_scale, w_scale, dtype=torch.bfloat16
            )

            _check(
                "ck CSV: gemm_a8w8_blockscale dispatched to gemm_a8w8_blockscale_ck",
                record.get("libtype") == "ck",
                f"recorded libtype={record.get('libtype')}",
            )
            _check(
                "ck CSV: kernelName='my_tuned_ck_kernel' forwarded to C++ wrapper",
                record.get("kwargs", {}).get("kernelName") == "my_tuned_ck_kernel",
                f"recorded kwargs={record.get('kwargs')}",
            )
            _check(
                "ck CSV: splitK=2 forwarded alongside kernelName",
                record.get("kwargs", {}).get("splitK") == 2,
                f"recorded kwargs={record.get('kwargs')}",
            )

            # 6.2 Edit the CSV in place to a different kernelName, clear caches,
            # confirm the new name flows through (the staleness scenario this
            # whole refactor is designed to fix).
            with open(csv_ck, "w") as f:
                f.write(
                    "gfx,cu_num,M,N,K,kernelId,libtype,splitK,us,kernelName,"
                    "tflops,bw,errRatio\n"
                    f"{gfx},{cu_num},{m},{n},{k},0,ck,3,10.0,"
                    "my_other_ck_kernel,100.0,500.0,0.0\n"
                )
            a8w8_mod._CKGEMM_CONFIG_CACHE = {}
            a8w8_mod._CKGEMM_HAS_GFX = {}
            get_CKGEMM_config.cache_clear()
            record.clear()
            a8w8_mod.gemm_a8w8_blockscale(
                XQ, WQ, x_scale, w_scale, dtype=torch.bfloat16
            )

            _check(
                "edited CSV: new kernelName='my_other_ck_kernel' forwarded "
                "without rebuild",
                record.get("kwargs", {}).get("kernelName") == "my_other_ck_kernel",
                f"recorded kwargs={record.get('kwargs')}",
            )
            _check(
                "edited CSV: new splitK=3 reflected too",
                record.get("kwargs", {}).get("splitK") == 3,
                f"recorded kwargs={record.get('kwargs')}",
            )

        # 6.3 cktile row → routed to gemm_a8w8_blockscale_cktile with kernelName
        csv_cktile = _make_temp_csv(f"""
            gfx,cu_num,M,N,K,kernelId,libtype,splitK,us,kernelName,tflops,bw,errRatio
            {gfx},{cu_num},{m},{n},{k},0,cktile,1,10.0,my_tuned_tile_kernel,100.0,500.0,0.0
        """)
        csv_paths.append(csv_cktile)
        a8w8_mod._CKGEMM_CONFIG_CACHE = {}
        a8w8_mod._CKGEMM_HAS_GFX = {}
        get_CKGEMM_config.cache_clear()
        with _override_blockscale_csv(csv_cktile):
            record.clear()
            a8w8_mod.gemm_a8w8_blockscale(
                XQ, WQ, x_scale, w_scale, dtype=torch.bfloat16
            )
            _check(
                "cktile CSV: gemm_a8w8_blockscale routed to gemm_a8w8_blockscale_cktile",
                record.get("libtype") == "cktile",
                f"recorded libtype={record.get('libtype')}",
            )
            _check(
                "cktile CSV: kernelName='my_tuned_tile_kernel' forwarded",
                record.get("kwargs", {}).get("kernelName") == "my_tuned_tile_kernel",
                f"recorded kwargs={record.get('kwargs')}",
            )

        # 6.4 No tuned row for the shape → kernelName="" forwarded (default
        # heuristic kicks in inside C++).  This guards the empty-name fallback
        # path that's intentionally distinct from the wrong-name hard error.
        csv_empty = _make_temp_csv(
            "gfx,cu_num,M,N,K,kernelId,libtype,splitK,us,kernelName,"
            "tflops,bw,errRatio\n"
        )
        csv_paths.append(csv_empty)
        a8w8_mod._CKGEMM_CONFIG_CACHE = {}
        a8w8_mod._CKGEMM_HAS_GFX = {}
        get_CKGEMM_config.cache_clear()
        with _override_blockscale_csv(csv_empty):
            record.clear()
            a8w8_mod.gemm_a8w8_blockscale(
                XQ, WQ, x_scale, w_scale, dtype=torch.bfloat16
            )
            # With no row matched, the dispatcher hits the "no config" fallback,
            # which calls gemm_a8w8_blockscale_ck without kernelName= — Python's
            # default kwarg ("") then propagates to C++.
            _check(
                "no tuned row: still routed to gemm_a8w8_blockscale_ck (default path)",
                record.get("libtype") == "ck",
                f"recorded libtype={record.get('libtype')}",
            )
            _check(
                "no tuned row: kernelName not explicitly set "
                "(C++ sees default empty string)",
                "kernelName" not in record.get("kwargs", {}),
                f"recorded kwargs={record.get('kwargs')}",
            )

    finally:
        a8w8_mod.gemm_a8w8_blockscale_ck = saved["ck"]
        a8w8_mod.gemm_a8w8_blockscale_cktile = saved["cktile"]
        a8w8_mod._CKGEMM_CONFIG_CACHE = saved["cache"]
        a8w8_mod._CKGEMM_HAS_GFX = saved["has_gfx"]
        get_CKGEMM_config.cache_clear()
        for p in csv_paths:
            try:
                os.unlink(p)
            except Exception:  # noqa: BLE001,S110
                pass


def test_write_lookup_header():
    _section("3. write_lookup_header — C++ key format")

    from chip_info import write_lookup_header

    class _FakeKernel:
        def __init__(self, name, supports_m_padding=True, supports_k_padding=True):
            self.name = name
            self.supports_m_padding = supports_m_padding
            self.supports_k_padding = supports_k_padding

    kernels_dict = {
        ("gfx942", 304, 128, 4096, 4096): _FakeKernel("kernel_non_batched"),
        ("gfx942", 304, 2, 128, 4096, 4096): _FakeKernel(
            "kernel_batched",
            supports_m_padding=False,
            supports_k_padding=False,
        ),
        -1: _FakeKernel("default_kernel"),  # default_dict entry — must be skipped
    }

    LOOKUP_head = "#ifdef USE_ROCM\n#define GENERATE_LOOKUP_TABLE(DTYPE, ETYPE) {\\\n"
    LOOKUP_template = (
        "   {{{MNK}, {{{kernel_name}<DTYPE, ETYPE>, {supports_m_padding}, "
        "{supports_k_padding}}}}},\\\n"
    )
    LOOKUP_end = "}\n#endif\n"

    path = None
    try:
        # delete=False on purpose: the path outlives the handle.
        f = tempfile.NamedTemporaryFile(  # noqa: SIM115
            mode="w", suffix=".h", delete=False
        )
        path = f.name
        f.close()
        write_lookup_header(
            path,
            kernels_dict,
            LOOKUP_head,
            LOOKUP_template,
            LOOKUP_end,
            extra_format_args=lambda kernel: {
                "supports_m_padding": str(kernel.supports_m_padding).lower(),
                "supports_k_padding": str(kernel.supports_k_padding).lower(),
            },
        )
        with open(path) as fh:
            content = fh.read()

        _check(
            "non-batched key: gfx string quoted in C++ initializer",
            '{"gfx942", 304, 128, 4096, 4096}' in content,
            f"not found in output:\n{content}",
        )
        _check(
            "batched key: 6-tuple with gfx string quoted",
            '{"gfx942", 304, 2, 128, 4096, 4096}' in content,
            f"not found in output:\n{content}",
        )
        _check(
            "default_dict (-1) entry is skipped",
            "default_kernel" not in content,
            f"default_kernel unexpectedly in output:\n{content}",
        )
        _check(
            "per-kernel metadata is emitted in the lookup value",
            "{kernel_batched<DTYPE, ETYPE>, false, false}" in content,
            f"padding metadata not found in output:\n{content}",
        )
        _check(
            "old-style key without gfx (regression guard): {304, 128, ...} absent",
            "{304, 128, 4096, 4096}" not in content,
            f"old-style key found in output:\n{content}",
        )
    finally:
        if path:
            try:
                os.unlink(path)
            except Exception:  # noqa: BLE001,S110
                pass


def test_build_tune_dict_strict_unknown_kernel():
    _section("7. build_tune_dict — strict-fail on stale tuned-CSV rows")

    from chip_info import build_tune_dict, build_tune_dict_batched

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

    gfx, cu_num = TARGET_B  # ("gfx950", 256)

    # Pin the build target so filter_tune_df keeps our synthetic rows.
    orig_archs = os.environ.pop("GPU_ARCHS", None)
    orig_cu = os.environ.pop("CU_NUM", None)
    os.environ["GPU_ARCHS"] = gfx
    os.environ["CU_NUM"] = str(cu_num)

    try:
        # 7.1 kernelName path: one good row + one row referencing an unknown name.
        kA = _FakeKernel("real_kernel_a")
        kernels_by_name = {"real_kernel_a": kA}
        kernels_list = {0: kA}
        default_dict = {-1: _FakeKernel("default_heuristic")}
        df = pd.DataFrame(
            [
                {
                    "gfx": gfx,
                    "cu_num": cu_num,
                    "M": 32,
                    "N": 128,
                    "K": 256,
                    "kernelId": 0,
                    "libtype": "cktile",
                    "kernelName": "real_kernel_a",
                },
                {
                    "gfx": gfx,
                    "cu_num": cu_num,
                    "M": 64,
                    "N": 128,
                    "K": 256,
                    "kernelId": 0,
                    "libtype": "cktile",
                    "kernelName": "ghost_kernel_b",
                },
            ]
        )
        raised = None
        try:
            build_tune_dict(
                df,
                default_dict,
                kernels_list,
                libtype="cktile",
                kernels_by_name=kernels_by_name,
            )
        except RuntimeError as e:
            raised = e
        _check(
            "kernelName path: build_tune_dict raises RuntimeError on unknown name",
            raised is not None,
        )
        _check(
            "kernelName path: error message names the offending kernelName",
            raised is not None and "ghost_kernel_b" in str(raised),
            f"err={raised}",
        )
        _check(
            "kernelName path: error message names the offending shape (M=64,N=128,K=256)",
            raised is not None
            and "M=64" in str(raised)
            and "N=128" in str(raised)
            and "K=256" in str(raised),
            f"err={raised}",
        )
        _check(
            "kernelName path: known-good kernel name is NOT in error message",
            raised is not None and "real_kernel_a" not in str(raised),
            f"err={raised}",
        )

        # 7.2 kernelName path: all rows good → returns dict, no raise.
        df_good = df.iloc[[0]].reset_index(drop=True)
        td = build_tune_dict(
            df_good,
            default_dict,
            kernels_list,
            libtype="cktile",
            kernels_by_name=kernels_by_name,
        )
        _check(
            "kernelName path: good-only CSV returns dict with the expected key",
            (gfx, cu_num, 32, 128, 256) in td and td[(gfx, cu_num, 32, 128, 256)] is kA,
            f"td.keys={list(td.keys())}",
        )
        _check(
            "kernelName path: default_dict entries pass through",
            -1 in td,
            f"td.keys={list(td.keys())}",
        )

        # 7.3 kernelId fallback path: CSV has no kernelName column → uses kernelId.
        df_id = pd.DataFrame(
            [
                {
                    "gfx": gfx,
                    "cu_num": cu_num,
                    "M": 32,
                    "N": 128,
                    "K": 256,
                    "kernelId": 0,
                    "libtype": "ck",
                },
                {
                    "gfx": gfx,
                    "cu_num": cu_num,
                    "M": 64,
                    "N": 128,
                    "K": 256,
                    "kernelId": 999,
                    "libtype": "ck",
                },
            ]
        )
        raised = None
        try:
            build_tune_dict(df_id, default_dict, kernels_list, libtype="ck")
        except RuntimeError as e:
            raised = e
        _check(
            "kernelId path: build_tune_dict raises RuntimeError on unknown id",
            raised is not None,
        )
        _check(
            "kernelId path: error message names the offending kernelId=999",
            raised is not None and "999" in str(raised),
            f"err={raised}",
        )

        # 7.4 build_tune_dict_batched also fails strictly.
        df_b = pd.DataFrame(
            [
                {
                    "gfx": gfx,
                    "cu_num": cu_num,
                    "B": 4,
                    "M": 32,
                    "N": 128,
                    "K": 256,
                    "kernelId": 999,
                }
            ]
        )
        raised = None
        try:
            build_tune_dict_batched(df_b, default_dict, kernels_list)
        except RuntimeError as e:
            raised = e
        _check(
            "batched: build_tune_dict_batched raises on unknown kernelId",
            raised is not None and "999" in str(raised) and "B=4" in str(raised),
            f"err={raised}",
        )

    finally:
        if orig_archs is not None:
            os.environ["GPU_ARCHS"] = orig_archs
        elif "GPU_ARCHS" in os.environ:
            del os.environ["GPU_ARCHS"]
        if orig_cu is not None:
            os.environ["CU_NUM"] = orig_cu
        elif "CU_NUM" in os.environ:
            del os.environ["CU_NUM"]


def test_cktile_tuning_lds_filter():
    _section("CK-Tile bpreshuffle tuning: reject oversized LDS before codegen")
    source = Path(_REPO_ROOT) / "csrc" / "cktile_gemm_a8w8_bpreshuffle"
    common_name = "gemm_a8w8_bpreshuffle_cktile_common"
    saved_path = sys.path[:]
    try:
        with patch.dict(os.environ, GPU_ARCHS="gfx950"), patch.dict(sys.modules):
            spec = importlib.util.spec_from_file_location(
                common_name, source / f"{common_name}.py"
            )
            common = importlib.util.module_from_spec(spec)
            sys.modules[common_name] = common
            spec.loader.exec_module(common)
            spec = importlib.util.spec_from_file_location(
                "cktile_lds_codegen", source / "gen_instances.py"
            )
            codegen = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(codegen)
            good = common.kernels_list_950[0]
            bad = replace(good, MTile=256, NTile=256, KTile=512)
            smaller_bad = replace(good, MTile=192, NTile=64, KTile=512)
            candidates = {0: good, 1: bad, 3: smaller_bad, 7: replace(good, KTile=256)}
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                kept = common.filter_lds_kernels(candidates, verbose=True)
            _check(
                "oversized tiles removed; surviving IDs unchanged", list(kept) == [0, 7]
            )
            _check("input catalog unchanged", list(candidates) == [0, 1, 3, 7])
            with patch.object(common, "_detect_native", return_value=["gfx950"]):
                _check(
                    "native target uses the detected architecture",
                    common.filter_lds_kernels(candidates, "native") == kept,
                )
            _check(
                "target features do not change the LDS capacity",
                common.filter_lds_kernels(candidates, "gfx950:xnack-") == kept,
            )
            _check(
                "diagnostic identifies both LDS failures",
                all(
                    s in stderr.getvalue()
                    for s in (bad.name, smaller_bad.name, "262144", "196608", "163840")
                ),
            )
            for gfx, m, expected in [
                ("gfx942", 64, True),
                ("gfx942", 80, False),
                ("gfx950", 160, True),
                ("gfx950", 176, False),
            ]:
                tile = replace(good, MTile=m, KTile=512)
                _check(
                    f"{gfx} LDS boundary M={m}",
                    bool(common.filter_lds_kernels({9: tile}, gfx)) == expected,
                )
            double = replace(good, KTile=512, sDoubleSmemBuffer=True)
            _check(
                "config double-buffer flag does not double CK's fixed allocation again",
                9 in common.filter_lds_kernels({9: double}, "gfx950"),
            )
            padded = replace(
                good, MTile=128, KTile=256, MWTile=32, NWTile=32, KWTile=64
            )
            _check(
                "A descriptor padding can exceed an otherwise exact LDS boundary",
                common.flatmm_lds_bytes(padded, "gfx942") == 66016
                and not common.filter_lds_kernels({9: padded}, "gfx942"),
            )
            epilogue = replace(good, NTile=8192, NWarp=8)
            _check(
                "epilogue LDS is included even when the A buffers fit",
                common.flatmm_lds_bytes(epilogue, "gfx950") == 262204
                and not common.filter_lds_kernels({9: epilogue}, "gfx950"),
            )
            _check(
                "transposed C uses the epilogue's vector-width padding",
                common.flatmm_lds_bytes(replace(epilogue, sTransposeC=True), "gfx950")
                == 262384,
            )
            for targets in ("gfx950;gfx942", "gfx942;gfx950"):
                _check(
                    f"all build targets constrain LDS: {targets}",
                    not common.filter_lds_kernels({9: double}, targets),
                )
            native_bad = replace(good, MTile=128, NTile=256, KTile=512)
            for targets in ("native;gfx950", "gfx950;native"):
                with (
                    patch.dict(os.environ, GPU_ARCHS=targets),
                    patch.object(common, "_detect_native", return_value=["gfx942"]),
                ):
                    _check(
                        f"mixed targets retain the native LDS limit: {targets}",
                        common.filter_lds_kernels({0: good, 9: native_bad}) == {0: good}
                        and common.filter_lds_kernels({0: good, 9: native_bad}, targets)
                        == {0: good},
                    )
            _check(
                "unknown architectures retain existing behavior",
                common.filter_lds_kernels({1: bad}, "gfx999") == {1: bad},
            )
            other = replace(bad, sPipeline="rowcol_wp_v2")
            _check(
                "flatmm bound does not prune a different pipeline",
                common.filter_lds_kernels({1: other}) == {1: other},
            )
            for gfx, catalog in [
                ("gfx942", common._expanded_942),
                ("gfx950", common._expanded_950),
            ]:
                _check(
                    f"current {gfx} candidates retain IDs and names",
                    common.filter_lds_kernels(catalog, gfx) == catalog,
                )

            with tempfile.TemporaryDirectory() as tmp:
                with contextlib.redirect_stderr(io.StringIO()):
                    codegen.gemm_a8w8_bpreshuffle_cktile_codegen(
                        tmp, istune=True
                    ).gen_instances(candidates)
                lookup = (
                    Path(tmp) / "gemm_a8w8_bpreshuffle_cktile_lookup.h"
                ).read_text()
                generated = list((Path(tmp) / "instances").glob("*.cpp"))
                _check(
                    "only feasible translation units are generated",
                    len(generated) == 2
                    and all(
                        bad.name not in p.name and smaller_bad.name not in p.name
                        for p in generated
                    ),
                )
                _check(
                    "lookup contains original sparse ID 7",
                    "{7," in lookup and candidates[7].name in lookup,
                )
                _check(
                    "lookup excludes rejected candidates",
                    bad.name not in lookup and smaller_bad.name not in lookup,
                )
            with (
                tempfile.TemporaryDirectory() as tmp,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                try:
                    codegen.gemm_a8w8_bpreshuffle_cktile_codegen(
                        tmp, istune=True
                    ).gen_instances({1: bad})
                except ValueError as error:
                    _check(
                        "all rejected candidates fail clearly before build",
                        "No CK-Tile tuning candidates" in str(error),
                    )
                else:
                    _check("all rejected candidates fail clearly before build", False)
            with tempfile.TemporaryDirectory() as tmp:
                codegen.gemm_a8w8_bpreshuffle_cktile_codegen(
                    tmp, istune=False
                ).gen_instances({-1: bad})
                _check(
                    "non-tune generation is unchanged",
                    len(list((Path(tmp) / "instances").glob("*.cpp"))) == 2,
                )
    finally:
        sys.path[:] = saved_path


def test_target_num_xcds():
    _section("8. target_num_xcds() — die count per SKU")
    for cu_override in ("128", "256"):
        with patch.dict(os.environ, GPU_ARCHS="gfx950", CU_NUM=cu_override):
            for gfx, cu_num, expected in [
                ("gfx950", 128, 4),
                ("gfx950", 256, 8),
                ("gfx942", 80, 4),
                ("gfx942", 228, 6),
                ("gfx942", 304, 8),
                ("gfx1250", 256, 8),
            ]:
                actual = target_num_xcds(gfx, cu_num)
                _check(
                    f"{gfx}/{cu_num} has {expected} XCDs with CU_NUM={cu_override}",
                    actual == expected,
                    f"got {actual}",
                )


def test_ck_gemm_a8w8_skip_fp8_gfx908():
    _section("9. ck_gemm_a8w8 codegen — skip FP8 instances on gfx908-only builds")
    source = Path(_REPO_ROOT) / "csrc" / "ck_gemm_a8w8"
    saved_path = sys.path[:]
    try:
        sys.path.insert(0, str(source))
        with patch.dict(sys.modules):
            spec = importlib.util.spec_from_file_location(
                "ck_gemm_a8w8_gen_instances", source / "gen_instances.py"
            )
            codegen = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(codegen)

            # Target predicate checks
            for gfx, expected in [
                ("gfx908", False),
                ("gfx908:xnack-", False),
                ("GFX908:sramecc+", False),
                ("gfx942", True),
                ("gfx950", True),
                ("gfx908;gfx942", True),
                ("gfx942;gfx908", True),
                ("", True),
                (" ; ", True),
            ]:
                _check(
                    f"should_build_fp8({gfx!r}) == {expected}",
                    codegen.should_build_fp8(gfx) is expected,
                )

            with patch.object(codegen, "_detect_native", return_value=["gfx908"]):
                _check(
                    "native=gfx908 skips FP8",
                    codegen.should_build_fp8("native") is False,
                )
                _check(
                    "native;gfx908 on gfx908 skips FP8",
                    codegen.should_build_fp8("native;gfx908") is False,
                )
                _check(
                    "native;gfx942 on gfx908 keeps FP8",
                    codegen.should_build_fp8("native;gfx942") is True,
                )

            with patch.object(codegen, "_detect_native", return_value=["gfx942"]):
                _check(
                    "native=gfx942 keeps FP8",
                    codegen.should_build_fp8("native") is True,
                )
                _check(
                    "native;gfx908 on gfx942 keeps FP8",
                    codegen.should_build_fp8("native;gfx908") is True,
                )

            with patch.object(
                codegen, "_detect_native", side_effect=RuntimeError("no gpu")
            ):
                _check(
                    "native detection failure fails safe and keeps FP8",
                    codegen.should_build_fp8("native") is True,
                )

            sample_kernel = next(iter(codegen.default_kernels_dict.values()))
            sample_dict = {-1: sample_kernel}

            # Production codegen: gfx908 skips abF8 (4 TUs) vs gfx942 keeps both (8 TUs)
            for arch, expect_fp8, expect_prod_count, expect_tune_count in [
                ("gfx908", False, 4, 1),
                ("gfx942", True, 8, 2),
                ("gfx908;gfx942", True, 8, 2),
            ]:
                with patch.dict(os.environ, GPU_ARCHS=arch):
                    with tempfile.TemporaryDirectory() as tmp:
                        codegen.gemm_a8w8_fwd_codegen(tmp, istune=False).gen_instances(
                            sample_dict
                        )
                        files = sorted(
                            p.name for p in (Path(tmp) / "instances").glob("*.cpp")
                        )
                        manifest = (Path(tmp) / "gemm_a8w8_manifest.h").read_text()
                        _check(
                            f"prod {arch}: emits {expect_prod_count} TUs",
                            len(files) == expect_prod_count,
                            f"files={files}",
                        )
                        _check(
                            f"prod {arch}: abF8 presence is {expect_fp8}",
                            any("_abF8_" in name for name in files) is expect_fp8,
                            f"files={files}",
                        )
                        _check(
                            f"prod {arch}: manifest defines AITER_CK_A8W8_HAS_FP8 {int(expect_fp8)}",
                            f"#define AITER_CK_A8W8_HAS_FP8 {int(expect_fp8)}"
                            in manifest,
                        )
                    with tempfile.TemporaryDirectory() as tmp:
                        codegen.gemm_a8w8_fwd_codegen(tmp, istune=True).gen_instances(
                            {0: sample_kernel}
                        )
                        files = sorted(
                            p.name for p in (Path(tmp) / "instances").glob("*.cpp")
                        )
                        manifest = (Path(tmp) / "gemm_a8w8_manifest.h").read_text()
                        _check(
                            f"tune {arch}: emits {expect_tune_count} TUs",
                            len(files) == expect_tune_count,
                            f"files={files}",
                        )
                        _check(
                            f"tune {arch}: abF8 presence is {expect_fp8}",
                            any("_abF8_" in name for name in files) is expect_fp8,
                            f"files={files}",
                        )
                        _check(
                            f"tune {arch}: manifest defines AITER_CK_A8W8_HAS_FP8 {int(expect_fp8)}",
                            f"#define AITER_CK_A8W8_HAS_FP8 {int(expect_fp8)}"
                            in manifest,
                        )
    finally:
        sys.path[:] = saved_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_get_build_targets()
    test_gen_instances_filter(
        csv_path=REPRO_CSV,
        target_a=TARGET_C,
        target_b=TARGET_B,
        label="module_gemm_a8w8",
    )
    test_gen_instances_filter(
        csv_path=REPRO_BPRESHUFFLE_CSV,
        target_a=TARGET_A,
        target_b=TARGET_B,
        label="module_gemm_a8w8_bpreshuffle",
    )
    test_write_lookup_header()
    test_write_name_keyed_lookup_header()
    test_runtime_dispatch_key()
    test_blockscale_kernel_name_forwarding()
    test_build_tune_dict_strict_unknown_kernel()
    test_target_num_xcds()
    test_cktile_tuning_lds_filter()
    test_ck_gemm_a8w8_skip_fp8_gfx908()

    print(f"\n{'='*60}")
    print(f"  Results: {_passed} passed, {_failed} failed")
    print("=" * 60)
    sys.exit(0 if _failed == 0 else 1)
