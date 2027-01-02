# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Discover MoEv2's shipped input tables and check their converted copies on a CPU runner."""

import csv
import hashlib
from pathlib import Path

SOURCE_MANIFEST = "sources.csv"
SWIGLU_LIMIT_TABLE = "tuned_swiglu_limit_fmoe"
UNCONVERTED_FHMOE = "FHMoE table v2 does not convert"
# The directory of each model's overlay tables (`AITER_CONFIGS.set_model_key`), under
# `configs`.
MODEL_OVERLAYS = "model_configs/models"
# The tables a model's overlay lays rows over, by the name legacy globs for: the main,
# FHMoE, stage-2 FP8 and swiglu_limit tables.
OVERLAID_TABLES = (
    "tuned_fmoe",
    "tuned_fhmoe",
    "tuned_stage2_fp8_fmoe",
    SWIGLU_LIMIT_TABLE,
)


def _merged_sources(configs: Path, stem: str) -> list[Path]:
    models = sorted(
        p
        for p in (configs / "model_configs").glob(f"*{stem}*.csv")
        if p.is_file() and "untuned" not in p.name
    )
    return [configs / f"{stem}.csv", *models]


def shipped_sources(configs: Path) -> tuple[list[Path], Path]:
    return _merged_sources(configs, "tuned_fmoe"), configs / "tuned_fhmoe.csv"


def stage2_fp8_sources(configs: Path) -> list[Path]:
    return _merged_sources(configs, "tuned_stage2_fp8_fmoe")


def swiglu_limit_sources(configs: Path) -> list[Path]:
    return _merged_sources(configs, SWIGLU_LIMIT_TABLE)


def model_fhmoe_tables(configs: Path) -> list[Path]:
    """The `model_configs/` FHMoE tables legacy merges into its FHMoE table, which v2
    does not convert."""
    return _merged_sources(configs, "tuned_fhmoe")[1:]


def model_keys(configs: Path) -> list[str]:
    """The models with a directory of overlay tables, by name."""
    folder = configs / MODEL_OVERLAYS
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if p.is_dir())


def model_overlay_sources(configs: Path, key: str, stem: str) -> list[Path]:
    """The files legacy lays over the table `stem` while `AITER_CONFIGS.set_model_key`
    names model `key` (`AITER_CONFIG._model_overlay_files`), in its order; empty files
    are left out, as its merge leaves them out."""
    return sorted(
        p
        for p in (configs / MODEL_OVERLAYS / key).glob(f"*{stem}*.csv")
        if p.is_file() and "untuned" not in p.name and p.stat().st_size > 0
    )


def check_sources(configs: Path) -> list[str]:
    """Each way the converted copies under `configs/moev2/` do not match the legacy
    tables they come from: every state in which v2 raises for a stale shipped table
    (`tuned_table._group`), and a missing converted copy."""
    converted = configs / "moev2"
    manifest = converted / SOURCE_MANIFEST
    if not manifest.is_file():
        return [f"Missing conversion manifest: {manifest}"]

    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    recorded = {row["source"]: row["sha256"] for row in rows}
    problems = []
    if len(recorded) != len(rows):
        problems.append(f"{SOURCE_MANIFEST} lists a source more than once")

    main_tables, fhmoe = shipped_sources(configs)
    overlays = [
        path
        for key in model_keys(configs)
        for stem in OVERLAID_TABLES
        for path in model_overlay_sources(configs, key, stem)
    ]
    expected = {
        path.relative_to(configs).as_posix(): path
        for path in (
            *main_tables,
            fhmoe,
            *stage2_fp8_sources(configs),
            *swiglu_limit_sources(configs),
            *overlays,
        )
    }
    for name in sorted(recorded.keys() - expected.keys()):
        problems.append(f"Unexpected source in {SOURCE_MANIFEST}: {name}")
    for path in model_fhmoe_tables(configs):
        name = path.relative_to(configs).as_posix()
        problems.append(
            f"{UNCONVERTED_FHMOE} (merge its rows into tuned_fhmoe.csv): {name}"
        )
    for name, path in sorted(expected.items()):
        if not path.is_file():
            problems.append(f"Missing source: {name}")
        elif name not in recorded:
            problems.append(f"Source not converted: {name}")
        elif recorded[name] != hashlib.sha256(path.read_bytes()).hexdigest():
            problems.append(f"Source changed since conversion: {name}")
        elif not (converted / name).is_file():
            problems.append(f"Missing converted copy: {name}")
    return problems


def main() -> int:
    configs = Path(__file__).resolve().parents[2] / "configs"
    problems = check_sources(configs)
    if problems:
        print("\n".join(problems))
        if any(not p.startswith(UNCONVERTED_FHMOE) for p in problems):
            print("Regenerate and commit the converted MoEv2 tables:")
            print("  python tests/moe_dispatch/convert_tables.py --update")
        return 1
    print("MoEv2 tuned table sources match the conversion manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
