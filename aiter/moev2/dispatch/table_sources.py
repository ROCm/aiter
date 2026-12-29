# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Discover MoEv2's shipped input tables and check their converted copies on a CPU runner."""

import csv
import hashlib
from pathlib import Path

SOURCE_MANIFEST = "sources.csv"
SWIGLU_LIMIT_TABLE = "tuned_swiglu_limit_fmoe"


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


def check_sources(configs: Path) -> list[str]:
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
    expected = {
        path.relative_to(configs).as_posix(): path
        for path in (
            *main_tables,
            fhmoe,
            *stage2_fp8_sources(configs),
            *swiglu_limit_sources(configs),
        )
    }
    for name in sorted(recorded.keys() - expected.keys()):
        problems.append(f"Unexpected source in {SOURCE_MANIFEST}: {name}")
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
        print("Regenerate and commit the converted MoEv2 tables:")
        print("  python tests/moe_dispatch/convert_tables.py --update")
        return 1
    print("MoEv2 tuned table sources match the conversion manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
