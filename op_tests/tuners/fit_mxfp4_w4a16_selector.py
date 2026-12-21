# SPDX-License-Identifier: MIT

"""Fit the shape-feature ranker and cross-validate on complete held-out projections."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from math import log2
from pathlib import Path
from statistics import geometric_mean, median
from zipfile import ZipFile

import lightgbm
import numpy as np

from aiter.ops.flydsl.gemm_mxfp4_w4a16_config import MXFP4W4A16Config, validate_config
from aiter.ops.flydsl.gemm_mxfp4_w4a16_policy import (
    RANKER_SCHEMA,
    _tree_prediction,
    rank_features,
)


@dataclass
class ShapeTimings:
    shape: tuple
    features: np.ndarray
    times: np.ndarray
    shipped_us: float | None
    archive: bool

    @property
    def projection(self):
        return self.shape[1:]


def _timings(shape, raw, cus, shipped_us, archive):
    configs = {}
    for config, elapsed in raw:
        if not np.isfinite(elapsed) or elapsed <= 0:
            continue
        cfg = MXFP4W4A16Config(**config)
        try:
            validate_config(cfg, shape, general_schedules=True)
        except ValueError:
            continue
        configs[cfg] = elapsed
    if len(configs) < 2:
        return None
    features = np.array([rank_features(shape, config, cus) for config in configs])
    return ShapeTimings(shape, features, np.array(list(configs.values())), shipped_us, archive)


def _read_fresh(directories):
    records = defaultdict(list)
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            d = json.loads(path.read_text())
            shape = tuple(d["shape"])
            compare = d["finalists"]
            rows = [
                (trial["config"], trial["median_us"])
                for trial in d["screening"]
                if "median_us" in trial and "finalist_error" not in trial
            ]
            rows += [
                (arm["config"], arm["median_us"])
                for name, arm in compare.items() if name != "shipped"
            ]
            timings = _timings(shape, rows, d["cu_count"], compare["shipped"]["median_us"], False)
            if timings:
                records[shape].append(timings)
    # Keep repeated experiments for training. Evaluate the newest experiment
    # per shape so its shipped and candidate timings share the same run.
    return [row for group in records.values() for row in group], [group[-1] for group in records.values()]


def _read_archive(path):
    corpus = []
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".json") or name.partition("/")[0] not in {
                "bank", "calibration", "skinny", "skinny_mid"
            }:
                continue
            row = json.loads(archive.read(name))
            timings = _timings(
                tuple(row["shape"]),
                [(row["configs"][arm], elapsed) for arm, elapsed in row["us"].items()],
                40, None, True,
            )
            if timings:
                corpus.append(timings)
    return corpus


def _read_ablations(directories):
    rows = []
    for directory in directories:
        for path in directory.glob("*.json"):
            record = json.loads(path.read_text())
            if isinstance(record, list):
                shape = tuple(record[0]["shape"])
                observations = [
                    (ablation["config"] | {"split_m_tail": label == "tail"}, elapsed)
                    for ablation in record for label, elapsed in ablation["median_us"].items()
                ]
            else:
                shape = tuple(record["shape"])
                if "results" in record:
                    configs = record["configs"]
                    times = {
                        name: arm["median_us"] for name, arm in record["results"].items()
                    }
                elif "screening" in record:
                    configs = record["configurations"]
                    times = record["screening"] | {
                        name: arm["median_us"] for name, arm in record["timing"].items()
                    }
                else:
                    configs = record["configurations"]
                    times = record["median_us"]
                observations = [
                    (config, times[arm]) for arm, config in configs.items() if arm in times
                ]
            trial = _timings(shape, observations, 40, None, False)
            if trial:
                rows.append(trial)
    return rows


def _fit(rows, archive_weight, rounds):
    measured = [row for row in rows if not row.archive]
    archived = [row for row in rows if row.archive]
    corpus = measured + (archived if archive_weight else [])
    features = np.concatenate([row.features for row in corpus])
    time = np.concatenate([row.times for row in corpus])
    # Fit latency in log space after subtracting the analytic cost. Each
    # shape contributes one unit of weight regardless of its candidate count.
    residual = np.log2(time) - features[:, -1]
    scale = archive_weight * len(measured) / max(1, len(archived))
    weights = np.concatenate([
        np.full(len(row.times), (scale if row.archive else 1.0) / len(row.times))
        for row in corpus
    ])
    dataset = lightgbm.Dataset(features, label=residual, weight=weights)
    return lightgbm.train(
        {
            "objective": "regression", "learning_rate": 0.08, "num_leaves": 10,
            "min_data_in_leaf": 12, "max_depth": 5, "num_threads": 4,
            "lambda_l2": 0.04, "verbosity": -1, "deterministic": True,
            "force_col_wise": True,
        },
        dataset, num_boost_round=rounds,
    )


def _row_metrics(row, costs):
    chosen = int(np.argmin(costs))
    return {
        "shape": list(row.shape),
        "selected_us": float(row.times[chosen]),
        "shipped_us": row.shipped_us,
        "best_measured_us": float(min(row.times)),
        "regret": float(row.times[chosen] / min(row.times)),
    }


def _summary(metrics):
    regret = [row["regret"] for row in metrics]
    baseline_ratios = [row["selected_us"] / row["shipped_us"] for row in metrics]
    return {
        "shapes": len(metrics),
        "geomean_regret": geometric_mean(regret),
        "median_regret": median(regret),
        "worst_regret": max(regret),
        "within_5pct_of_measured_best": sum(value <= 1.05 for value in regret),
        "geomean_vs_shipped": geometric_mean(baseline_ratios),
    }


def _cross_validate(training, validation, archive_weight, rounds):
    folds = defaultdict(list)
    for row in validation:
        folds[row.projection].append(row)
    results = []
    for projection, evaluation in folds.items():
        model = _fit([row for row in training if row.projection != projection], archive_weight, rounds)
        for row in evaluation:
            results.append(_row_metrics(row, model.predict(row.features) + row.features[:, -1]))
    return results


def _export_tree(tree):
    if "leaf_value" in tree:
        return tree["leaf_value"]
    if tree["decision_type"] != "<=":
        raise ValueError("Expected numeric ranker split")
    return [
        tree["split_feature"], tree["threshold"],
        _export_tree(tree["left_child"]), _export_tree(tree["right_child"]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery", nargs="+", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--ablation", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    fresh, validation = _read_fresh(args.discovery)
    ablations = _read_ablations(args.ablation)
    archived = _read_archive(args.archive)
    training = fresh + ablations + archived
    if len({row.projection for row in validation}) < 3:
        parser.error("Use discovery measurements from at least three different projections")
    config_scores = []
    for weight, rounds in ((0.0, 48), (0.25, 56), (0.75, 64)):
        rows = _cross_validate(training, validation, weight, rounds)
        config_scores.append({
            "archive_weight": weight, "rounds": rounds,
            "summary": _summary(rows), "rows": rows,
        })
    winner = min(config_scores, key=lambda row: log2(row["summary"]["geomean_regret"])
                 + 0.15 * log2(row["summary"]["worst_regret"]))
    model = _fit(training, winner["archive_weight"], winner["rounds"])
    trees = [_export_tree(tree["tree_structure"]) for tree in model.dump_model()["tree_info"]]
    features = np.concatenate([row.features for row in validation])
    restored = [sum(_tree_prediction(tree, row) for tree in trees) for row in features]
    np.testing.assert_allclose(restored, model.predict(features), atol=1e-10, rtol=0)
    report = {
        "trial_shapes": len(validation),
        "fresh_experiments": len(fresh),
        "ablation_experiments": len(ablations),
        "archive_experiments": len(archived),
        "analytic": _summary([_row_metrics(row, row.features[:, -1]) for row in validation]),
        "chosen": {key: winner[key] for key in ("archive_weight", "rounds", "summary")},
        "cross_validation": config_scores,
    }
    args.output.write_text(
        json.dumps({"schema": RANKER_SCHEMA, "trees": trees}, separators=(",", ":")) + "\n"
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: val for key, val in report.items() if key != "cross_validation"}, indent=2))


if __name__ == "__main__":
    main()
