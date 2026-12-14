"""Reproducible illustrative ML runs for the technical report.

These are genuine runs of the application's own service on the sample datasets.
They are illustrative, not benchmarks: the target and features are chosen to
exercise each task, and no result is asserted to generalise beyond the file.

    .venv/bin/python documentation/run_experiments.py

Writes documentation/experiment_results.json and prints a compact summary.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pybi.data.typing import build_schema  # noqa: E402
from pybi.models.ml import MLConfig, ModelKey, SplitStrategy, TaskType  # noqa: E402
from pybi.services.ml_service import train_model  # noqa: E402

OUT = Path(__file__).resolve().parent / "experiment_results.json"

CASES = [
    {
        "name": "Sales — profit regression",
        "file": "sample_data/sales_large.csv",
        "target": "profit",
        "task": TaskType.REGRESSION,
        "model": ModelKey.LINEAR_REGRESSION,
        "split": SplitStrategy.RANDOM,
        "cv": 5,
        "drop": ("order_id", "customer_id", "profit"),
    },
    {
        "name": "Sales — returned classification",
        "file": "sample_data/sales_large.csv",
        "target": "returned",
        "task": TaskType.CLASSIFICATION,
        "model": ModelKey.LOGISTIC_REGRESSION,
        "split": SplitStrategy.STRATIFIED,
        "cv": 5,
        "drop": ("order_id", "customer_id", "returned"),
    },
    {
        "name": "Education — passed classification",
        "file": "sample_data/education_large.csv",
        "target": "passed",
        "task": TaskType.CLASSIFICATION,
        "model": ModelKey.LOGISTIC_REGRESSION,
        "split": SplitStrategy.STRATIFIED,
        "cv": 5,
        "drop": ("student_id", "passed"),
    },
    {
        "name": "Sensors — status random forest",
        "file": "sample_data/industrial_sensors_large.csv",
        "target": "status",
        "task": TaskType.CLASSIFICATION,
        "model": ModelKey.RANDOM_FOREST,
        "split": SplitStrategy.STRATIFIED,
        "cv": 3,
        "drop": ("sensor_id", "machine_id", "status"),
    },
    {
        "name": "Education — passed calibrated SVC",
        "file": "sample_data/education_large.csv",
        "target": "passed",
        "task": TaskType.CLASSIFICATION,
        "model": ModelKey.SVC,
        "split": SplitStrategy.STRATIFIED,
        "cv": 3,
        "drop": ("student_id", "passed"),
    },
]


def main() -> None:
    records = []
    for case in CASES:
        started = time.perf_counter()
        frame = pd.read_csv(ROOT / case["file"])
        schema = build_schema(frame)
        features = tuple(
            str(column)
            for column in frame.columns
            if str(column) not in case["drop"]
        )
        config = MLConfig(
            target=case["target"],
            features=features,
            task=case["task"],
            model=case["model"],
            test_size=0.2,
            random_state=42,
            split_strategy=case["split"],
            cv_folds=case["cv"],
            tune=False,
            drop_identifiers=True,
        )
        result = train_model(frame, config, schema)
        elapsed = time.perf_counter() - started
        record = {
            "name": case["name"],
            "file": case["file"],
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "target": case["target"],
            "task": case["task"].value,
            "model": case["model"].value,
            "split": case["split"].value,
            "test_size": 0.2,
            "random_state": 42,
            "cv_folds": case["cv"],
            "ok": result.ok,
            "error": result.error,
            "seconds": round(elapsed, 2),
            "train_rows": result.split.train_rows if result.split else None,
            "test_rows": result.split.test_rows if result.split else None,
            "feature_count": result.split.feature_count if result.split else None,
            "classes": [str(value) for value in result.classes],
            "metrics": {m.name: float(m.value) for m in result.metrics},
            "cv_scores": [float(v) for v in result.cv_scores],
            "cv_mean": result.cv_mean,
            "cv_std": result.cv_std,
            "warnings": list(result.warnings),
            "top_importances": [
                [name, float(value)] for name, value in result.feature_importances[:5]
            ],
        }
        records.append(record)
        print(
            f"{case['name']:<42} ok={result.ok} "
            f"train={record['train_rows']} test={record['test_rows']} "
            f"cv={record['cv_mean']} time={record['seconds']}s"
        )
        if result.ok:
            print("   metrics:", {k: round(v, 4) for k, v in record["metrics"].items()})
        else:
            print("   error:", result.error)
        for warning in result.warnings:
            print("   warning:", warning)

    OUT.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
