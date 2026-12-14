"""Genericity tests on the large, realistic synthetic datasets.

These files exercise the application far beyond the tiny hand-written samples:
the sales export is 60,000+ rows × 21+ columns, and every domain mixes numeric,
categorical, datetime and boolean columns with missing values, duplicates and
invalid readings. All assertions are derived from detection, never from fixed
domain column names.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pybi.models.ml import MLConfig, ModelKey, SplitStrategy, TaskType
from pybi.models.report import ReportConfig, ReportSection, SectionKind
from pybi.models.visualization import ChartSpec, ChartType
from pybi.services.dashboard_service import build_dashboard, default_dashboard
from pybi.services.dataset_service import build_dataset
from pybi.services.exploration_service import ExplorationConfig, column_groups, explore_dataframe
from pybi.services.ml_service import train_model
from pybi.services.report_service import build_report
from pybi.services.visualization_service import build_chart


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"
FILES = [
    ("sales_large.csv", "sales"),
    ("education_large.csv", "education"),
    ("industrial_sensors_large.csv", "industrial"),
]


@lru_cache(maxsize=None)
def _dataset(filename: str):
    result = build_dataset((SAMPLE_DIR / filename).read_bytes(), filename)
    assert result.ok, result.error
    return result.dataset


@pytest.mark.parametrize("filename,domain", FILES, ids=[d for _, d in FILES])
def test_large_dataset_loads_with_mixed_types(filename: str, domain: str) -> None:
    dataset = _dataset(filename)
    frame = dataset.dataframe
    groups = column_groups(frame, dataset.schema)
    assert groups["categorical"], domain
    assert groups["numeric"], domain
    assert groups["datetime"], domain
    assert any(
        item.detected_type.value == "Boolean" for item in dataset.schema
    ), domain
    covered = sum(len(names) for names in groups.values())
    assert covered == len(frame.columns)


def test_sales_export_is_at_least_60000_by_21() -> None:
    dataset = _dataset("sales_large.csv")
    assert len(dataset.dataframe) >= 60_000
    assert dataset.dataframe.shape[1] >= 21


@pytest.mark.parametrize("filename,domain", FILES, ids=[d for _, d in FILES])
def test_datasets_contain_real_world_imperfections(filename: str, domain: str) -> None:
    frame = pd.read_csv(SAMPLE_DIR / filename)
    assert frame.isna().any().any(), domain
    assert frame.duplicated().any(), domain
    numeric = frame.select_dtypes(include="number")
    assert numeric.size > 0
    assert (numeric < 0).any().any() or (numeric > 100).any().any(), domain


@pytest.mark.parametrize("filename,domain", FILES, ids=[d for _, d in FILES])
def test_explorer_filters_work_on_every_domain(filename: str, domain: str) -> None:
    dataset = _dataset(filename)
    frame = dataset.dataframe
    groups = column_groups(frame, dataset.schema)
    categorical = next(
        name
        for name in groups["categorical"]
        if not pd.api.types.is_bool_dtype(frame[name])
    )
    value = frame[categorical].dropna().iloc[0]
    config = ExplorationConfig(
        visible_columns=tuple(map(str, frame.columns)),
        categorical_filters={categorical: (value,)},
        page_size=25,
    )
    result = explore_dataframe(frame, config, dataset.schema)
    assert result.matching_rows == int((frame[categorical] == value).sum())


@pytest.mark.parametrize("filename,domain", FILES, ids=[d for _, d in FILES])
def test_charts_are_generic(filename: str, domain: str) -> None:
    dataset = _dataset(filename)
    frame = dataset.dataframe
    groups = column_groups(frame, dataset.schema)
    categorical = next(
        name
        for name in groups["categorical"]
        if not pd.api.types.is_bool_dtype(frame[name])
    )
    result = build_chart(
        frame,
        ChartSpec(chart_type=ChartType.BAR, x=categorical, limit=8),
        dataset.schema,
    )
    assert result.ok, result.error


@pytest.mark.parametrize("filename,domain", FILES, ids=[d for _, d in FILES])
def test_dashboards_are_generic(filename: str, domain: str) -> None:
    dataset = _dataset(filename)
    config = default_dashboard(dataset.dataframe, dataset.schema)
    result = build_dashboard(dataset.dataframe, config, dataset.schema)
    assert result.kpis
    assert result.filtered_rows == len(dataset.dataframe)


@pytest.mark.parametrize("filename,domain", FILES, ids=[d for _, d in FILES])
def test_reports_are_generic(filename: str, domain: str) -> None:
    dataset = _dataset(filename)
    config = ReportConfig(
        title=f"{domain} report",
        sections=(
            ReportSection(id="o", kind=SectionKind.OVERVIEW, title="Overview"),
            ReportSection(id="q", kind=SectionKind.QUALITY, title="Quality"),
        ),
    )
    result = build_report(dataset.dataframe, config, dataset.schema)
    assert result.ok
    assert result.pdf.startswith(b"%PDF-1.4")


@pytest.mark.parametrize("filename,domain", FILES, ids=[d for _, d in FILES])
def test_ml_trains_on_every_domain(filename: str, domain: str) -> None:
    dataset = _dataset(filename)
    frame = dataset.dataframe.head(2_000)
    groups = column_groups(frame, dataset.schema)

    # Choose a low-cardinality categorical target and two numeric features
    # through detection only.
    categoricals = [
        name
        for name in groups["categorical"]
        if 2 <= frame[name].nunique(dropna=True) <= 10
        and not pd.api.types.is_bool_dtype(frame[name])
    ]
    assert categoricals, domain
    target = categoricals[-1]
    features = [
        name for name in groups["numeric"] if name != target
    ][:3]
    assert features, domain
    config = MLConfig(
        target=target,
        features=tuple(features),
        task=TaskType.CLASSIFICATION,
        model=ModelKey.DECISION_TREE,
        split_strategy=SplitStrategy.STRATIFIED,
        test_size=0.25,
        random_state=42,
        cv_folds=2,
    )
    result = train_model(frame, config, dataset.schema)
    assert result.ok, result.error
    assert result.metrics
    assert np.isfinite(result.metrics[0].value)


def test_ml_mixed_features_with_missing_text_values() -> None:
    """The full sales schema mixes dates, numbers and nullable text.

    pandas 3 reads the categorical columns as nullable ``string`` dtype, so this
    guards the imputer/encoder path against ``pd.NA`` ambiguity.
    """

    dataset = _dataset("sales_large.csv")
    frame = dataset.dataframe.head(4_000)
    target = "returned"
    features = tuple(
        column
        for column in frame.columns
        if column not in {target, "order_id", "customer_id"}
    )
    assert any(
        pd.api.types.is_string_dtype(frame[column]) and frame[column].isna().any()
        for column in features
    )
    config = MLConfig(
        target=target,
        features=features,
        task=TaskType.CLASSIFICATION,
        model=ModelKey.LOGISTIC_REGRESSION,
        split_strategy=SplitStrategy.STRATIFIED,
        test_size=0.25,
        random_state=42,
        cv_folds=2,
    )
    result = train_model(frame, config, dataset.schema)
    assert result.ok, result.error
    assert result.metrics

