"""Tests for Phase P6: the customizable dashboard and KPI workspace."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pybi.data.typing import build_schema
from pybi.models.dashboard import (
    DashboardConfig,
    DashboardVisual,
    DateAnalysisSpec,
    DateFunction,
    DatePeriod,
    KPIFormat,
    KPIFunction,
    KPISpec,
)
from pybi.models.visualization import Aggregation, ChartFilters, ChartSpec, ChartType
from pybi.services.dashboard_service import (
    build_dashboard,
    build_dashboard_html,
    compute_kpi,
    dashboard_from_dict,
    dashboard_to_dict,
    date_analysis_frame,
    default_dashboard,
    format_kpi_value,
    load_dashboard_json,
    save_dashboard_json,
    suggest_kpis,
)


@pytest.fixture()
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 120
    data = pd.DataFrame(
        {
            "region": rng.choice(["North", "South", "East"], n),
            "product": rng.choice(["Widget", "Gadget"], n),
            "units": rng.integers(1, 30, n),
            "price": rng.normal(20, 5, n).round(2),
            "order_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
    data["revenue"] = data["units"] * data["price"]
    data.loc[data.index[:5], "units"] = np.nan
    return data


def test_suggestions_are_typed_and_honest(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    suggestions = suggest_kpis(frame, schema)
    assert suggestions
    assert suggestions[0].function is KPIFunction.COUNT
    assert all(spec.title for spec in suggestions)
    # Suggestions never carry a precomputed value.
    assert all(not hasattr(spec, "value") for spec in suggestions)


def test_suggestions_avoid_misleading_totals() -> None:
    data = pd.DataFrame(
        {
            "Customer_Age": [22, 35, 41, 29],
            "Revenue": [120, 250, 90, 310],
            "region": ["North", "South", "North", "East"],
        }
    )
    schema = build_schema(data)
    suggestions = suggest_kpis(data, schema)
    titles = [spec.title for spec in suggestions]
    assert "Average Customer_Age" in titles
    assert "Total Customer_Age" not in titles
    assert "Total Revenue" in titles


def test_std_kpi_matches_population_std(frame: pd.DataFrame) -> None:
    spec = KPISpec(
        id="std",
        title="Standard deviation",
        column="units",
        function=KPIFunction.STD,
        number_format=KPIFormat.NUMBER,
        decimals=4,
    )
    result = compute_kpi(frame, spec)
    assert result.ok
    assert result.value == pytest.approx(float(frame["units"].dropna().std(ddof=0)))


def test_count_kpi_matches_rows(frame: pd.DataFrame) -> None:
    spec = KPISpec(id="r", title="Rows", function=KPIFunction.COUNT)
    result = compute_kpi(frame, spec)
    assert result.ok
    assert result.value == len(frame)
    assert result.formatted == f"{len(frame):,}"


@pytest.mark.parametrize(
    "function, expected",
    [
        (KPIFunction.SUM, "sum"),
        (KPIFunction.MEAN, "mean"),
        (KPIFunction.MEDIAN, "median"),
        (KPIFunction.MIN, "min"),
        (KPIFunction.MAX, "max"),
    ],
)
def test_numeric_kpis_match_pandas(
    frame: pd.DataFrame, function: KPIFunction, expected: str
) -> None:
    spec = KPISpec(id="x", title="X", column="units", function=function)
    result = compute_kpi(frame, spec)
    assert result.ok
    assert result.value == pytest.approx(float(getattr(frame["units"], expected)()))


def test_distinct_kpi_counts_unique_values(frame: pd.DataFrame) -> None:
    spec = KPISpec(
        id="d", title="Regions", column="region", function=KPIFunction.DISTINCT
    )
    result = compute_kpi(frame, spec)
    assert result.ok
    assert result.value == frame["region"].nunique()


def test_kpi_without_column_returns_error(frame: pd.DataFrame) -> None:
    spec = KPISpec(id="bad", title="Bad", function=KPIFunction.SUM)
    result = compute_kpi(frame, spec)
    assert not result.ok
    assert result.error
    assert result.formatted == "—"


def test_nonnumeric_column_kpi_is_rejected(frame: pd.DataFrame) -> None:
    spec = KPISpec(
        id="bad", title="Bad", column="region", function=KPIFunction.SUM
    )
    result = compute_kpi(frame, spec)
    assert not result.ok


def test_formats_are_respected() -> None:
    assert (
        format_kpi_value(
            1234.5,
            KPISpec(
                id="a",
                title="A",
                number_format=KPIFormat.CURRENCY,
                decimals=2,
            ),
        )
        == "$1,234.50"
    )
    assert (
        format_kpi_value(
            0.256,
            KPISpec(
                id="b",
                title="B",
                number_format=KPIFormat.PERCENT,
                decimals=1,
            ),
        )
        == "25.6%"
    )


def test_default_dashboard_builds_visuals_and_date_panel(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = default_dashboard(frame, schema)
    assert config.kpis
    assert config.visuals
    assert config.date_analysis is not None
    result = build_dashboard(frame, config, schema)
    assert result.kpis and all(kpi.ok for kpi in result.kpis)
    assert result.visuals and any(visual.ok for visual in result.visuals)
    assert result.date_result is not None and result.date_result.ok
    assert result.total_rows == result.filtered_rows == len(frame)


def test_filters_reduce_kpis_and_visuals_consistently(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = DashboardConfig(
        title="Filtered",
        kpis=(
            KPISpec(id="rows", title="Rows", function=KPIFunction.COUNT),
            KPISpec(
                id="rev",
                title="Revenue",
                column="revenue",
                function=KPIFunction.SUM,
                number_format=KPIFormat.DECIMAL,
                decimals=2,
            ),
        ),
        visuals=(
            DashboardVisual(
                id="bars",
                title="Units by region",
                chart=ChartSpec(
                    chart_type=ChartType.BAR,
                    x="region",
                    y="revenue",
                    aggregation=Aggregation.SUM,
                ),
            ),
        ),
        filters=ChartFilters(categorical_filters={"region": ("North",)}),
    )
    result = build_dashboard(frame, config, schema)
    north = int((frame["region"] == "North").sum())
    assert result.filtered_rows == north
    assert result.kpis[0].value == north
    assert result.kpis[0].value == result.filtered_rows
    assert result.kpis[1].value == pytest.approx(
        float(frame.loc[frame["region"] == "North", "revenue"].sum())
    )


def test_date_analysis_periods(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    monthly, error = date_analysis_frame(
        frame,
        DateAnalysisSpec(
            column="order_date", period=DatePeriod.MONTH, function=DateFunction.COUNT
        ),
        schema,
    )
    assert error == ""
    assert monthly is not None
    assert len(monthly) == frame["order_date"].dt.to_period("M").nunique()
    assert monthly["value"].sum() == len(frame)


def test_date_analysis_rejects_missing_date_column(frame: pd.DataFrame) -> None:
    result_frame, error = date_analysis_frame(
        frame, DateAnalysisSpec(column="not_a_date")
    )
    assert result_frame is None
    assert error


def test_dashboard_round_trip_json(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = default_dashboard(frame, schema)
    payload = save_dashboard_json(config)
    restored = load_dashboard_json(payload)
    assert restored.title == config.title
    assert len(restored.kpis) == len(config.kpis)
    assert len(restored.visuals) == len(config.visuals)
    assert restored.date_analysis is not None
    assert restored.date_analysis.column == config.date_analysis.column


def test_dashboard_serialisation_preserves_specs(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = default_dashboard(frame, schema)
    data = dashboard_to_dict(config)
    assert json.dumps(data)  # pure JSON
    again = dashboard_from_dict(data)
    assert again.kpis[0].function is config.kpis[0].function
    assert again.visuals[0].chart.chart_type is config.visuals[0].chart.chart_type


def test_invalid_dashboard_json_is_rejected() -> None:
    with pytest.raises(ValueError):
        load_dashboard_json("{not json")


def test_dashboard_html_export(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = default_dashboard(frame, schema)
    config = DashboardConfig(
        title="My <Dashboard>",
        subtitle="Quarterly",
        kpis=config.kpis,
        visuals=config.visuals,
        date_analysis=config.date_analysis,
    )
    result = build_dashboard(frame, config, schema)
    html = build_dashboard_html(result)
    assert html.startswith("<!DOCTYPE html>")
    assert "My &lt;Dashboard&gt;" in html
    assert "Quarterly" in html
    assert "plotly" in html.lower()


def test_bad_visual_reports_warning_without_crashing(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = DashboardConfig(
        title="Broken",
        kpis=(KPISpec(id="rows", title="Rows", function=KPIFunction.COUNT),),
        visuals=(
            DashboardVisual(
                id="bad",
                title="Bad chart",
                chart=ChartSpec(chart_type=ChartType.BAR, x="not_a_column"),
            ),
        ),
    )
    result = build_dashboard(frame, config, schema)
    assert result.kpis[0].ok
    assert result.visuals[0].ok is False
    assert result.warnings
