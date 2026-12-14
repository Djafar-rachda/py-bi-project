"""Tests for Phase P5: the generic, dataset-independent chart builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from pybi.data.typing import build_schema
from pybi.models.visualization import (
    Aggregation,
    ChartFilters,
    ChartSpec,
    ChartStyle,
    ChartType,
    MissingPolicy,
    SortOrder,
)
from pybi.services.visualization_service import (
    apply_chart_filters,
    build_chart,
    categorical_columns,
    datetime_columns,
    numeric_columns,
    style_from_theme,
    validate_spec,
)


@pytest.fixture()
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 90
    data = pd.DataFrame(
        {
            "region": rng.choice(["North", "South", "East"], n),
            "product": rng.choice(["Widget", "Gadget"], n),
            "units": rng.integers(1, 20, n),
            "price": rng.normal(25, 4, n).round(2),
            "order_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
    data.loc[data.index[:4], "units"] = np.nan
    data.loc[data.index[4:6], "region"] = None
    data["revenue"] = data["units"] * data["price"]
    return data


def _types(frame: pd.DataFrame) -> dict[str, object]:
    return {item.name: item.detected_type for item in build_schema(frame)}


def test_column_detection_is_generic(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    assert "units" in numeric_columns(frame, schema)
    assert "region" in categorical_columns(frame, schema)
    assert "order_date" in datetime_columns(frame, schema)


def test_numeric_and_category_detection_without_schema(frame: pd.DataFrame) -> None:
    # No schema supplied: detection must still fall back to pandas dtypes.
    assert "price" in numeric_columns(frame)
    assert "product" in categorical_columns(frame)
    assert "order_date" in datetime_columns(frame)


@pytest.mark.parametrize(
    "chart_type",
    [
        ChartType.BAR,
        ChartType.LINE,
        ChartType.PIE,
        ChartType.DONUT,
        ChartType.SCATTER,
        ChartType.HISTOGRAM,
        ChartType.BOX,
        ChartType.CORRELATION,
    ],
)
def test_every_chart_type_builds_a_figure(
    frame: pd.DataFrame, chart_type: ChartType
) -> None:
    schema = build_schema(frame)
    if chart_type is ChartType.SCATTER:
        spec = ChartSpec(chart_type=chart_type, x="units", y="price")
    elif chart_type is ChartType.HISTOGRAM:
        spec = ChartSpec(chart_type=chart_type, x="price")
    elif chart_type is ChartType.BOX:
        spec = ChartSpec(chart_type=chart_type, x="region", y="price")
    elif chart_type is ChartType.CORRELATION:
        spec = ChartSpec(chart_type=chart_type, columns=("units", "price", "revenue"))
    else:
        spec = ChartSpec(
            chart_type=chart_type,
            x="region",
            y="units",
            aggregation=Aggregation.SUM,
        )
    result = build_chart(frame, spec, schema)
    assert result.ok, result.error
    assert isinstance(result.figure, go.Figure)
    assert result.rows_used > 0


def test_aggregation_values_match_expected_totals(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    spec = ChartSpec(
        chart_type=ChartType.BAR,
        x="region",
        y="price",
        aggregation=Aggregation.MEAN,
        sort_order=SortOrder.CATEGORY_ASC,
    )
    result = build_chart(frame, spec, schema)
    assert result.ok
    expected = frame.groupby("region")["price"].mean().sort_index()
    trace = result.figure.data[0]
    assert list(trace.x) == list(expected.index)
    assert np.allclose(list(trace.y), list(expected.values), atol=1e-6)


def test_count_aggregation_uses_row_counts(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    spec = ChartSpec(
        chart_type=ChartType.BAR,
        x="product",
        y=None,
        aggregation=Aggregation.COUNT,
        sort_order=SortOrder.VALUE_DESC,
    )
    result = build_chart(frame, spec, schema)
    assert result.ok
    assert sum(result.figure.data[0].y) == len(frame)


def test_missing_policy_drop_and_zero(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    dropped = build_chart(
        frame,
        ChartSpec(
            chart_type=ChartType.SCATTER,
            x="units",
            y="price",
            missing_policy=MissingPolicy.DROP,
        ),
        schema,
    )
    zero = build_chart(
        frame,
        ChartSpec(
            chart_type=ChartType.SCATTER,
            x="units",
            y="price",
            missing_policy=MissingPolicy.ZERO,
        ),
        schema,
    )
    assert dropped.ok and zero.ok
    assert zero.rows_used > dropped.rows_used


def test_show_missing_as_category(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    spec = ChartSpec(
        chart_type=ChartType.BAR,
        x="region",
        y=None,
        aggregation=Aggregation.COUNT,
        missing_policy=MissingPolicy.SHOW,
    )
    result = build_chart(frame, spec, schema)
    assert result.ok
    labels = {str(value) for value in result.figure.data[0].x}
    assert any("missing" in label.lower() for label in labels)


def test_top_n_limits_categories(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    spec = ChartSpec(
        chart_type=ChartType.BAR,
        x="product",
        y="price",
        aggregation=Aggregation.SUM,
        limit=1,
    )
    result = build_chart(frame, spec, schema)
    assert result.ok
    labels = [str(value) for value in result.figure.data[0].x]
    assert len(labels) <= 2  # one category plus an optional "Other" bucket


def test_filters_are_applied_and_read_only(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    original = frame.copy(deep=True)
    filters = ChartFilters(categorical_filters={"region": ("North",)})
    filtered, warnings = apply_chart_filters(frame, filters, schema)
    assert set(filtered["region"].dropna().unique()) == {"North"}
    assert warnings == ()
    pd.testing.assert_frame_equal(frame, original)

    spec = ChartSpec(
        chart_type=ChartType.BAR,
        x="product",
        y="price",
        aggregation=Aggregation.SUM,
        filters=filters,
    )
    result = build_chart(frame, spec, schema)
    assert result.ok
    expected_total = float(frame.loc[frame["region"] == "North", "price"].sum())
    assert float(sum(result.figure.data[0].y)) == pytest.approx(expected_total, rel=1e-6)


def test_numeric_and_date_filters_are_inclusive(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    filters = ChartFilters(
        numeric_filters={"units": (5, 10)},
        datetime_filters={
            "order_date": (
                pd.Timestamp("2024-01-10"),
                pd.Timestamp("2024-01-20"),
            )
        },
    )
    result, _ = apply_chart_filters(frame, filters, schema)
    assert not result.empty
    assert result["units"].between(5, 10).all()
    assert result["order_date"].min() >= pd.Timestamp("2024-01-10")
    assert result["order_date"].max() <= pd.Timestamp("2024-01-20")


def test_validation_reports_missing_columns(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    errors = validate_spec(
        frame, ChartSpec(chart_type=ChartType.BAR, x="does_not_exist"), schema
    )
    assert errors
    assert any("does_not_exist" in error for error in errors)


def test_invalid_spec_returns_error_not_exception(frame: pd.DataFrame) -> None:
    result = build_chart(frame, ChartSpec(chart_type=ChartType.BAR, x="nope"))
    assert not result.ok
    assert isinstance(result.error, str) and result.error


def test_empty_frame_returns_clear_message() -> None:
    empty = pd.DataFrame({"region": pd.Series(dtype="object")})
    result = build_chart(
        empty, ChartSpec(chart_type=ChartType.BAR, x="region")
    )
    assert not result.ok
    assert result.error


def test_theme_style_is_theme_aware() -> None:
    class ThemeStub:
        primary = "#111111"
        success = "#222222"
        warning = "#333333"
        error = "#444444"
        text = "#102a43"
        muted = "#5a718a"
        border = "rgba(0,0,0,0.1)"
        name = "Light"

    style = style_from_theme(ThemeStub())
    assert isinstance(style, ChartStyle)
    assert style.colorway[:2] == ("#111111", "#222222")


def test_style_applied_to_figure(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    style = ChartStyle(colorway=("#abcdef",), paper="#000000", text="#ffffff")
    result = build_chart(
        frame,
        ChartSpec(chart_type=ChartType.BAR, x="region", title="Custom title"),
        schema,
        style,
    )
    assert result.ok
    assert result.figure.layout.title.text == "Custom title"
