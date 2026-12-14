"""Generic Plotly chart building for Phase P5.

The service is Streamlit-free and dataset-independent. It receives a DataFrame,
the P2 schema, a :class:`ChartSpec` and a :class:`ChartStyle`, then returns a
ready-to-render Plotly figure or a precise validation error.

Key guarantees
--------------
- The source DataFrame is never modified; at most a short-lived copy of the
  columns used by the chart is built.
- Filters reuse the P4 explorer rules (AND logic, inclusive ranges, invalid
  ranges ignored with a warning).
- Missing values are handled explicitly: dropped, treated as zero for numeric
  measures, or shown as a ``(missing)`` category.
- Empty selections and incompatible columns return ``ok=False`` with an error
  instead of rendering a misleading empty chart.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pybi.data.typing import series_for_profiling
from pybi.models.dataset import ColumnSchema, DataType
from pybi.models.visualization import (
    Aggregation,
    ChartFilters,
    ChartResult,
    ChartSpec,
    ChartStyle,
    ChartType,
    MissingPolicy,
    SortOrder,
)
from pybi.services.exploration_service import (
    ExplorationConfig,
    column_groups,
    explore_dataframe,
)

MISSING_LABEL = "(missing)"
OTHER_LABEL = "Other"
MAX_PLOT_POINTS = 5000
MAX_CATEGORIES = 200

_NUMERIC_AGGREGATIONS = {
    Aggregation.SUM,
    Aggregation.MEAN,
    Aggregation.MEDIAN,
    Aggregation.MIN,
    Aggregation.MAX,
    Aggregation.NONE,
}


# ---------------------------------------------------------------------------
# Column typing helpers
# ---------------------------------------------------------------------------


def _detected_types(schema: Sequence[ColumnSchema]) -> dict[str, DataType]:
    return {item.name: item.detected_type for item in schema}


def _logical_type(
    dataframe: pd.DataFrame, column: str, schema: Sequence[ColumnSchema]
) -> DataType:
    detected = _detected_types(schema).get(column)
    if detected is not None:
        return detected
    series = dataframe[column]
    if pd.api.types.is_bool_dtype(series):
        return DataType.BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series):
        return DataType.DATETIME
    if pd.api.types.is_numeric_dtype(series):
        return DataType.NUMERIC
    return DataType.CATEGORICAL


def numeric_columns(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> tuple[str, ...]:
    """Return columns that can be used as numeric measures."""

    return column_groups(dataframe, schema)["numeric"]


def categorical_columns(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> tuple[str, ...]:
    """Return columns that can be used as categories or groups."""

    groups = column_groups(dataframe, schema)
    return groups["categorical"] + groups["other"]


def datetime_columns(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> tuple[str, ...]:
    """Return datetime columns usable for time-series charts."""

    return column_groups(dataframe, schema)["datetime"]


def _numeric_series(
    dataframe: pd.DataFrame, column: str, schema: Sequence[ColumnSchema]
) -> pd.Series:
    """Return a float copy of ``column``; invalid text becomes NaN."""

    detected = _detected_types(schema).get(column, DataType.UNKNOWN)
    raw = dataframe[column]
    values = series_for_profiling(raw, detected)
    return pd.to_numeric(values, errors="coerce").astype("float64")


def _category_series(series: pd.Series) -> pd.Series:
    """Return a stable string category series, preserving missing values."""

    values = series.astype("string")
    return values.where(values.notna(), None)


def _safe_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def apply_chart_filters(
    dataframe: pd.DataFrame,
    filters: ChartFilters,
    schema: Sequence[ColumnSchema] = (),
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Apply the shared P4 filter rules and return ``(filtered, warnings)``.

    The returned DataFrame is a short-lived positional copy of the matching
    rows. When nothing is active the source object is returned unchanged.
    """

    if not filters.active:
        return dataframe, ()

    config = ExplorationConfig(
        categorical_filters=dict(filters.categorical_filters),
        numeric_filters=dict(filters.numeric_filters),
        datetime_filters=dict(filters.datetime_filters),
        missing_columns=tuple(filters.missing_columns),
        not_missing_columns=tuple(filters.not_missing_columns),
        page_size=max(1, len(dataframe)),
        page_number=1,
    )
    result = explore_dataframe(dataframe, config, schema)
    positions = list(result.ordered_positions)
    if len(positions) == len(dataframe):
        return dataframe, tuple(result.warnings)
    if not positions:
        return dataframe.iloc[0:0], tuple(result.warnings)
    return dataframe.iloc[positions], tuple(result.warnings)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_spec(
    dataframe: pd.DataFrame,
    spec: ChartSpec,
    schema: Sequence[ColumnSchema] = (),
) -> tuple[str, ...]:
    """Return human-readable validation errors for a chart specification."""

    errors: list[str] = []
    available = {str(column) for column in dataframe.columns}
    numeric = set(numeric_columns(dataframe, schema))

    if dataframe.empty:
        return ("The dataset is empty.",)

    def missing_column(name: str | None) -> bool:
        return name is not None and name not in available

    for label, name in (("X axis", spec.x), ("Y axis", spec.y), ("Group / color", spec.color)):
        if missing_column(name):
            errors.append(f"The {label} column '{name}' is not in the dataset.")

    chart = spec.chart_type

    if chart in (ChartType.BAR, ChartType.LINE):
        if spec.aggregation is not Aggregation.COUNT:
            if not spec.x:
                errors.append("Select a column for the X axis.")
            if not spec.y:
                errors.append("Select a numeric column for the Y axis.")
            elif spec.y not in numeric:
                errors.append(
                    f"The Y axis column '{spec.y}' is not numeric. "
                    "Choose Count or a numeric measure."
                )
        elif not spec.x:
            errors.append("Select a column for the X axis.")

    elif chart in (ChartType.PIE, ChartType.DONUT):
        if not spec.x:
            errors.append("Select a column for the X axis.")
        if spec.aggregation is not Aggregation.COUNT:
            if not spec.y:
                errors.append("Select a numeric column for the Y axis.")
            elif spec.y not in numeric:
                errors.append(f"The Y axis column '{spec.y}' is not numeric.")

    elif chart is ChartType.SCATTER:
        if not spec.x or spec.x not in numeric:
            errors.append("Select a numeric column for the X axis.")
        if not spec.y or spec.y not in numeric:
            errors.append("Select a numeric column for the Y axis.")
        if spec.color and spec.color not in available:
            errors.append(f"The group column '{spec.color}' is not in the dataset.")
        if spec.size and spec.size not in available:  # type: ignore[attr-defined]
            errors.append("The size column is not in the dataset.")

    elif chart is ChartType.HISTOGRAM:
        if not spec.x or spec.x not in numeric:
            errors.append("Select a numeric column for the X axis.")
        if not 1 <= int(spec.bins) <= 200:
            errors.append("The number of bins must be between 1 and 200.")

    elif chart is ChartType.BOX:
        if not spec.y or spec.y not in numeric:
            errors.append("Select a numeric column for the Y axis.")
        if spec.x and spec.x not in available:
            errors.append(f"The X axis column '{spec.x}' is not in the dataset.")

    elif chart is ChartType.CORRELATION:
        chosen = [column for column in spec.columns if column in numeric]
        if len(chosen) < 2:
            errors.append("Select two or more numeric columns.")

    return tuple(errors)


def _truncate(limit: int) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        return MAX_CATEGORIES
    if value <= 0:
        return MAX_CATEGORIES
    return min(value, MAX_CATEGORIES)


def _sample_points(dataframe: pd.DataFrame, label: str) -> tuple[pd.DataFrame, str | None]:
    if len(dataframe) <= MAX_PLOT_POINTS:
        return dataframe, None
    return (
        dataframe.head(MAX_PLOT_POINTS),
        f"{label} shows the first {MAX_PLOT_POINTS:,} of {len(dataframe):,} "
        "plotted points for responsiveness.",
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _aggregate_frame(
    dataframe: pd.DataFrame,
    spec: ChartSpec,
    schema: Sequence[ColumnSchema],
) -> tuple[pd.DataFrame | None, str, tuple[str, ...]]:
    """Build a tidy ``x``/``color``/``value`` frame for grouped charts."""

    warnings: list[str] = []
    aggregation = spec.aggregation
    needs_measure = aggregation is not Aggregation.COUNT

    work = pd.DataFrame(index=dataframe.index)
    x_values = _category_series(dataframe[spec.x]) if spec.x else None
    if x_values is None:
        return None, "Select a column for the X axis.", ()

    if spec.missing_policy is MissingPolicy.SHOW:
        x_values = x_values.fillna(MISSING_LABEL)
    work["x"] = x_values

    if spec.color:
        color_values = _category_series(dataframe[spec.color])
        if spec.missing_policy is MissingPolicy.SHOW:
            color_values = color_values.fillna(MISSING_LABEL)
        work["color"] = color_values

    if needs_measure:
        if not spec.y:
            return None, "Select a numeric column for the Y axis.", ()
        work["value"] = _numeric_series(dataframe, spec.y, schema)

    if aggregation is Aggregation.COUNT:
        work["value"] = 1.0

    subset = ["x"]
    if "color" in work:
        subset.append("color")
    if "value" in work:
        subset.append("value")

    if spec.missing_policy is MissingPolicy.DROP:
        work = work.dropna(subset=subset)
    elif spec.missing_policy is MissingPolicy.ZERO:
        if "value" in work:
            work["value"] = work["value"].fillna(0.0)
        work["x"] = work["x"].fillna(MISSING_LABEL)
        if "color" in work:
            work["color"] = work["color"].fillna(MISSING_LABEL)
        work = work.dropna(subset=["x"])
    else:  # SHOW
        if "value" in work:
            work = work.dropna(subset=["value"])

    if work.empty:
        return None, "No valid values for this chart.", tuple(warnings)

    if aggregation is Aggregation.NONE:
        if len(work) > MAX_PLOT_POINTS:
            warnings.append(
                f"Showing the first {MAX_PLOT_POINTS:,} of {len(work):,} rows."
            )
            work = work.head(MAX_PLOT_POINTS)
        return work, "", tuple(warnings)

    keys = ["x"] + (["color"] if "color" in work else [])
    grouped = work.groupby(keys, dropna=False, observed=True)["value"]

    if aggregation is Aggregation.COUNT:
        values = grouped.size().astype("float64")
    elif aggregation is Aggregation.SUM:
        values = grouped.sum(min_count=1)
    elif aggregation is Aggregation.MEAN:
        values = grouped.mean()
    elif aggregation is Aggregation.MEDIAN:
        values = grouped.median()
    elif aggregation is Aggregation.MIN:
        values = grouped.min()
    elif aggregation is Aggregation.MAX:
        values = grouped.max()
    elif aggregation is Aggregation.DISTINCT:
        # Distinct count needs the original measure series; group size above
        # cannot express it, so recompute on the pre-aggregated work frame.
        values = work.groupby(keys, dropna=False, observed=True)["value"].nunique()
        values = values.astype("float64")
    else:  # pragma: no cover - defensive
        values = grouped.size().astype("float64")

    result = values.rename("value").reset_index()
    result = result.dropna(subset=["value"])
    return result, "", tuple(warnings)


def _sort_frame(
    frame: pd.DataFrame, spec: ChartSpec
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Apply the requested category/value ordering."""

    warnings: tuple[str, ...] = ()
    order = spec.sort_order
    if order is SortOrder.NONE or frame.empty:
        return frame, warnings

    if order is SortOrder.CATEGORY_ASC:
        return frame.sort_values("x", ascending=True, kind="stable"), warnings
    if order is SortOrder.CATEGORY_DESC:
        return frame.sort_values("x", ascending=False, kind="stable"), warnings
    if order is SortOrder.VALUE_ASC:
        return frame.sort_values("value", ascending=True, kind="stable"), warnings
    return frame.sort_values("value", ascending=False, kind="stable"), warnings


def _limit_frame(
    frame: pd.DataFrame, spec: ChartSpec
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Keep at most ``spec.limit`` categories (top values by default)."""

    if frame.empty:
        return frame, ()
    limit = _truncate(spec.limit)
    if frame["x"].nunique() <= limit:
        return frame, ()
    if spec.chart_type in (ChartType.PIE, ChartType.DONUT):
        totals = frame.groupby("x", dropna=False)["value"].sum()
        keep = totals.sort_values(ascending=False).head(max(1, limit - 1)).index
        kept = frame[frame["x"].isin(keep)].copy()
        removed = frame[~frame["x"].isin(keep)]
        if not removed.empty:
            if "color" in removed.columns:
                other = removed.groupby("color", dropna=False)["value"].sum().reset_index()
            else:
                other = pd.DataFrame(
                    {"value": [float(removed["value"].sum())]}
                )
            other["x"] = OTHER_LABEL
            kept = pd.concat([kept, other], ignore_index=True)
        return kept, (
            f"Showing the top {max(1, limit - 1):,} categories; "
            "the rest are grouped as 'Other'.",
        )
    keep = frame.head(limit)
    return keep, (
        f"Showing {len(keep):,} of {frame['x'].nunique():,} categories. "
        "Increase the maximum categories to see more.",
    )


# ---------------------------------------------------------------------------
# Figure styling
# ---------------------------------------------------------------------------


def _safe_text(value: str) -> str:
    return html.escape(str(value or ""))


def style_figure(figure: go.Figure, spec: ChartSpec, style: ChartStyle) -> go.Figure:
    """Apply the active theme and common layout options to a figure."""

    title_text = _safe_text(spec.title)
    if spec.subtitle:
        title_text = (
            f"{title_text}<br><span style='font-size:12px;color:{style.muted}'>"
            f"{_safe_text(spec.subtitle)}</span>"
        )

    figure.update_layout(
        template=style.template,
        paper_bgcolor=style.paper,
        plot_bgcolor=style.plot,
        font={"color": style.text, "family": style.font_family},
        colorway=list(style.colorway),
        title={"text": title_text, "x": 0.01, "xanchor": "left"} if title_text else None,
        margin={"l": 48, "r": 24, "t": 64 if title_text else 32, "b": 48},
        showlegend=spec.show_legend,
        legend={"orientation": "h", "y": -0.18, "x": 0},
        hovermode="closest",
    )
    figure.update_xaxes(gridcolor=style.grid, zerolinecolor=style.grid)
    figure.update_yaxes(gridcolor=style.grid, zerolinecolor=style.grid)
    if spec.log_scale:
        figure.update_yaxes(type="log")
    return figure


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def _build_grouped(
    dataframe: pd.DataFrame,
    spec: ChartSpec,
    schema: Sequence[ColumnSchema],
    style: ChartStyle,
) -> ChartResult:
    frame, error, warnings = _aggregate_frame(dataframe, spec, schema)
    if frame is None:
        return ChartResult(ok=False, error=error, warnings=warnings)
    frame, sort_warnings = _sort_frame(frame, spec)
    frame, limit_warnings = _limit_frame(frame, spec)
    warnings = tuple(warnings) + tuple(sort_warnings) + tuple(limit_warnings)
    if frame.empty:
        return ChartResult(ok=False, error="No valid values for this chart.", warnings=warnings)

    grouped = "color" in frame.columns
    figure = go.Figure()
    groups = (
        [(None, frame)] if not grouped else list(frame.groupby("color", dropna=False, observed=True))
    )

    horizontal = str(spec.orientation).lower().startswith("h")
    for index, (name, group) in enumerate(groups):
        label = None if name is None else str(name)
        color = style.colorway[index % len(style.colorway)]
        if spec.chart_type is ChartType.BAR:
            figure.add_trace(
                go.Bar(
                    x=group["value"] if horizontal else group["x"],
                    y=group["x"] if horizontal else group["value"],
                    name=label,
                    orientation="h" if horizontal else "v",
                    marker_color=color,
                    text=group["value"].map(lambda value: f"{value:,.4g}")
                    if spec.show_values
                    else None,
                    textposition="auto",
                )
            )
        elif spec.chart_type is ChartType.LINE:
            figure.add_trace(
                go.Scatter(
                    x=group["x"],
                    y=group["value"],
                    name=label,
                    mode="lines+markers",
                    line={"color": color, "width": 2.5},
                    marker={"size": 7},
                )
            )
        elif spec.chart_type in (ChartType.PIE, ChartType.DONUT):
            figure.add_trace(
                go.Pie(
                    labels=group["x"],
                    values=group["value"],
                    name=label,
                    hole=0.45 if spec.chart_type is ChartType.DONUT else 0.0,
                    textinfo="label+percent" if spec.show_values else "none",
                    marker={"colors": [
                        style.colorway[i % len(style.colorway)]
                        for i in range(len(group))
                    ]},
                )
            )

    figure = style_figure(figure, spec, style)
    if spec.chart_type is ChartType.PIE or spec.chart_type is ChartType.DONUT:
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        figure.update_layout(showlegend=spec.show_legend)
    return ChartResult(
        ok=True,
        figure=figure,
        message=f"Chart built from {len(frame):,} plotted categories.",
        rows_used=int(len(frame)),
        warnings=warnings,
        data=frame,
    )


def _build_scatter(
    dataframe: pd.DataFrame,
    spec: ChartSpec,
    schema: Sequence[ColumnSchema],
    style: ChartStyle,
) -> ChartResult:
    assert spec.x and spec.y
    x_values = _numeric_series(dataframe, spec.x, schema)
    y_values = _numeric_series(dataframe, spec.y, schema)
    work = pd.DataFrame({"x": x_values, "y": y_values})

    marker: dict[str, Any] = {"size": 8, "opacity": 0.78}
    warnings: list[str] = []
    if spec.color:
        detected = _logical_type(dataframe, spec.color, schema)
        if detected is DataType.NUMERIC:
            work["color"] = _numeric_series(dataframe, spec.color, schema)
            marker.update(
                color=work["color"],
                colorscale="Viridis",
                showscale=True,
                colorbar={"title": spec.color},
            )
        else:
            work["color"] = _category_series(dataframe[spec.color])
    if spec.size:
        work["size"] = _numeric_series(dataframe, spec.size, schema)  # type: ignore[attr-defined]

    position_by_size = spec.size is not None  # type: ignore[attr-defined]
    if position_by_size:
        work = work.dropna(subset=["size"])
        sizes = work["size"].clip(lower=0)
        maximum = float(sizes.max()) if len(sizes) else 0.0
        work["marker_size"] = (
            8 + 34 * (sizes / maximum) if maximum > 0 else pd.Series(10.0, index=work.index)
        )
        marker.update(size=work["marker_size"], sizemode="diameter")

    if spec.missing_policy is MissingPolicy.ZERO:
        work[["x", "y"]] = work[["x", "y"]].fillna(0.0)
    else:
        work = work.dropna(subset=["x", "y"])

    if work.empty:
        return ChartResult(ok=False, error="No valid values for this chart.")

    work, sample_warning = _sample_points(work, "Scatter plot")
    if sample_warning:
        warnings.append(sample_warning)

    if "color" in work and not pd.api.types.is_numeric_dtype(work["color"]):
        categories = work["color"].fillna(MISSING_LABEL)
        figure = go.Figure()
        for index, (name, group) in enumerate(
            work.assign(_cat=categories).groupby("_cat", dropna=False, observed=True)
        ):
            figure.add_trace(
                go.Scatter(
                    x=group["x"],
                    y=group["y"],
                    mode="markers",
                    name=str(name),
                    marker={**marker, "color": style.colorway[index % len(style.colorway)]},
                )
            )
    else:
        figure = go.Figure(
            go.Scatter(
                x=work["x"],
                y=work["y"],
                mode="markers",
                marker=marker,
                name=spec.y,
            )
        )

    figure = style_figure(figure, spec, style)
    figure.update_xaxes(title_text=_safe_text(spec.x))
    figure.update_yaxes(title_text=_safe_text(spec.y))
    return ChartResult(
        ok=True,
        figure=figure,
        message=f"Scatter plot built from {len(work):,} rows.",
        rows_used=int(len(work)),
        warnings=tuple(warnings),
        data=work,
    )


def _build_histogram(
    dataframe: pd.DataFrame,
    spec: ChartSpec,
    schema: Sequence[ColumnSchema],
    style: ChartStyle,
) -> ChartResult:
    assert spec.x
    values = _numeric_series(dataframe, spec.x, schema)
    work = pd.DataFrame({"x": values})
    if spec.missing_policy is MissingPolicy.ZERO:
        work["x"] = work["x"].fillna(0.0)
    else:
        work = work.dropna(subset=["x"])
    if work.empty:
        return ChartResult(ok=False, error="No valid values for this chart.")

    bins = max(1, min(200, int(spec.bins)))
    figure = go.Figure()
    warnings: list[str] = []
    if spec.color:
        categories = _category_series(dataframe.loc[work.index, spec.color]).fillna(
            MISSING_LABEL
        )
        for index, (name, group) in enumerate(
            work.assign(_cat=categories).groupby("_cat", dropna=False, observed=True)
        ):
            figure.add_trace(
                go.Histogram(
                    x=group["x"],
                    name=str(name),
                    nbinsx=bins,
                    marker_color=style.colorway[index % len(style.colorway)],
                    opacity=0.75,
                )
            )
        figure.update_layout(barmode="overlay")
    else:
        figure.add_trace(
            go.Histogram(
                x=work["x"],
                nbinsx=bins,
                marker_color=style.colorway[0],
            )
        )
    figure = style_figure(figure, spec, style)
    figure.update_xaxes(title_text=_safe_text(spec.x))
    figure.update_yaxes(title_text="Count")
    return ChartResult(
        ok=True,
        figure=figure,
        message=f"Histogram built from {len(work):,} values.",
        rows_used=int(len(work)),
        warnings=tuple(warnings),
        data=work,
    )


def _build_box(
    dataframe: pd.DataFrame,
    spec: ChartSpec,
    schema: Sequence[ColumnSchema],
    style: ChartStyle,
) -> ChartResult:
    assert spec.y
    values = _numeric_series(dataframe, spec.y, schema)
    work = pd.DataFrame({"y": values})
    if spec.x:
        work["x"] = _category_series(dataframe[spec.x])
    if spec.missing_policy is MissingPolicy.ZERO:
        work["y"] = work["y"].fillna(0.0)
    work = work.dropna(subset=["y"])
    if work.empty:
        return ChartResult(ok=False, error="No valid values for this chart.")

    figure = go.Figure()
    if spec.x:
        categories = work["x"].fillna(MISSING_LABEL)
        for index, (name, group) in enumerate(
            work.assign(_cat=categories).groupby("_cat", dropna=False, observed=True)
        ):
            figure.add_trace(
                go.Box(
                    y=group["y"],
                    name=str(name),
                    marker_color=style.colorway[index % len(style.colorway)],
                    boxmean=True,
                )
            )
    else:
        figure.add_trace(
            go.Box(y=work["y"], name=spec.y, marker_color=style.colorway[0], boxmean=True)
        )

    figure = style_figure(figure, spec, style)
    figure.update_yaxes(title_text=_safe_text(spec.y))
    return ChartResult(
        ok=True,
        figure=figure,
        message=f"Box plot built from {len(work):,} values.",
        rows_used=int(len(work)),
        warnings=(),
        data=work,
    )


def _build_correlation(
    dataframe: pd.DataFrame,
    spec: ChartSpec,
    schema: Sequence[ColumnSchema],
    style: ChartStyle,
) -> ChartResult:
    available_numeric = list(numeric_columns(dataframe, schema))
    chosen = [column for column in spec.columns if column in available_numeric]
    if len(chosen) < 2:
        return ChartResult(ok=False, error="Select two or more numeric columns.")

    frame = pd.DataFrame(
        {column: _numeric_series(dataframe, column, schema) for column in chosen}
    )
    frame = frame.replace([np.inf, -np.inf], np.nan)
    if frame.dropna(how="all").empty:
        return ChartResult(ok=False, error="No valid values for this chart.")

    correlation = frame.corr(method="pearson", numeric_only=True)
    labels = [str(column) for column in correlation.columns]
    figure = go.Figure(
        go.Heatmap(
            z=correlation.to_numpy(dtype="float64"),
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale="RdBu",
            colorbar={"title": "r"},
            hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
        )
    )
    figure = style_figure(figure, spec, style)
    figure.update_layout(yaxis={"autorange": "reversed"})
    return ChartResult(
        ok=True,
        figure=figure,
        message=f"Correlation matrix for {len(labels):,} numeric columns.",
        rows_used=int(frame.dropna(how="all").shape[0]),
        warnings=(),
        data=correlation,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_chart(
    dataframe: pd.DataFrame,
    spec: ChartSpec,
    schema: Sequence[ColumnSchema] = (),
    style: ChartStyle | None = None,
) -> ChartResult:
    """Validate, filter and build one chart.

    A source-level empty dataset is a valid chart precondition failure; callers
    should still show a friendly empty state. Filtering happens before the
    chart-specific preparation so every chart type obeys the same rules.
    """

    style = style or ChartStyle()
    if dataframe.empty:
        return ChartResult(ok=False, error="The dataset is empty.")

    errors = validate_spec(dataframe, spec, schema)
    if errors:
        return ChartResult(ok=False, error=" ".join(errors))

    filtered, filter_warnings = apply_chart_filters(dataframe, spec.filters, schema)
    if filtered.empty:
        return ChartResult(
            ok=False,
            error="No rows match the current filters.",
            warnings=filter_warnings,
        )

    if spec.chart_type is ChartType.CORRELATION:
        result = _build_correlation(filtered, spec, schema, style)
    elif spec.chart_type is ChartType.SCATTER:
        result = _build_scatter(filtered, spec, schema, style)
    elif spec.chart_type is ChartType.HISTOGRAM:
        result = _build_histogram(filtered, spec, schema, style)
    elif spec.chart_type is ChartType.BOX:
        result = _build_box(filtered, spec, schema, style)
    else:
        result = _build_grouped(filtered, spec, schema, style)

    if filter_warnings:
        result = ChartResult(
            ok=result.ok,
            figure=result.figure,
            message=result.message,
            error=result.error,
            rows_used=result.rows_used,
            warnings=tuple(filter_warnings) + tuple(result.warnings),
            data=result.data,
        )
    return result


def chart_builder_hint(chart_type: ChartType) -> tuple[str, str]:
    """Return a short ``(x_hint, y_hint)`` description for the UI."""

    if chart_type in (ChartType.BAR, ChartType.LINE):
        return ("Category or date", "Numeric measure (optional for Count)")
    if chart_type in (ChartType.PIE, ChartType.DONUT):
        return ("Category", "Numeric measure (optional for Count)")
    if chart_type is ChartType.SCATTER:
        return ("Numeric X", "Numeric Y")
    if chart_type is ChartType.HISTOGRAM:
        return ("Numeric column", "—")
    if chart_type is ChartType.BOX:
        return ("Optional grouping", "Numeric measure")
    return ("—", "Select numeric columns below")


def style_from_theme(theme: Any) -> ChartStyle:
    """Build a :class:`ChartStyle` from the shared theme tokens.

    ``theme`` is duck-typed so this module stays independent of the UI package.
    """

    colorway = (
        theme.primary,
        theme.success,
        theme.warning,
        "#7C3AED",
        "#DB2777",
        "#0891B2",
        "#65A30D",
        theme.error,
    )
    dark = str(getattr(theme, "name", "")) == "Dark"
    return ChartStyle(
        colorway=tuple(colorway),
        paper="rgba(0,0,0,0)",
        plot="rgba(0,0,0,0)",
        text=theme.text,
        muted=theme.muted,
        grid=theme.border,
        template="plotly_dark" if dark else "plotly_white",
    )


def recommend_charts(
    dataframe: pd.DataFrame,
    schema: Sequence[ColumnSchema] = (),
    limit: int = 6,
) -> tuple[tuple[ChartSpec, str], ...]:
    """Suggest a small set of chart specs with plain-language reasons.

    Suggestions are deterministic, dataset-generic and never applied automatically.
    The caller decides which ones to add.
    """
    if dataframe is None or dataframe.empty:
        return ()

    numeric = list(numeric_columns(dataframe, schema))
    categorical = list(categorical_columns(dataframe, schema))
    dates = list(datetime_columns(dataframe, schema))
    identifiers = {item.name for item in schema if getattr(item, "is_identifier", False)}
    measures = [c for c in numeric if c not in identifiers] or numeric
    cats = [c for c in categorical if c not in identifiers] or categorical
    date_cols = [c for c in dates if c not in identifiers] or dates

    recs: list[tuple[ChartSpec, str]] = []
    seen: set[str] = set()

    def add(spec: ChartSpec, reason: str) -> None:
        key = (
            spec.chart_type.value, spec.x, spec.y, spec.color, spec.aggregation.value,
            tuple(spec.columns), spec.title, spec.limit, spec.bins, spec.missing_policy.value,
        )
        if key in seen or len(recs) >= limit:
            return
        seen.add(key)
        recs.append((spec, reason))

    if cats:
        col = cats[0]
        add(
            ChartSpec(chart_type=ChartType.BAR, x=col, aggregation=Aggregation.COUNT,
                      title=f"{col} distribution", sort_order=SortOrder.VALUE_DESC, limit=12),
            f"'{col}' is categorical, so a bar chart shows how many rows fall into each category."
        )
    if date_cols and measures:
        d, m = date_cols[0], measures[0]
        add(
            ChartSpec(chart_type=ChartType.LINE, x=d, y=m, aggregation=Aggregation.MEAN,
                      title=f"Average {m} over {d}", sort_order=SortOrder.CATEGORY_ASC),
            f"'{d}' is a date and '{m}' is numeric, so a line chart shows how the average {m} changes over time."
        )
    if measures:
        m = measures[0]
        add(
            ChartSpec(chart_type=ChartType.HISTOGRAM, x=m, bins=20,
                      title=f"{m} distribution"),
            f"'{m}' is numeric, so a histogram shows its distribution and spread."
        )
    if cats and measures:
        c, m = cats[0], measures[0]
        add(
            ChartSpec(chart_type=ChartType.BAR, x=c, y=m, aggregation=Aggregation.MEAN,
                      title=f"Average {m} by {c}", sort_order=SortOrder.VALUE_DESC, limit=12),
            f"'{c}' is categorical and '{m}' is numeric, so this bar chart compares the average {m} across categories."
        )
    if len(measures) >= 2:
        x, y = measures[0], measures[1]
        add(
            ChartSpec(chart_type=ChartType.SCATTER, x=x, y=y,
                      title=f"{y} vs {x}"),
            f"'{x}' and '{y}' are both numeric, so a scatter plot shows their relationship."
        )
    if len(measures) >= 2:
        cols = tuple(measures[: min(6, len(measures))])
        add(
            ChartSpec(chart_type=ChartType.CORRELATION, columns=cols,
                      title="Correlation heatmap"),
            "A correlation heatmap compares numeric measures to reveal linear relationships."
        )
    if len(cats) > 1:
        col = cats[1]
        add(
            ChartSpec(chart_type=ChartType.PIE, x=col, aggregation=Aggregation.COUNT,
                      title=f"{col} share", sort_order=SortOrder.VALUE_DESC, limit=8),
            f"'{col}' is categorical, so a pie chart shows the share of each category."
        )

    return tuple(recs[:limit])
