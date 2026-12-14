"""Models for the generic P5 chart builder.

The models are Streamlit-free so chart preparation and validation can be tested
without a server. A chart is described by :class:`ChartSpec`; the service
returns a :class:`ChartResult` containing a Plotly figure or a readable error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import pandas as pd


class ChartType(str, Enum):
    """Supported chart families. Every type is dataset-independent."""

    BAR = "Bar"
    LINE = "Line"
    PIE = "Pie"
    DONUT = "Donut"
    SCATTER = "Scatter"
    HISTOGRAM = "Histogram"
    BOX = "Box"
    CORRELATION = "Correlation heatmap"

    def __str__(self) -> str:  # pragma: no cover - display convenience
        return self.value


class Aggregation(str, Enum):
    """How multiple rows in one group are reduced to one chart value."""

    NONE = "None"
    COUNT = "Count"
    SUM = "Sum"
    MEAN = "Mean"
    MEDIAN = "Median"
    MIN = "Minimum"
    MAX = "Maximum"
    DISTINCT = "Distinct count"

    def __str__(self) -> str:  # pragma: no cover - display convenience
        return self.value


class MissingPolicy(str, Enum):
    """Handling of missing values in the columns used by a chart."""

    DROP = "Drop rows with missing values"
    ZERO = "Treat missing values as zero"
    SHOW = "Show missing values as a category"

    def __str__(self) -> str:  # pragma: no cover - display convenience
        return self.value


class SortOrder(str, Enum):
    """Ordering applied to categorical axes and pie slices."""

    NONE = "None"
    CATEGORY_ASC = "Category ascending"
    CATEGORY_DESC = "Category descending"
    VALUE_ASC = "Value ascending"
    VALUE_DESC = "Value descending"

    def __str__(self) -> str:  # pragma: no cover - display convenience
        return self.value


@dataclass(frozen=True)
class ChartFilters:
    """Read-only filters applied before a chart is built.

    The shape deliberately mirrors the P4 explorer so the same rules (inclusive
    ranges, invalid ranges ignored, AND logic) are reused.
    """

    categorical_filters: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    numeric_filters: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    datetime_filters: Mapping[str, tuple[Any, Any]] = field(default_factory=dict)
    missing_columns: tuple[str, ...] = ()
    not_missing_columns: tuple[str, ...] = ()

    @property
    def active(self) -> bool:
        """True when at least one filter is set."""

        return bool(
            self.categorical_filters
            or self.numeric_filters
            or self.datetime_filters
            or self.missing_columns
            or self.not_missing_columns
        )


@dataclass(frozen=True)
class ChartStyle:
    """Theme-aware Plotly styling passed in by the UI layer."""

    colorway: tuple[str, ...] = (
        "#2563EB",
        "#0F9D6E",
        "#B9690B",
        "#7C3AED",
        "#DB2777",
        "#0891B2",
        "#65A30D",
        "#DC2626",
    )
    paper: str = "rgba(0,0,0,0)"
    plot: str = "rgba(0,0,0,0)"
    text: str = "#102A43"
    muted: str = "#5A718A"
    grid: str = "rgba(16,42,67,0.12)"
    template: str = "plotly_white"
    font_family: str = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"


@dataclass(frozen=True)
class ChartSpec:
    """A complete, user-facing chart configuration."""

    chart_type: ChartType = ChartType.BAR
    x: str | None = None
    y: str | None = None
    color: str | None = None
    size: str | None = None
    aggregation: Aggregation = Aggregation.COUNT
    title: str = ""
    subtitle: str = ""
    orientation: str = "Vertical"
    sort_order: SortOrder = SortOrder.NONE
    limit: int = 12
    bins: int = 20
    filters: ChartFilters = field(default_factory=ChartFilters)
    missing_policy: MissingPolicy = MissingPolicy.DROP
    show_legend: bool = True
    show_values: bool = True
    log_scale: bool = False
    columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChartResult:
    """Outcome of building one chart.

    ``figure`` is a Plotly figure when ``ok`` is True. It is ``None`` for an
    empty or invalid selection so the UI can show a clear empty state instead of
    an empty plot.
    """

    ok: bool
    figure: Any = None
    message: str = ""
    error: str = ""
    rows_used: int = 0
    warnings: tuple[str, ...] = ()
    data: pd.DataFrame | None = None


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------
# Chart specifications are the unit of persistence for the multi-chart
# workspace. Keeping the conversion here (instead of in a service) means the
# SQLite layer, JSON export and dashboard/report loaders all share one
# definition of the on-disk format.


def _json_scalar(value: Any) -> Any:
    """Keep JSON-native category values intact; stringify anything else.

    Categorical filters often hold integers or booleans. Converting every value
    to text would make saved projects stop matching those columns
    (``series.isin(["1"])`` does not match the integer ``1``), so native scalars
    are preserved and only non-JSON values (timestamps, numpy scalars, ...) are
    normalised.
    """

    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    item = getattr(value, "item", None)
    if callable(item):
        try:
            converted = item()
        except (TypeError, ValueError):
            converted = value
        if converted is not value:
            return _json_scalar(converted)
    return str(value)


def chart_filters_to_dict(filters: ChartFilters) -> dict[str, Any]:
    """Return a JSON-safe representation of chart filters."""

    return {
        "categorical_filters": {
            str(key): [_json_scalar(value) for value in values]
            for key, values in filters.categorical_filters.items()
        },
        "numeric_filters": {
            str(key): [bounds[0], bounds[1]]
            for key, bounds in filters.numeric_filters.items()
        },
        "datetime_filters": {
            str(key): [
                None if bounds[0] is None else str(bounds[0]),
                None if bounds[1] is None else str(bounds[1]),
            ]
            for key, bounds in filters.datetime_filters.items()
        },
        "missing_columns": list(filters.missing_columns),
        "not_missing_columns": list(filters.not_missing_columns),
    }


def chart_filters_from_dict(data: Any) -> ChartFilters:
    """Rebuild chart filters from persisted JSON, tolerating old/missing keys."""

    if not isinstance(data, dict):
        return ChartFilters()
    return ChartFilters(
        categorical_filters={
            str(key): tuple(values)
            for key, values in dict(data.get("categorical_filters", {})).items()
            if isinstance(values, (list, tuple))
        },
        numeric_filters={
            str(key): (bounds[0], bounds[1])
            for key, bounds in dict(data.get("numeric_filters", {})).items()
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2
        },
        datetime_filters={
            str(key): (bounds[0], bounds[1])
            for key, bounds in dict(data.get("datetime_filters", {})).items()
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2
        },
        missing_columns=tuple(str(value) for value in data.get("missing_columns", [])),
        not_missing_columns=tuple(
            str(value) for value in data.get("not_missing_columns", [])
        ),
    )


def _enum_or_first(enum: Any, value: Any) -> Any:
    try:
        return enum(value)
    except (ValueError, TypeError):
        return list(enum)[0]


def chart_spec_to_dict(spec: ChartSpec) -> dict[str, Any]:
    """JSON-safe representation of a chart specification."""

    return {
        "schema_version": 1,
        "chart_type": spec.chart_type.value,
        "x": spec.x,
        "y": spec.y,
        "color": spec.color,
        "size": spec.size,
        "aggregation": spec.aggregation.value,
        "title": spec.title,
        "subtitle": spec.subtitle,
        "orientation": spec.orientation,
        "sort_order": spec.sort_order.value,
        "limit": int(spec.limit),
        "bins": int(spec.bins),
        "filters": chart_filters_to_dict(spec.filters),
        "missing_policy": spec.missing_policy.value,
        "show_legend": bool(spec.show_legend),
        "show_values": bool(spec.show_values),
        "log_scale": bool(spec.log_scale),
        "columns": list(spec.columns),
    }


def chart_spec_from_dict(data: Any) -> ChartSpec:
    """Rebuild a chart specification from JSON, tolerating unknown values."""

    if not isinstance(data, dict):
        return ChartSpec()

    columns = data.get("columns", [])
    return ChartSpec(
        chart_type=_enum_or_first(ChartType, data.get("chart_type")),
        x=data.get("x") or None,
        y=data.get("y") or None,
        color=data.get("color") or None,
        size=data.get("size") or None,
        aggregation=_enum_or_first(Aggregation, data.get("aggregation")),
        title=str(data.get("title", "") or ""),
        subtitle=str(data.get("subtitle", "") or ""),
        orientation=str(data.get("orientation", "Vertical") or "Vertical"),
        sort_order=_enum_or_first(SortOrder, data.get("sort_order")),
        limit=int(data.get("limit", 12) or 12),
        bins=int(data.get("bins", 20) or 20),
        filters=chart_filters_from_dict(data.get("filters")),
        missing_policy=_enum_or_first(MissingPolicy, data.get("missing_policy")),
        show_legend=bool(data.get("show_legend", True)),
        show_values=bool(data.get("show_values", True)),
        log_scale=bool(data.get("log_scale", False)),
        columns=tuple(str(value) for value in columns)
        if isinstance(columns, (list, tuple))
        else (),
    )
