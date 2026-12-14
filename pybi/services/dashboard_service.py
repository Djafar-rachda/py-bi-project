"""P6 dashboard orchestration: KPI computation, suggestions, persistence.

The service is Streamlit-free. A dashboard is a :class:`DashboardConfig`; the
service computes a consistent :class:`DashboardResult` from one filtered
snapshot so every KPI and visual describes exactly the same rows.

Nothing here writes to the source DataFrame. Filters reuse the P4/P5 rules and
invalid KPI configurations return readable errors instead of invented numbers.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pybi.data.typing import series_for_profiling
from pybi.models.dashboard import (
    DashboardConfig,
    DashboardResult,
    DashboardVisual,
    DateAnalysisSpec,
    DateFunction,
    DatePeriod,
    KPIFormat,
    KPIFunction,
    KPIResult,
    KPISpec,
    kpi_from_dict,
    kpi_to_dict,
)
from pybi.models.dataset import ColumnSchema, DataType
from pybi.models.visualization import (
    Aggregation,
    ChartResult,
    ChartSpec,
    ChartStyle,
    ChartType,
    SortOrder,
    chart_filters_from_dict as _filters_from_dict,
    chart_filters_to_dict as _filters_to_dict,
    chart_spec_from_dict,
    chart_spec_to_dict,
)
from pybi.services.exploration_service import column_groups
from pybi.services.visualization_service import (
    apply_chart_filters,
    build_chart,
    style_figure,
)


# ---------------------------------------------------------------------------
# KPI suggestions
# ---------------------------------------------------------------------------


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_") or "value"


def _is_additive_numeric_name(name: str) -> bool:
    lowered = str(name).strip().lower()
    additive = (
        "revenue", "sales", "amount", "total", "cost", "profit",
        "qty", "quantity", "units", "count", "spend", "volume",
        "orders", "income", "expense", "budget",
    )
    return any(token in lowered for token in additive)


def _is_average_numeric_name(name: str) -> bool:
    lowered = str(name).strip().lower()
    average_like = (
        "age", "score", "rate", "ratio", "percent", "pct", "duration", "time",
        "temperature", "temp", "rating", "index", "latency", "distance", "speed",
        "weight", "height", "price", "value", "mean", "avg",
    )
    return any(token in lowered for token in average_like)


def _numeric_kpi_spec(column: str) -> KPISpec:
    """Choose a meaningful numeric KPI; avoid misleading sums like Total Age."""
    if _is_average_numeric_name(column) and not _is_additive_numeric_name(column):
        return KPISpec(
            id=f"mean_{_slug(column)}",
            title=f"Average {column}",
            column=column,
            function=KPIFunction.MEAN,
            number_format=KPIFormat.DECIMAL,
            decimals=2,
        )
    if _is_additive_numeric_name(column) and not _is_average_numeric_name(column):
        return KPISpec(
            id=f"sum_{_slug(column)}",
            title=f"Total {column}",
            column=column,
            function=KPIFunction.SUM,
            number_format=KPIFormat.DECIMAL,
            decimals=2,
        )
    # Ambiguous numeric: average is safer/more honest than sum.
    return KPISpec(
        id=f"mean_{_slug(column)}",
        title=f"Average {column}",
        column=column,
        function=KPIFunction.MEAN,
        number_format=KPIFormat.DECIMAL,
        decimals=2,
    )


def suggest_kpis(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = (), limit: int = 4
) -> tuple[KPISpec, ...]:
    """Return a small set of honest, dataset-independent KPI suggestions.

    Suggestions are type-aware and conservative: row count, meaningful numeric
    aggregates (sum for additive measures, average for scale-like measures), and
    distinct counts for categorical columns. No values are precomputed here.
    """

    suggestions: list[KPISpec] = [
        KPISpec(
            id="row_count",
            title="Row count",
            column=None,
            function=KPIFunction.COUNT,
            number_format=KPIFormat.NUMBER,
        )
    ]
    groups = column_groups(dataframe, schema)
    identifiers = {
        item.name for item in schema if getattr(item, "is_identifier", False)
    }
    numeric = [name for name in groups["numeric"] if name not in identifiers]
    categorical = [name for name in groups["categorical"] if name not in identifiers]

    for column in numeric[:2]:
        suggestions.append(_numeric_kpi_spec(column))

    if categorical:
        suggestions.append(
            KPISpec(
                id=f"distinct_{_slug(categorical[0])}",
                title=f"Distinct {categorical[0]}",
                column=categorical[0],
                function=KPIFunction.DISTINCT,
                number_format=KPIFormat.NUMBER,
            )
        )

    unique: list[KPISpec] = []
    seen: set[str] = set()
    for suggestion in suggestions:
        if suggestion.id not in seen:
            unique.append(suggestion)
            seen.add(suggestion.id)
    return tuple(unique[: max(1, int(limit))])


# ---------------------------------------------------------------------------
# KPI computation and formatting
# ---------------------------------------------------------------------------


def _numeric_values(
    dataframe: pd.DataFrame, column: str, schema: Sequence[ColumnSchema]
) -> pd.Series:
    detected = {item.name: item.detected_type for item in schema}.get(
        column, DataType.UNKNOWN
    )
    values = pd.to_numeric(
        series_for_profiling(dataframe[column], detected), errors="coerce"
    ).astype("float64")
    return values.replace([np.inf, -np.inf], np.nan)


def format_kpi_value(value: float | int | None, spec: KPISpec) -> str:
    """Format a KPI value according to its spec, never inventing a number."""

    if value is None:
        return "—"
    decimals = max(0, min(6, int(spec.decimals)))
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(numeric):
        return "—"

    prefix = spec.prefix or ("$" if spec.number_format is KPIFormat.CURRENCY else "")
    suffix = spec.suffix
    if spec.number_format is KPIFormat.PERCENT:
        body = f"{numeric * 100:,.{decimals}f}%"
    elif spec.number_format is KPIFormat.CURRENCY:
        body = f"{numeric:,.{max(2, decimals)}f}"
    elif spec.number_format is KPIFormat.DECIMAL:
        body = f"{numeric:,.{decimals}f}"
    else:
        body = f"{numeric:,.{decimals}f}" if decimals else f"{numeric:,.0f}"
    return f"{prefix}{body}{suffix}"


def compute_kpi(
    dataframe: pd.DataFrame,
    spec: KPISpec,
    schema: Sequence[ColumnSchema] = (),
) -> KPIResult:
    """Compute one KPI with type validation and honest empty results."""

    rows = int(len(dataframe))
    if dataframe.empty:
        return KPIResult(ok=False, spec=spec, error="The dataset is empty.", rows_used=0)

    function = spec.function
    column = spec.column
    if function is KPIFunction.COUNT:
        value: float | int = rows
        return KPIResult(
            ok=True, spec=spec, value=value, formatted=format_kpi_value(value, spec), rows_used=rows
        )

    if not column or column not in dataframe.columns:
        return KPIResult(
            ok=False,
            spec=spec,
            error="Select a column for this KPI.",
            rows_used=rows,
        )

    if function is KPIFunction.DISTINCT:
        try:
            value = int(dataframe[column].nunique(dropna=True))
        except (TypeError, ValueError):
            value = int(dataframe[column].astype("string").nunique(dropna=True))
        return KPIResult(
            ok=True, spec=spec, value=value, formatted=format_kpi_value(value, spec), rows_used=rows
        )

    numeric = _numeric_values(dataframe, column, schema)
    finite = numeric.dropna()
    if finite.empty:
        return KPIResult(
            ok=False,
            spec=spec,
            error=f"No numeric values are available in '{column}'.",
            rows_used=rows,
        )

    if function is KPIFunction.SUM:
        value = float(finite.sum())
    elif function is KPIFunction.MEAN:
        value = float(finite.mean())
    elif function is KPIFunction.MEDIAN:
        value = float(finite.median())
    elif function is KPIFunction.MIN:
        value = float(finite.min())
    elif function is KPIFunction.MAX:
        value = float(finite.max())
    elif function is KPIFunction.STD:
        value = float(finite.std(ddof=0))
    else:  # pragma: no cover - defensive
        return KPIResult(ok=False, spec=spec, error="Unsupported KPI function.", rows_used=rows)

    return KPIResult(
        ok=True,
        spec=spec,
        value=value,
        formatted=format_kpi_value(value, spec),
        rows_used=rows,
    )


# ---------------------------------------------------------------------------
# Date analysis
# ---------------------------------------------------------------------------


_PERIOD_FREQUENCY = {
    DatePeriod.DAY: "D",
    DatePeriod.WEEK: "W-MON",
    DatePeriod.MONTH: "M",
    DatePeriod.YEAR: "Y",
}


def date_analysis_frame(
    dataframe: pd.DataFrame,
    spec: DateAnalysisSpec,
    schema: Sequence[ColumnSchema] = (),
) -> tuple[pd.DataFrame | None, str]:
    """Return a tidy ``period``/``value`` frame for the time-series panel."""

    if spec.column not in dataframe.columns:
        return None, f"The date column '{spec.column}' is not in the dataset."
    if dataframe.empty:
        return None, "The dataset is empty."

    parsed = pd.to_datetime(dataframe[spec.column], errors="coerce", format="mixed")
    if getattr(parsed.dtype, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    work = pd.DataFrame({"_date": parsed})
    if spec.function is not DateFunction.COUNT:
        if not spec.measure or spec.measure not in dataframe.columns:
            return None, "Select a numeric measure for the date analysis."
        work["_value"] = _numeric_values(dataframe, spec.measure, schema)
    work = work.dropna(subset=["_date"])
    if work.empty:
        return None, "No valid dates are available in the selected column."

    period = work["_date"].dt.to_period(_PERIOD_FREQUENCY[spec.period])
    work["_period"] = period.dt.start_time
    grouped = work.groupby("_period", dropna=True)
    if spec.function is DateFunction.COUNT:
        values = grouped.size().astype("float64")
    elif spec.function is DateFunction.SUM:
        values = grouped["_value"].sum(min_count=1)
    else:
        values = grouped["_value"].mean()
    frame = values.rename("value").reset_index().rename(columns={"_period": "period"})
    frame = frame.dropna(subset=["value"]).sort_values("period")
    if frame.empty:
        return None, "No valid values are available for the date analysis."
    return frame, ""


def build_date_analysis(
    dataframe: pd.DataFrame,
    spec: DateAnalysisSpec,
    schema: Sequence[ColumnSchema] = (),
    style: ChartStyle | None = None,
) -> ChartResult:
    """Build the optional time-series line chart."""

    style = style or ChartStyle()
    frame, error = date_analysis_frame(dataframe, spec, schema)
    if frame is None:
        return ChartResult(ok=False, error=error)

    title = spec.title or f"{spec.function.value} by {spec.period.value.lower()}"
    figure = go.Figure(
        go.Scatter(
            x=frame["period"],
            y=frame["value"],
            mode="lines+markers",
            line={"color": style.colorway[0], "width": 2.5},
            marker={"size": 6, "color": style.colorway[0]},
            name=title,
        )
    )
    decorating = ChartSpec(title=title, show_legend=False)
    figure = style_figure(figure, decorating, style)
    figure.update_xaxes(title_text=spec.column)
    figure.update_yaxes(title_text=spec.function.value)
    return ChartResult(
        ok=True,
        figure=figure,
        message=f"Date analysis built from {len(frame):,} periods.",
        rows_used=int(len(frame)),
        data=frame,
    )


# ---------------------------------------------------------------------------
# Configuration serialisation
# ---------------------------------------------------------------------------


def date_analysis_to_dict(spec: DateAnalysisSpec | None) -> dict[str, Any] | None:
    if spec is None:
        return None
    return {
        "column": spec.column,
        "period": spec.period.value,
        "function": spec.function.value,
        "measure": spec.measure,
        "title": spec.title,
    }


def date_analysis_from_dict(data: Any) -> DateAnalysisSpec | None:
    if not isinstance(data, dict) or not data.get("column"):
        return None

    def _enum(enum: Any, value: Any) -> Any:
        try:
            return enum(value)
        except (ValueError, TypeError):
            return list(enum)[0]

    return DateAnalysisSpec(
        column=str(data["column"]),
        period=_enum(DatePeriod, data.get("period")),
        function=_enum(DateFunction, data.get("function")),
        measure=None if data.get("measure") in (None, "") else str(data["measure"]),
        title=str(data.get("title", "") or ""),
    )


def dashboard_to_dict(config: DashboardConfig) -> dict[str, Any]:
    """Serialise a dashboard configuration to JSON-safe primitives."""

    return {
        "schema_version": 1,
        "title": config.title,
        "subtitle": config.subtitle,
        "layout_columns": int(config.layout_columns),
        "filters": _filters_to_dict(config.filters),
        "kpis": [kpi_to_dict(spec) for spec in config.kpis],
        "visuals": [
            {"id": visual.id, "title": visual.title, "chart": chart_spec_to_dict(visual.chart)}
            for visual in config.visuals
        ],
        "date_analysis": date_analysis_to_dict(config.date_analysis),
    }


def dashboard_from_dict(data: Any) -> DashboardConfig:
    """Rebuild a dashboard configuration, raising ``ValueError`` if malformed."""

    if not isinstance(data, dict):
        raise ValueError("The dashboard file must contain a JSON object.")
    raw_kpis = data.get("kpis", [])
    raw_visuals = data.get("visuals", [])
    if not isinstance(raw_kpis, list) or not isinstance(raw_visuals, list):
        raise ValueError("The dashboard file has an invalid KPI or visual list.")
    kpis = tuple(kpi_from_dict(item) for item in raw_kpis if isinstance(item, dict))
    visuals = tuple(
        DashboardVisual(
            id=str(item.get("id", f"visual_{index}")),
            title=str(item.get("title", "")),
            chart=chart_spec_from_dict(item.get("chart")),
        )
        for index, item in enumerate(raw_visuals)
        if isinstance(item, dict)
    )
    try:
        layout = int(data.get("layout_columns", 4))
    except (TypeError, ValueError):
        layout = 4
    return DashboardConfig(
        title=str(data.get("title", "Dashboard") or "Dashboard"),
        subtitle=str(data.get("subtitle", "") or ""),
        kpis=kpis,
        visuals=visuals,
        filters=_filters_from_dict(data.get("filters")),
        date_analysis=date_analysis_from_dict(data.get("date_analysis")),
        layout_columns=max(1, min(4, layout)),
    )


def save_dashboard_json(config: DashboardConfig) -> str:
    return json.dumps(dashboard_to_dict(config), indent=2, ensure_ascii=False)


def load_dashboard_json(text: str) -> DashboardConfig:
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("The dashboard file is not valid JSON.") from exc
    return dashboard_from_dict(data)


# ---------------------------------------------------------------------------
# Default dashboard and computation
# ---------------------------------------------------------------------------


def default_dashboard(
    dataframe: pd.DataFrame, schema: Sequence[ColumnSchema] = ()
) -> DashboardConfig:
    """Build a sensible starter dashboard from detected column types."""

    groups = column_groups(dataframe, schema)
    visuals: list[DashboardVisual] = []
    if groups["categorical"]:
        column = groups["categorical"][0]
        visuals.append(
            DashboardVisual(
                id="visual_category",
                title=f"{column} distribution",
                chart=ChartSpec(
                    chart_type=ChartType.BAR,
                    x=column,
                    aggregation=Aggregation.COUNT,
                    sort_order=SortOrder.VALUE_DESC,
                    limit=10,
                    title=f"{column} distribution",
                ),
            )
        )
    measures = [
        name
        for name in groups["numeric"]
        if name not in {item.name for item in schema if getattr(item, "is_identifier", False)}
    ]
    if measures:
        column = measures[0]
        visuals.append(
            DashboardVisual(
                id="visual_measure",
                title=f"{column} distribution",
                chart=ChartSpec(
                    chart_type=ChartType.HISTOGRAM,
                    x=column,
                    bins=20,
                    title=f"{column} distribution",
                ),
            )
        )
    date_analysis = (
        DateAnalysisSpec(column=groups["datetime"][0], period=DatePeriod.MONTH)
        if groups["datetime"]
        else None
    )
    return DashboardConfig(
        title="Dashboard",
        kpis=suggest_kpis(dataframe, schema),
        visuals=tuple(visuals),
        date_analysis=date_analysis,
        layout_columns=4,
    )


def build_dashboard(
    dataframe: pd.DataFrame,
    config: DashboardConfig,
    schema: Sequence[ColumnSchema] = (),
    style: ChartStyle | None = None,
) -> DashboardResult:
    """Compute every KPI and visual from one filtered snapshot."""

    style = style or ChartStyle()
    filtered, filter_warnings = apply_chart_filters(dataframe, config.filters, schema)
    kpis = tuple(compute_kpi(filtered, spec, schema) for spec in config.kpis)
    visuals = tuple(
        build_chart(filtered, visual.chart, schema, style) for visual in config.visuals
    )
    date_result = (
        build_date_analysis(filtered, config.date_analysis, schema, style)
        if config.date_analysis is not None
        else None
    )

    warnings = list(filter_warnings)
    for visual, result in zip(config.visuals, visuals):
        if not result.ok and result.error:
            warnings.append(f"{visual.title or 'Visual'}: {result.error}")
        warnings.extend(result.warnings)
    if date_result is not None:
        if not date_result.ok and date_result.error:
            warnings.append(f"Date analysis: {date_result.error}")
        warnings.extend(date_result.warnings)

    errors = tuple(kpi.error for kpi in kpis if not kpi.ok and kpi.error)
    return DashboardResult(
        config=config,
        total_rows=int(len(dataframe)),
        filtered_rows=int(len(filtered)),
        kpis=kpis,
        visuals=visuals,
        date_result=date_result,
        warnings=tuple(dict.fromkeys(warnings)),
        errors=errors,
    )


# ---------------------------------------------------------------------------
# HTML export
# ---------------------------------------------------------------------------


def build_dashboard_html(
    result: DashboardResult,
    style: ChartStyle | None = None,
) -> str:
    """Render a static, self-contained-enough HTML snapshot of the dashboard."""

    style = style or ChartStyle()
    config = result.config
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        f"<title>{html.escape(config.title)}</title>",
        "<style>",
        f"body{{font-family:{style.font_family};background:{style.text and '#F3F6FB'};"
        f"color:{style.text};margin:0;padding:32px;}}",
        "h1{margin:0 0 4px;font-size:28px;}h2{margin:28px 0 12px;font-size:19px;}",
        ".subtitle{color:" + style.muted + ";margin:0 0 24px;}",
        ".meta{color:" + style.muted + ";font-size:13px;margin-bottom:20px;}",
        ".kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;}",
        ".kpi{background:#FFFFFF;border:1px solid " + style.grid + ";border-radius:12px;padding:16px;}",
        ".kpi .label{color:" + style.muted + ";font-size:12px;text-transform:uppercase;letter-spacing:.04em;}",
        ".kpi .value{font-size:26px;font-weight:700;margin-top:6px;}",
        ".kpi .error{color:#B42318;font-size:13px;}",
        ".chart{background:#FFFFFF;border:1px solid " + style.grid + ";border-radius:12px;"
        "padding:12px;margin-bottom:16px;}",
        ".warning{color:#8A5A00;font-size:13px;}",
        "</style></head><body>",
        f"<h1>{html.escape(config.title)}</h1>",
    ]
    if config.subtitle:
        parts.append(f'<p class="subtitle">{html.escape(config.subtitle)}</p>')
    parts.append(
        f'<div class="meta">{result.filtered_rows:,} of {result.total_rows:,} rows · '
        f'generated by PyBI Studio</div>'
    )

    if result.kpis:
        parts.append('<div class="kpis">')
        for kpi in result.kpis:
            label = html.escape(kpi.spec.title or "KPI")
            if kpi.ok:
                parts.append(
                    f'<div class="kpi"><div class="label">{label}</div>'
                    f'<div class="value">{html.escape(kpi.formatted)}</div></div>'
                )
            else:
                parts.append(
                    f'<div class="kpi"><div class="label">{label}</div>'
                    f'<div class="error">{html.escape(kpi.error or "Unavailable")}</div></div>'
                )
        parts.append("</div>")

    include_plotly_first = True
    for visual, chart in zip(config.visuals, result.visuals):
        parts.append('<div class="chart">')
        parts.append(f"<h2>{html.escape(visual.title or 'Visual')}</h2>")
        if chart.ok and chart.figure is not None:
            parts.append(
                chart.figure.to_html(
                    include_plotlyjs="cdn" if include_plotly_first else False,
                    full_html=False,
                    config={"displayModeBar": False},
                )
            )
            include_plotly_first = False
        else:
            parts.append(
                f'<p class="warning">{html.escape(chart.error or "No chart available.")}</p>'
            )
        parts.append("</div>")

    if result.date_result is not None:
        parts.append('<div class="chart"><h2>Date analysis</h2>')
        if result.date_result.ok and result.date_result.figure is not None:
            parts.append(
                result.date_result.figure.to_html(
                    include_plotlyjs="cdn" if include_plotly_first else False,
                    full_html=False,
                    config={"displayModeBar": False},
                )
            )
        else:
            parts.append(
                f'<p class="warning">{html.escape(result.date_result.error or "No chart available.")}</p>'
            )
        parts.append("</div>")

    for warning in result.warnings:
        parts.append(f'<p class="warning">⚠ {html.escape(warning)}</p>')
    parts.append("</body></html>")
    return "\n".join(parts)
