"""Models for the P6 dashboard and KPI workspace.

Dashboards are pure configuration plus computed results. The configuration is
JSON-serialisable so it can be saved, loaded and exported without pickling
Plotly figures. Computed KPI values are dataclasses too, which keeps the
service testable outside Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pybi.models.visualization import ChartFilters, ChartResult, ChartSpec


class KPIFunction(str, Enum):
    """Supported KPI aggregations."""

    COUNT = "Count"
    SUM = "Sum"
    MEAN = "Mean"
    MEDIAN = "Median"
    MIN = "Minimum"
    MAX = "Maximum"
    DISTINCT = "Distinct count"
    STD = "Standard deviation"

    def __str__(self) -> str:  # pragma: no cover
        return self.value

    @property
    def needs_numeric(self) -> bool:
        return self in {
            KPIFunction.SUM,
            KPIFunction.MEAN,
            KPIFunction.MEDIAN,
            KPIFunction.MIN,
            KPIFunction.MAX,
            KPIFunction.STD,
        }


class KPIFormat(str, Enum):
    """Display formatting for a KPI value."""

    NUMBER = "Number"
    DECIMAL = "Decimal"
    PERCENT = "Percent"
    CURRENCY = "Currency"

    def __str__(self) -> str:  # pragma: no cover
        return self.value


class DatePeriod(str, Enum):
    """Calendar bucket used by the date analysis visual."""

    DAY = "Day"
    WEEK = "Week"
    MONTH = "Month"
    YEAR = "Year"

    def __str__(self) -> str:  # pragma: no cover
        return self.value


class DateFunction(str, Enum):
    """Measure shown over time."""

    COUNT = "Count"
    SUM = "Sum"
    MEAN = "Mean"

    def __str__(self) -> str:  # pragma: no cover
        return self.value


@dataclass(frozen=True)
class KPISpec:
    """One user-configured KPI card."""

    id: str
    title: str
    column: str | None = None
    function: KPIFunction = KPIFunction.COUNT
    number_format: KPIFormat = KPIFormat.NUMBER
    decimals: int = 0
    prefix: str = ""
    suffix: str = ""


@dataclass(frozen=True)
class DateAnalysisSpec:
    """Configuration of the optional time-series panel."""

    column: str
    period: DatePeriod = DatePeriod.MONTH
    function: DateFunction = DateFunction.COUNT
    measure: str | None = None
    title: str = ""


@dataclass(frozen=True)
class DashboardVisual:
    """One chart placed on the dashboard."""

    id: str
    title: str
    chart: ChartSpec


@dataclass(frozen=True)
class DashboardConfig:
    """A complete, saveable dashboard configuration."""

    title: str = "Dashboard"
    subtitle: str = ""
    kpis: tuple[KPISpec, ...] = ()
    visuals: tuple[DashboardVisual, ...] = ()
    filters: ChartFilters = field(default_factory=ChartFilters)
    date_analysis: DateAnalysisSpec | None = None
    layout_columns: int = 4

    def with_kpis(self, kpis: tuple[KPISpec, ...]) -> "DashboardConfig":
        return DashboardConfig(
            title=self.title,
            subtitle=self.subtitle,
            kpis=kpis,
            visuals=self.visuals,
            filters=self.filters,
            date_analysis=self.date_analysis,
            layout_columns=self.layout_columns,
        )

    def with_visuals(self, visuals: tuple[DashboardVisual, ...]) -> "DashboardConfig":
        return DashboardConfig(
            title=self.title,
            subtitle=self.subtitle,
            kpis=self.kpis,
            visuals=visuals,
            filters=self.filters,
            date_analysis=self.date_analysis,
            layout_columns=self.layout_columns,
        )


@dataclass(frozen=True)
class KPIResult:
    """Computed value and display string for one KPI."""

    ok: bool
    spec: KPISpec
    value: float | int | None = None
    formatted: str = "—"
    error: str = ""
    rows_used: int = 0


@dataclass(frozen=True)
class DashboardResult:
    """Everything the dashboard page needs to render one consistent snapshot."""

    config: DashboardConfig
    total_rows: int
    filtered_rows: int
    kpis: tuple[KPIResult, ...] = ()
    visuals: tuple[ChartResult, ...] = ()
    date_result: ChartResult | None = None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def has_content(self) -> bool:
        return bool(self.kpis or self.visuals or self.date_result)


def kpi_to_dict(spec: KPISpec) -> dict[str, Any]:
    return {
        "id": spec.id,
        "title": spec.title,
        "column": spec.column,
        "function": spec.function.value,
        "number_format": spec.number_format.value,
        "decimals": int(spec.decimals),
        "prefix": spec.prefix,
        "suffix": spec.suffix,
    }


def kpi_from_dict(data: dict[str, Any]) -> KPISpec:
    def _enum(enum: Any, value: Any) -> Any:
        try:
            return enum(value)
        except (ValueError, TypeError):
            return list(enum)[0]

    return KPISpec(
        id=str(data.get("id", "kpi")),
        title=str(data.get("title", "")),
        column=None if data.get("column") in (None, "") else str(data["column"]),
        function=_enum(KPIFunction, data.get("function")),
        number_format=_enum(KPIFormat, data.get("number_format")),
        decimals=int(data.get("decimals", 0) or 0),
        prefix=str(data.get("prefix", "") or ""),
        suffix=str(data.get("suffix", "") or ""),
    )
