"""Models for the P7 configurable report builder.

A report is a title block plus an ordered list of sections. Sections are
declarative so the same configuration can be saved as JSON, rendered to HTML,
and flattened to a printable PDF without storing Streamlit objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pybi.models.visualization import ChartSpec


class SectionKind(str, Enum):
    """Built-in report section types."""

    OVERVIEW = "Dataset overview"
    QUALITY = "Data quality"
    CLEANING = "Cleaning summary"
    STATISTICS = "Descriptive statistics"
    VISUALIZATION = "Visualization"
    DASHBOARD = "Dashboard"
    CUSTOM = "Custom text"

    def __str__(self) -> str:  # pragma: no cover
        return self.value


@dataclass(frozen=True)
class ReportChart:
    """One chart embedded in a generated report.

    ``source`` records where the chart came from so the report can avoid
    duplicating workspace charts inside the Dashboard section. ``id`` is a
    stable report-side identifier; it is not a workspace or dashboard id.
    """

    id: str
    title: str
    spec: ChartSpec
    source: str = "workspace"


@dataclass(frozen=True)
class ReportSection:
    """One ordered report section."""

    id: str
    kind: SectionKind
    title: str = ""
    enabled: bool = True
    text: str = ""
    chart: ChartSpec | None = None
    charts: tuple[ReportChart, ...] = ()
    context: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReportConfig:
    """A complete saveable report configuration."""

    title: str = "Report"
    subtitle: str = ""
    author: str = ""
    sections: tuple[ReportSection, ...] = ()
    template: str = "Full report"


@dataclass(frozen=True)
class ReportResult:
    """Rendered report artefacts."""

    ok: bool
    html: str = ""
    text: str = ""
    pdf: bytes = b""
    error: str = ""
    warnings: tuple[str, ...] = ()
    rendered_sections: tuple[str, ...] = ()
    chart_count: int = 0


@dataclass(frozen=True)
class TemplateInfo:
    """A named report template and the section kinds it creates."""

    name: str
    description: str
    kinds: tuple[SectionKind, ...]


TEMPLATES: tuple[TemplateInfo, ...] = (
    TemplateInfo(
        "Full report",
        "Overview, quality, cleaning, statistics, a visualization and custom notes.",
        (
            SectionKind.OVERVIEW,
            SectionKind.QUALITY,
            SectionKind.CLEANING,
            SectionKind.STATISTICS,
            SectionKind.VISUALIZATION,
            SectionKind.CUSTOM,
        ),
    ),
    TemplateInfo(
        "Executive summary",
        "Overview, key statistics and one visualization.",
        (SectionKind.OVERVIEW, SectionKind.STATISTICS, SectionKind.VISUALIZATION),
    ),
    TemplateInfo(
        "Data quality report",
        "Overview, quality warnings and the cleaning log.",
        (SectionKind.OVERVIEW, SectionKind.QUALITY, SectionKind.CLEANING),
    ),
    TemplateInfo(
        "Blank report",
        "Start from a single custom section.",
        (SectionKind.CUSTOM,),
    ),
)


def section_kind_from_value(value: Any) -> SectionKind:
    try:
        return SectionKind(value)
    except (ValueError, TypeError):
        return SectionKind.CUSTOM
