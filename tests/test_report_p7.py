"""Tests for Phase P7: the configurable report builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pybi.data.typing import build_schema
from pybi.models.report import (
    TEMPLATES,
    ReportConfig,
    ReportSection,
    SectionKind,
)
from pybi.models.visualization import ChartSpec, ChartType
from pybi.services.report_service import (
    build_report,
    default_chart,
    default_report_config,
    load_report_json,
    report_from_dict,
    report_to_dict,
    save_report_json,
    template_sections,
    text_to_pdf,
)


@pytest.fixture()
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 60
    data = pd.DataFrame(
        {
            "region": rng.choice(["North", "South"], n),
            "units": rng.integers(1, 10, n),
            "price": rng.normal(15, 2, n).round(2),
            "order_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
    data.loc[data.index[:3], "price"] = np.nan
    return data


def test_templates_are_distinct() -> None:
    names = [template.name for template in TEMPLATES]
    assert len(names) == len(set(names))
    assert "Full report" in names
    assert "Blank report" in names


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t.name)
def test_template_sections_are_valid(frame: pd.DataFrame, template) -> None:
    schema = build_schema(frame)
    sections = template_sections(template.name, frame, schema)
    assert len(sections) == len(template.kinds)
    assert all(section.id for section in sections)
    assert [section.kind for section in sections] == list(template.kinds)


def test_visualization_template_gets_a_chart(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    sections = template_sections("Executive summary", frame, schema)
    visualization = [s for s in sections if s.kind is SectionKind.VISUALIZATION]
    assert visualization
    assert visualization[0].chart is not None
    assert visualization[0].chart.chart_type in set(ChartType)


def test_default_chart_is_generic() -> None:
    categorical = pd.DataFrame({"label": ["a", "b", "a"]})
    assert default_chart(categorical, build_schema(categorical)).chart_type is ChartType.BAR
    numeric_only = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
    assert (
        default_chart(numeric_only, build_schema(numeric_only)).chart_type
        is ChartType.HISTOGRAM
    )


def test_full_report_renders_all_formats(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = default_report_config(frame, schema)
    result = build_report(frame, config, schema, generated_at=pd.Timestamp("2024-06-01"))
    assert result.ok, result.error
    assert result.html.startswith("<!DOCTYPE html>")
    assert result.pdf.startswith(b"%PDF-1.4")
    assert result.pdf.rstrip().endswith(b"%%EOF")
    assert result.text.startswith("Data report")
    assert result.chart_count == 1
    assert len(result.rendered_sections) == len(config.sections)


def test_report_without_sections_is_rejected(frame: pd.DataFrame) -> None:
    config = ReportConfig(title="Empty", sections=())
    result = build_report(frame, config)
    assert not result.ok
    assert result.error


def test_disabled_sections_are_skipped(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = ReportConfig(
        title="Disabled",
        sections=(
            ReportSection(
                id="a", kind=SectionKind.OVERVIEW, title="Overview", enabled=True
            ),
            ReportSection(
                id="b", kind=SectionKind.STATISTICS, title="Hidden", enabled=False
            ),
        ),
    )
    result = build_report(frame, config, schema)
    assert result.ok
    assert result.rendered_sections == ("Overview",)


def test_custom_section_text_is_escaped(frame: pd.DataFrame) -> None:
    config = ReportConfig(
        title="Custom",
        sections=(
            ReportSection(
                id="c",
                kind=SectionKind.CUSTOM,
                title="Notes",
                text="<script>alert('x')</script>",
            ),
        ),
    )
    result = build_report(frame, config)
    assert result.ok
    assert "<script>alert" not in result.html
    assert "&lt;script&gt;" in result.html
    assert "alert" in result.text


def test_chart_section_embeds_plotly(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = ReportConfig(
        title="Chart report",
        sections=(
            ReportSection(
                id="v",
                kind=SectionKind.VISUALIZATION,
                title="Units",
                chart=ChartSpec(chart_type=ChartType.BAR, x="region", y="units"),
            ),
        ),
    )
    result = build_report(frame, config, schema)
    assert result.ok
    assert result.chart_count == 1
    assert "plotly" in result.html.lower()


def test_invalid_chart_reports_warning(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = ReportConfig(
        title="Broken chart",
        sections=(
            ReportSection(
                id="v",
                kind=SectionKind.VISUALIZATION,
                title="Nope",
                chart=ChartSpec(chart_type=ChartType.BAR, x="missing_column"),
            ),
        ),
    )
    result = build_report(frame, config, schema)
    assert result.ok
    assert result.chart_count == 0
    assert result.warnings


def test_quality_section_uses_profile(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = ReportConfig(
        title="Quality",
        sections=(
            ReportSection(id="q", kind=SectionKind.QUALITY, title="Quality"),
        ),
    )
    result = build_report(frame, config, schema)
    assert result.ok
    assert "missing" in result.text.lower() or "quality" in result.text.lower()


def test_statistics_section_lists_columns(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = ReportConfig(
        title="Stats",
        sections=(
            ReportSection(id="s", kind=SectionKind.STATISTICS, title="Statistics"),
        ),
    )
    result = build_report(frame, config, schema)
    assert result.ok
    for column in frame.columns:
        assert column in result.text


def test_round_trip_json(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    config = default_report_config(frame, schema)
    restored = load_report_json(save_report_json(config))
    assert restored.title == config.title
    assert len(restored.sections) == len(config.sections)
    assert [s.kind for s in restored.sections] == [s.kind for s in config.sections]
    charts = [
        s.chart.chart_type for s in restored.sections if s.chart is not None
    ]
    assert charts == [
        s.chart.chart_type for s in config.sections if s.chart is not None
    ]


def test_round_trip_preserves_custom_text(frame: pd.DataFrame) -> None:
    config = ReportConfig(
        title="Text",
        sections=(
            ReportSection(
                id="c", kind=SectionKind.CUSTOM, title="Notes", text="Hello world"
            ),
        ),
    )
    restored = report_from_dict(report_to_dict(config))
    assert restored.sections[0].text == "Hello world"


def test_invalid_json_is_rejected() -> None:
    with pytest.raises(ValueError):
        load_report_json("not json")


def test_non_object_json_is_rejected() -> None:
    with pytest.raises(ValueError):
        report_from_dict([1, 2, 3])


def test_text_to_pdf_structure() -> None:
    pdf = text_to_pdf("Title\n\nBody line\n" + "Long line " * 40)
    assert pdf.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf
    assert len(pdf) > 200


def test_empty_text_to_pdf_is_still_valid() -> None:
    pdf = text_to_pdf("")
    assert pdf.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf
