"""Headless UI coverage for the automatic Report Builder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pybi.models.dashboard import DashboardVisual, KPIFunction, KPISpec
from pybi.models.report import SectionKind
from pybi.models.visualization import Aggregation, ChartSpec, ChartType
from pybi.services import workspace_service as ws

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
IMPORT_PAGE = "Data Import & Profiling"
REPORT_PAGE = "Report Builder"


def _dataset() -> bytes:
    rng = np.random.default_rng(23)
    n = 40
    frame = pd.DataFrame(
        {
            "group": rng.choice(["a", "b", "c"], n),
            "score": rng.normal(50, 7, n).round(2),
            "seen_at": pd.date_range("2025-04-01", periods=n, freq="D"),
        }
    )
    frame.loc[frame.index[:3], "score"] = np.nan
    return frame.to_csv(index=False).encode("utf-8")


def _app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=180)
    app.run()
    [r for r in app.radio if r.label == "Navigation"][0].set_value(IMPORT_PAGE).run()
    app.get("file_uploader")[0].upload("report.csv", _dataset(), "text/csv").run()
    [b for b in app.button if b.key == "load_dataset_button"][0].click().run()
    return app


def _go(app: AppTest, page: str) -> None:
    [r for r in app.radio if r.label == "Navigation"][0].set_value(page).run()


def _button(app: AppTest, key: str):
    return [button for button in app.button if button.key == key][0]


def _sections(app: AppTest):
    return tuple(app.session_state.get("report_sections", ()))


def test_report_auto_generates_and_has_no_load_controls() -> None:
    app = _app()
    _go(app, "Data Visualization")  # Seeds a workspace chart.
    _go(app, REPORT_PAGE)

    assert not app.exception
    download_keys = {button.key for button in app.get("download_button")}
    assert {"report_download_html", "report_download_pdf"} <= download_keys
    upload_keys = {widget.key for widget in app.get("file_uploader")}
    button_keys = {button.key for button in app.button}
    assert "report_upload_json" not in upload_keys
    assert "report_load_button" not in button_keys
    assert "report_download_json" not in download_keys
    assert "report_apply_template" not in button_keys
    assert "report_add_section" not in button_keys

    sections = _sections(app)
    assert [section.kind for section in sections] == [
        SectionKind.OVERVIEW,
        SectionKind.QUALITY,
        SectionKind.CLEANING,
        SectionKind.STATISTICS,
        SectionKind.VISUALIZATION,
        SectionKind.CUSTOM,
    ]
    result = app.session_state["report_result"]
    assert result.ok
    assert result.chart_count >= 1
    assert len(result.rendered_sections) == len(sections)


def test_edits_only_change_generated_report_and_export() -> None:
    app = _app()
    _go(app, "Data Visualization")
    _go(app, REPORT_PAGE)

    dataset_before = app.session_state["dataset"]
    charts_before = app.session_state[ws.CHARTS_KEY]
    _button(app, "report_add_note").click().run()
    assert not app.exception
    sections = _sections(app)
    note_section = sections[-1]
    assert note_section.kind is SectionKind.CUSTOM
    note_text = [
        widget
        for widget in app.text_area
        if widget.key == f"report_section_text::{note_section.id}"
    ][0]
    note_text.set_value("Reviewed by analyst.").run()

    [w for w in app.text_input if w.key == "report_title_input"][0].set_value(
        "Final narrative"
    ).run()
    [w for w in app.text_input if w.key == "report_subtitle_input"][0].set_value(
        "Edited subtitle"
    ).run()

    overview = next(s for s in _sections(app) if s.kind is SectionKind.OVERVIEW)
    [
        w for w in app.text_input if w.key == f"report_section_title::{overview.id}"
    ][0].set_value("Executive overview").run()
    [
        w for w in app.text_area if w.key == f"report_section_text::{overview.id}"
    ][0].set_value("Scope: all available records.").run()

    before_order = [section.id for section in _sections(app)]
    _button(app, f"report_down::{before_order[0]}").click().run()
    assert [section.id for section in _sections(app)][:2] == before_order[1::-1]

    remove_chart = [
        button
        for button in app.button
        if button.key and button.key.startswith("report_remove_chart::")
    ][0]
    remove_chart.click().run()
    assert not app.exception

    result = app.session_state["report_result"]
    assert result.chart_count == 0
    assert "Final narrative" in result.text
    assert "Edited subtitle" in result.text
    assert "Executive overview" in result.text
    assert "Scope: all available records." in result.text
    assert "Reviewed by analyst." in result.text

    victim = _sections(app)[-1]
    _button(app, f"report_remove::{victim.id}").click().run()
    assert len(_sections(app)) == len(sections) - 1

    assert app.session_state["dataset"] is dataset_before
    assert app.session_state[ws.CHARTS_KEY] == charts_before
    assert not app.exception


def test_workspace_chart_edits_and_deletions_are_reflected_immediately() -> None:
    app = _app()
    first_spec = ChartSpec(
        chart_type=ChartType.BAR,
        x="group",
        y="score",
        aggregation=Aggregation.MEAN,
        title="Mean score by group",
    )
    second_spec = ChartSpec(
        chart_type=ChartType.HISTOGRAM,
        x="score",
        title="Score distribution",
    )
    charts, first = ws.add_chart((), first_spec, name="First chart", include_in_dashboard=False)
    charts, _second = ws.add_chart(charts, second_spec, name="Second chart")
    app.session_state[ws.CHARTS_KEY] = charts
    _go(app, REPORT_PAGE)

    visualization = next(
        section
        for section in _sections(app)
        if section.kind is SectionKind.VISUALIZATION
    )
    assert [entry.title for entry in visualization.charts] == [
        "First chart",
        "Second chart",
    ]

    updated_spec = ChartSpec(
        chart_type=ChartType.SCATTER,
        x="score",
        y="score",
        title="Updated view",
    )
    app.session_state[ws.CHARTS_KEY] = ws.update_chart(
        charts, first.id, name="Renamed chart", spec=updated_spec
    )
    app.run()
    visualization = next(
        section
        for section in _sections(app)
        if section.kind is SectionKind.VISUALIZATION
    )
    assert [entry.title for entry in visualization.charts] == [
        "Renamed chart",
        "Second chart",
    ]
    assert visualization.charts[0].spec.chart_type is ChartType.SCATTER

    app.session_state[ws.CHARTS_KEY] = ws.delete_chart(
        app.session_state[ws.CHARTS_KEY], first.id
    )
    app.run()
    visualization = next(
        section
        for section in _sections(app)
        if section.kind is SectionKind.VISUALIZATION
    )
    assert [entry.title for entry in visualization.charts] == ["Second chart"]
    assert not app.exception


def test_dashboard_state_is_included_once_without_duplicates() -> None:
    app = _app()
    workspace_spec = ChartSpec(
        chart_type=ChartType.BAR,
        x="group",
        y="score",
        aggregation=Aggregation.MEAN,
        title="Workspace view",
    )
    charts, _ = ws.add_chart(
        (), workspace_spec, name="Workspace chart", include_in_dashboard=False
    )
    app.session_state[ws.CHARTS_KEY] = charts
    app.session_state["dashboard_title"] = "Quality board"
    app.session_state["dashboard_subtitle"] = "Current KPI context"
    app.session_state["dashboard_kpis"] = (
        KPISpec(id="count", title="Rows", function=KPIFunction.COUNT),
    )
    app.session_state["dashboard_visuals"] = (
        DashboardVisual(id="duplicate", title="Duplicate", chart=workspace_spec),
        DashboardVisual(
            id="dashboard_only",
            title="Dashboard only",
            chart=ChartSpec(
                chart_type=ChartType.BAR,
                x="group",
                aggregation=Aggregation.COUNT,
                title="Dashboard only",
            ),
        ),
    )
    _go(app, REPORT_PAGE)

    assert not app.exception
    dashboard = next(
        section for section in _sections(app) if section.kind is SectionKind.DASHBOARD
    )
    assert dashboard.title == "Quality board"
    assert "Current KPI context" in dashboard.text
    assert dashboard.context["kpis"][0][0] == "Rows"
    assert [chart.title for chart in dashboard.charts] == ["Dashboard only"]

    result = app.session_state["report_result"]
    assert result.ok
    assert result.chart_count == 2
    assert "Quality board" in result.text
    assert "Rows" in result.text


def test_empty_dashboard_state_is_graceful() -> None:
    app = _app()
    _go(app, REPORT_PAGE)
    assert not app.exception
    assert SectionKind.DASHBOARD not in [section.kind for section in _sections(app)]
    assert app.session_state["report_result"].ok
