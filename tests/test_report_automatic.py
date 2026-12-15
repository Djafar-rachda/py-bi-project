"""Automatic Report Builder collection and export tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pybi.data.profiling import profile_dataframe
from pybi.data.typing import build_schema
from pybi.models.cleaning import ChangeSummary, OperationRecord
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
from pybi.models.report import SectionKind
from pybi.models.visualization import Aggregation, ChartSpec, ChartStyle, ChartType
from pybi.models.workspace import ChartDocument
from pybi.services.dashboard_service import build_dashboard
from pybi.services.report_service import (
    auto_report_config,
    build_dashboard_report_info,
    build_report,
    chart_spec_signature,
    cleaning_report_context,
    report_data_signature,
)


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(17)
    n = 48
    frame = pd.DataFrame(
        {
            "group_z": rng.choice(["east", "west", "north"], n),
            "measure_a": rng.normal(12, 3, n).round(2),
            "event_time": pd.date_range("2025-01-01", periods=n, freq="D"),
        }
    )
    frame.loc[frame.index[:4], "measure_a"] = np.nan
    frame.loc[len(frame)] = frame.iloc[0].to_dict()
    return frame


def _cleaning_history(frame: pd.DataFrame) -> tuple[OperationRecord, ...]:
    summary = ChangeSummary(
        rows_before=len(frame),
        rows_after=len(frame) - 1,
        columns_before=frame.shape[1],
        columns_after=frame.shape[1],
        missing_before=int(frame.isna().sum().sum()),
        missing_after=int(frame.isna().sum().sum()) - 1,
        duplicates_before=int(frame.duplicated().sum()),
        duplicates_after=0,
        affected_count=5,
        changed_columns=("measure_a",),
    )
    return (
        OperationRecord(
            operation_name="Fill missing values",
            description="Filled missing values in measure_a",
            columns=("measure_a",),
            parameters={"method": "mean"},
            summary=summary,
            timestamp="2025-02-01T10:00:00",
            kind="missing_columns",
        ),
    )


def _workspace_charts() -> tuple[ChartDocument, ...]:
    return (
        ChartDocument(
            id="chart_hidden",
            name="Hidden from dashboard",
            spec=ChartSpec(
                chart_type=ChartType.BAR,
                x="group_z",
                y="measure_a",
                aggregation=Aggregation.MEAN,
                title="Mean by group",
            ),
            include_in_dashboard=False,
        ),
        ChartDocument(
            id="chart_shown",
            name="Shown on dashboard",
            spec=ChartSpec(
                chart_type=ChartType.HISTOGRAM,
                x="measure_a",
                title="Measure distribution",
            ),
            include_in_dashboard=True,
        ),
    )


def _dashboard_info(
    frame: pd.DataFrame,
    schema: tuple,
    workspace_charts: tuple[ChartDocument, ...],
) -> tuple[dict, DashboardConfig]:
    duplicate = DashboardVisual(
        id="custom_duplicate",
        title="Duplicate workspace chart",
        chart=workspace_charts[0].spec,
    )
    unique = DashboardVisual(
        id="custom_unique",
        title="Dashboard only view",
        chart=ChartSpec(
            chart_type=ChartType.BAR,
            x="group_z",
            aggregation=Aggregation.COUNT,
            title="Dashboard only view",
        ),
    )
    config = DashboardConfig(
        title="Operations board",
        subtitle="Latest operating context",
        kpis=(
            KPISpec(
                id="kpi_rows",
                title="Row count",
                function=KPIFunction.COUNT,
                number_format=KPIFormat.NUMBER,
            ),
        ),
        visuals=(duplicate, unique),
        date_analysis=DateAnalysisSpec(
            column="event_time",
            period=DatePeriod.MONTH,
            function=DateFunction.COUNT,
            title="Volume over time",
        ),
    )
    result = build_dashboard(frame, config, schema, ChartStyle())
    info = build_dashboard_report_info(
        result,
        excluded_signatures=tuple(
            chart_spec_signature(chart.spec) for chart in workspace_charts
        ),
    )
    return info, config


def test_auto_config_collects_every_latest_section() -> None:
    frame = _frame()
    schema = build_schema(frame)
    profile = profile_dataframe(frame, schema)
    history = _cleaning_history(frame)
    charts = _workspace_charts()
    dashboard, dashboard_config = _dashboard_info(frame, schema, charts)
    context = cleaning_report_context(frame, frame.iloc[:-1].copy(), history)

    config = auto_report_config(
        dataframe=frame,
        schema=schema,
        profile=profile,
        filename="generic_source.csv",
        source_label="Working dataset (after cleaning)",
        cleaning_history=history,
        cleaning_context=context,
        workspace_charts=charts,
        dashboard=dashboard,
    )

    assert [section.kind for section in config.sections] == [
        SectionKind.OVERVIEW,
        SectionKind.QUALITY,
        SectionKind.CLEANING,
        SectionKind.STATISTICS,
        SectionKind.VISUALIZATION,
        SectionKind.DASHBOARD,
        SectionKind.CUSTOM,
    ]
    visualization = config.sections[4]
    assert [entry.title for entry in visualization.charts] == [
        "Hidden from dashboard",
        "Shown on dashboard",
    ]
    dashboard_section = config.sections[5]
    assert dashboard_section.title == "Operations board"
    assert "Latest operating context" in dashboard_section.text
    assert dashboard_section.context["kpis"][0][0] == "Row count"
    assert len(dashboard_section.charts) == 1
    assert dashboard_section.charts[0].title == "Dashboard only view"

    signature = report_data_signature(
        "source|cleaned",
        workspace_charts=charts,
        dashboard=dashboard_config,
        cleaning_history=history,
    )
    result = build_report(
        frame,
        config,
        schema=schema,
        profile=profile,
        cleaning_history=history,
        filename="generic_source.csv",
        style=ChartStyle(),
    )
    assert result.ok, result.error
    assert result.chart_count == 3
    for expected in (
        "generic_source.csv",
        "group_z",
        "measure_a",
        "event_time",
        "Fill missing values",
        "Before",
        "After",
        "Operations board",
        "Row count",
        "Dashboard only view",
        "Volume over time",
    ):
        assert expected in result.text

    assert signature
    assert "Hidden from dashboard" in result.text
    assert "Shown on dashboard" in result.text
    assert result.pdf.startswith(b"%PDF-1.4")
    assert b"Data report" in result.pdf
    assert b"Generated by PyBI Studio" in result.pdf
    assert b"/Subtype /Image" in result.pdf
    assert b"Page 1" in result.pdf


def test_auto_config_handles_missing_optional_sections() -> None:
    frame = pd.DataFrame({"alpha": [1, 2, 3], "beta": ["x", "y", "x"]})
    schema = build_schema(frame)
    config = auto_report_config(
        dataframe=frame,
        schema=schema,
        profile=profile_dataframe(frame, schema),
        filename="tiny.csv",
    )
    kinds = [section.kind for section in config.sections]
    assert SectionKind.VISUALIZATION not in kinds
    assert SectionKind.DASHBOARD not in kinds
    assert SectionKind.CLEANING in kinds

    result = build_report(frame, config, schema=schema)
    assert result.ok, result.error
    assert (
        "original dataset was used without cleaning" in result.text.lower()
    )


def test_chart_edits_deletions_and_flags_are_reflected_in_new_config() -> None:
    frame = _frame()
    schema = build_schema(frame)
    charts = _workspace_charts()

    first = auto_report_config(
        dataframe=frame, schema=schema, workspace_charts=charts
    )
    assert len(first.sections[4].charts) == 2

    edited = (
        ChartDocument(
            id=charts[0].id,
            name="Renamed chart",
            spec=ChartSpec(
                chart_type=ChartType.SCATTER,
                x="measure_a",
                y="measure_a",
                title="Updated chart",
            ),
            include_in_dashboard=False,
        ),
    )
    second = auto_report_config(
        dataframe=frame, schema=schema, workspace_charts=edited
    )
    assert len(second.sections[4].charts) == 1
    assert second.sections[4].charts[0].title == "Renamed chart"
    assert (
        second.sections[4].charts[0].spec.chart_type is ChartType.SCATTER
    )

    third = auto_report_config(dataframe=frame, schema=schema, workspace_charts=())
    assert SectionKind.VISUALIZATION not in [s.kind for s in third.sections]


def test_signature_tracks_latest_project_state() -> None:
    frame = _frame()
    schema = build_schema(frame)
    charts = _workspace_charts()
    history = _cleaning_history(frame)
    config = DashboardConfig(title="Board")

    base = report_data_signature(
        "source",
        workspace_charts=charts,
        dashboard=config,
        cleaning_history=history,
    )
    renamed = (
        ChartDocument(
            id=charts[0].id,
            name="New name",
            spec=charts[0].spec,
            include_in_dashboard=charts[0].include_in_dashboard,
        ),
        charts[1],
    )
    assert (
        report_data_signature(
            "source",
            workspace_charts=renamed,
            dashboard=config,
            cleaning_history=history,
        )
        != base
    )
    assert (
        report_data_signature(
            "source",
            workspace_charts=charts[:-1],
            dashboard=config,
            cleaning_history=history,
        )
        != base
    )
    assert (
        report_data_signature(
            "source",
            workspace_charts=charts,
            dashboard=config.with_kpis(
                (
                    KPISpec(
                        id="new",
                        title="New KPI",
                        function=KPIFunction.COUNT,
                    ),
                )
            ),
            cleaning_history=history,
        )
        != base
    )
    assert (
        report_data_signature(
            "source",
            workspace_charts=charts,
            dashboard=config,
            cleaning_history=(),
        )
        != base
    )


def test_generic_dataset_report_has_no_hardcoded_columns() -> None:
    frame = pd.DataFrame(
        {
            "sensor_alpha": [3.0, 5.0, 7.0, np.nan],
            "batch_code": ["b7", "b8", "b7", "b9"],
            "observed_at": pd.date_range("2026-03-01", periods=4, freq="D"),
        }
    )
    schema = build_schema(frame)
    config = auto_report_config(
        dataframe=frame,
        schema=schema,
        profile=profile_dataframe(frame, schema),
    )
    result = build_report(frame, config, schema=schema)
    assert result.ok, result.error
    for column in frame.columns:
        assert column in result.text
    assert "Mean" in result.text or "mean" in result.text
