"""Tests for the P5 multi-chart workspace and SQLite project persistence.

Coverage:
- chart specification round-trips for every chart type;
- add / update / duplicate / delete / reorder operations are independent;
- the render cache reuses results for unchanged source + theme + spec;
- SQLite projects survive a fresh repository instance (project reopening);
- dashboard inclusion flags and chart import helpers;
- combined HTML export contains every saved chart;
- a headless Streamlit flow creates multiple charts, duplicates, deletes,
  saves a project and restores it by reopening.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pybi.data.typing import build_schema
from pybi.models.visualization import (
    Aggregation,
    ChartFilters,
    ChartResult,
    ChartSpec,
    ChartStyle,
    ChartType,
    MissingPolicy,
    SortOrder,
    chart_filters_from_dict,
    chart_filters_to_dict,
    chart_spec_from_dict,
    chart_spec_to_dict,
)
from pybi.models.workspace import chart_document_from_dict, chart_document_to_dict
from pybi.persistence.projects import ProjectRepository
from pybi.services import workspace_service as ws
from pybi.services.visualization_service import build_chart


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture()
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(21)
    n = 160
    data = pd.DataFrame(
        {
            "region": rng.choice(["North", "South", "East"], n),
            "product": rng.choice(["Widget", "Gadget", "Gizmo"], n),
            "units": rng.integers(1, 40, n),
            "price": rng.normal(30, 5, n).round(2),
            "order_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
    data["revenue"] = data["units"] * data["price"]
    return data


def _spec(chart_type: ChartType = ChartType.BAR, title: str = "Revenue") -> ChartSpec:
    if chart_type is ChartType.SCATTER:
        return ChartSpec(
            chart_type=chart_type,
            x="units",
            y="price",
            aggregation=Aggregation.NONE,
            title=title,
        )
    if chart_type is ChartType.HISTOGRAM:
        return ChartSpec(chart_type=chart_type, x="revenue", title=title)
    if chart_type is ChartType.BOX:
        return ChartSpec(chart_type=chart_type, x="region", y="revenue", title=title)
    if chart_type is ChartType.CORRELATION:
        return ChartSpec(
            chart_type=chart_type,
            columns=("units", "price", "revenue"),
            title=title,
        )
    return ChartSpec(
        chart_type=chart_type,
        x="region",
        y="revenue",
        aggregation=Aggregation.SUM,
        title=title,
        filters=ChartFilters(categorical_filters={"product": ("Widget",)}),
    )


def _seed_workspace() -> tuple[tuple, object, object]:
    first = ws.ChartDocument(id="a", name="First", spec=_spec(ChartType.BAR, "A"))
    second = ws.ChartDocument(id="b", name="Second", spec=_spec(ChartType.LINE, "B"))
    return (first, second), first, second


def _content(chart: object) -> tuple:
    """Compare persisted charts without their database timestamps."""

    return (chart.id, chart.name, chart.spec, chart.include_in_dashboard)


# ---------------------------------------------------------------------------
# Specification serialisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chart_type", list(ChartType))
def test_chart_spec_round_trip_every_type(chart_type: ChartType) -> None:
    spec = _spec(chart_type)
    payload = chart_spec_to_dict(spec)
    restored = chart_spec_from_dict(payload)
    assert restored == spec


def test_filter_serialisation_preserves_bounds() -> None:
    filters = ChartFilters(
        categorical_filters={"region": ("North", "South")},
        numeric_filters={"revenue": (10.0, None)},
        datetime_filters={"order_date": ("2024-01-01", "2024-02-01")},
        missing_columns=("revenue",),
        not_missing_columns=("region",),
    )
    restored = chart_filters_from_dict(chart_filters_to_dict(filters))
    assert restored == filters


def test_filter_serialisation_preserves_non_text_categories() -> None:
    import json

    filters = ChartFilters(
        categorical_filters={"year": (2023, 2024), "flag": (True,)},
    )
    payload = json.loads(json.dumps(chart_filters_to_dict(filters)))
    restored = chart_filters_from_dict(payload)
    assert restored == filters
    assert restored.categorical_filters["year"] == (2023, 2024)
    assert restored.categorical_filters["flag"] == (True,)


def test_chart_document_round_trip() -> None:
    document = ws.ChartDocument(
        id="chart_1",
        name="Revenue by region",
        spec=_spec(),
        include_in_dashboard=False,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-02T00:00:00+00:00",
    )
    restored = chart_document_from_dict(chart_document_to_dict(document))
    assert restored == document


# ---------------------------------------------------------------------------
# Pure workspace operations
# ---------------------------------------------------------------------------


def test_create_multiple_charts_has_no_one_chart_limit() -> None:
    charts, first = ws.add_chart((), _spec(ChartType.BAR), name="Revenue")
    charts, second = ws.add_chart(charts, _spec(ChartType.LINE), name="Trend")
    charts, third = ws.add_chart(charts, _spec(ChartType.PIE), name="Mix")
    assert len(charts) == 3
    assert [chart.id for chart in charts] == [first.id, second.id, third.id]
    assert [chart.name for chart in charts] == ["Revenue", "Trend", "Mix"]


def test_update_only_target_chart_keeps_others_untouched() -> None:
    charts, first, second = _seed_workspace()
    updated = ws.update_chart(
        charts,
        first.id,
        name="Renamed",
        spec=_spec(ChartType.PIE, "Edited"),
        include_in_dashboard=False,
    )
    assert updated[0].name == "Renamed"
    assert updated[0].spec.chart_type is ChartType.PIE
    assert not updated[0].include_in_dashboard
    assert updated[1] == second


def test_duplicate_creates_independent_copy() -> None:
    charts, first, _ = _seed_workspace()
    duplicated, copy = ws.duplicate_chart(charts, first.id)
    assert copy.id not in {chart.id for chart in charts}
    assert copy.spec == first.spec
    assert copy.name.startswith(first.name)
    assert [chart.id for chart in duplicated] == [first.id, copy.id, "b"]

    changed = ws.update_chart(duplicated, copy.id, name="Changed", spec=_spec(ChartType.PIE))
    original = next(chart for chart in changed if chart.id == first.id)
    assert original.name == first.name
    assert original.spec.chart_type is ChartType.BAR


def test_delete_only_target_chart() -> None:
    charts, first, second = _seed_workspace()
    remaining = ws.delete_chart(charts, first.id)
    assert remaining == (second,)
    with pytest.raises(KeyError):
        ws.delete_chart(charts, "does-not-exist")


def test_reorder_and_move_charts() -> None:
    charts, first, second = _seed_workspace()
    moved = ws.move_chart(charts, first.id, 1)
    assert [chart.id for chart in moved] == [second.id, first.id]
    assert ws.move_chart(charts, first.id, -1) == charts
    assert [chart.id for chart in ws.reorder_chart(charts, second.id, 0)] == [
        second.id,
        first.id,
    ]


def test_dashboard_inclusion_filters_charts() -> None:
    charts, first, second = _seed_workspace()
    charts = ws.update_chart(charts, second.id, include_in_dashboard=False)
    included = ws.charts_for_dashboard(charts)
    assert [chart.id for chart in included] == [first.id]


def test_default_chart_spec_is_dataset_independent(frame: pd.DataFrame) -> None:
    spec = ws.default_chart_spec(frame, build_schema(frame))
    assert spec.chart_type is ChartType.BAR
    assert spec.x in frame.columns
    assert spec.aggregation is Aggregation.COUNT
    # Rename every column: the default must follow detected types, not names.
    renamed = frame.rename(
        columns={
            "region": "territory",
            "product": "item",
            "units": "quantity",
            "price": "cost",
            "order_date": "day",
            "revenue": "amount",
        }
    )
    renamed_spec = ws.default_chart_spec(renamed, build_schema(renamed))
    assert renamed_spec.x in renamed.columns
    assert renamed_spec.y in renamed.columns
    assert renamed_spec.x in {"territory", "item", "day"}


def test_default_chart_spec_skips_identifier_columns(frame: pd.DataFrame) -> None:
    with_identifier = frame.copy()
    with_identifier.insert(0, "record_id", [f"ROW-{index:04d}" for index in range(len(frame))])
    schema = build_schema(with_identifier)
    identifiers = {column.name for column in schema if column.is_identifier}
    assert "record_id" in identifiers
    spec = ws.default_chart_spec(with_identifier, schema)
    assert spec.x == "region"
    assert spec.x not in identifiers


def test_render_cache_reuses_unchanged_spec(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    state: dict = {}
    calls = {"count": 0}
    key = ws.chart_cache_key("source-1", "Navy Blue", _spec())

    def builder() -> ChartResult:
        calls["count"] += 1
        return build_chart(frame, _spec(), schema, ChartStyle())

    first = ws.cached_chart_result(state, "chart", key, builder)
    second = ws.cached_chart_result(state, "chart", key, builder)
    assert first is second
    assert calls["count"] == 1

    new_key = ws.chart_cache_key("source-2", "Navy Blue", _spec())
    ws.cached_chart_result(state, "chart", new_key, builder)
    assert calls["count"] == 2


def test_collection_export_contains_every_chart(frame: pd.DataFrame) -> None:
    schema = build_schema(frame)
    charts = (
        ws.ChartDocument(id="a", name="Revenue view", spec=_spec(ChartType.BAR)),
        ws.ChartDocument(id="b", name="Trend view", spec=_spec(ChartType.LINE)),
    )
    results = {
        "a": build_chart(frame, charts[0].spec, schema, ChartStyle()),
        "b": build_chart(frame, charts[1].spec, schema, ChartStyle()),
    }
    payload = ws.build_workspace_html("My project", charts, results)
    assert "My project" in payload
    assert "Revenue view" in payload
    assert "Trend view" in payload
    assert payload.count("<!DOCTYPE html>") == 1


def test_workspace_json_round_trip() -> None:
    charts, _, _ = _seed_workspace()
    text = ws.workspace_to_json(charts, project_name="Saved")
    name, restored = ws.workspace_from_json(text)
    assert name == "Saved"
    assert restored == charts


# ---------------------------------------------------------------------------
# SQLite projects
# ---------------------------------------------------------------------------


def test_project_repository_round_trip_and_reopening(tmp_path: Path) -> None:
    db = tmp_path / "projects.sqlite3"
    repository = ProjectRepository(db)
    project = repository.create_project(
        "Sales study",
        description="Quarterly review",
        dataset_filename="sales.csv",
        dataset_fingerprint="abc123",
    )
    charts, first, second = _seed_workspace()
    repository.replace_charts(project.id, charts)

    # Simulate closing and reopening the application: a brand-new repository
    # instance must read the same project and chart configurations.
    reopened = ProjectRepository(db)
    loaded_project = reopened.get_project(project.id)
    assert loaded_project is not None
    assert loaded_project.name == "Sales study"
    assert loaded_project.dataset_filename == "sales.csv"
    assert loaded_project.dataset_fingerprint == "abc123"
    assert [_content(chart) for chart in reopened.list_charts(project.id)] == [
        _content(chart) for chart in charts
    ]
    assert [chart.name for chart in reopened.list_charts(project.id)] == [
        "First",
        "Second",
    ]


def test_project_chart_updates_are_independent(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects.sqlite3")
    project = repository.create_project("Project")
    charts, first, second = _seed_workspace()
    repository.replace_charts(project.id, charts)

    changed = ws.update_chart(charts, first.id, name="Updated", spec=_spec(ChartType.PIE))
    repository.replace_charts(project.id, changed)
    loaded = repository.list_charts(project.id)
    assert loaded[0].name == "Updated"
    assert loaded[0].spec.chart_type is ChartType.PIE
    assert _content(loaded[1]) == _content(second)


def test_project_delete_chart_and_reorder(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects.sqlite3")
    project = repository.create_project("Project")
    charts, first, second = _seed_workspace()
    repository.replace_charts(project.id, charts)
    assert repository.delete_chart(project.id, first.id)
    assert [chart.id for chart in repository.list_charts(project.id)] == [second.id]

    third = ws.ChartDocument(id="c", name="Third", spec=_spec(ChartType.PIE))
    repository.replace_charts(project.id, (second, third))
    reordered = repository.reorder_charts(project.id, [third.id, second.id])
    assert [chart.id for chart in reordered] == [third.id, second.id]


def test_dashboard_flags_are_persisted(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects.sqlite3")
    project = repository.create_project("Project")
    charts, first, second = _seed_workspace()
    repository.replace_charts(project.id, charts)
    assert repository.set_dashboard_flag(project.id, second.id, False)
    assert [chart.id for chart in repository.dashboard_charts(project.id)] == [first.id]
    reopened = ProjectRepository(tmp_path / "projects.sqlite3")
    assert [chart.id for chart in reopened.dashboard_charts(project.id)] == [first.id]


def test_deleting_project_cascades_charts(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects.sqlite3")
    project = repository.create_project("Project")
    charts, _, _ = _seed_workspace()
    repository.replace_charts(project.id, charts)
    assert repository.delete_project(project.id)
    assert repository.get_project(project.id) is None
    assert repository.list_charts(project.id) == ()


def test_save_and_load_project_state_restores_all_charts(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects.sqlite3")
    charts, first, second = _seed_workspace()
    state: dict = {
        ws.CHARTS_KEY: charts,
        ws.PROJECT_NAME_KEY: "Workspace",
        ws.PROJECT_DIRTY_KEY: True,
    }
    project = ws.save_project_from_state(
        state,
        repository,
        name="Workspace",
        dataset_filename="sales.csv",
        dataset_fingerprint="fingerprint",
    )
    assert state[ws.PROJECT_ID_KEY] == project.id
    assert state[ws.PROJECT_DIRTY_KEY] is False

    # A fresh session has no charts until it reopens the project.
    fresh: dict = {}
    assert ws.get_charts(fresh) == ()
    restored = ws.load_project_into_state(fresh, repository, project.id)
    assert restored is not None
    assert [_content(chart) for chart in ws.get_charts(fresh)] == [
        _content(chart) for chart in charts
    ]
    assert fresh[ws.PROJECT_NAME_KEY] == "Workspace"
    assert fresh[ws.PROJECT_DATASET_FILENAME_KEY] == "sales.csv"
    assert fresh[ws.PROJECT_DIRTY_KEY] is False


def test_project_dataset_metadata_update(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects.sqlite3")
    project = repository.create_project("Project", dataset_filename="old.csv")
    updated = repository.update_project(
        project.id, dataset_filename="new.csv", dataset_fingerprint="new-fp"
    )
    assert updated is not None
    assert updated.dataset_filename == "new.csv"
    assert updated.dataset_fingerprint == "new-fp"
    assert updated.name == "Project"


# ---------------------------------------------------------------------------
# Streamlit integration: multiple charts, save and reopen
# ---------------------------------------------------------------------------


def _dataset() -> bytes:
    rng = np.random.default_rng(9)
    n = 80
    frame = pd.DataFrame(
        {
            "region": rng.choice(["North", "South", "East"], n),
            "product": rng.choice(["Widget", "Gadget"], n),
            "units": rng.integers(1, 30, n),
            "price": rng.normal(20, 4, n).round(2),
            "order_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
    frame["revenue"] = frame["units"] * frame["price"]
    return frame.to_csv(index=False).encode("utf-8")


def _app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=180)
    app.run()
    [r for r in app.radio if r.label == "Navigation"][0].set_value(
        "Data Import & Profiling"
    ).run()
    app.get("file_uploader")[0].upload("workspace.csv", _dataset(), "text/csv").run()
    [button for button in app.button if button.key == "load_dataset_button"][0].click().run()
    [radio for radio in app.radio if radio.label == "Navigation"][0].set_value(
        "Data Visualization"
    ).run()
    return app


def _click_key(app: AppTest, key: str) -> AppTest:
    [button for button in app.button if button.key == key][0].click().run()
    return app


def test_multi_chart_workspace_ui_save_and_reopen(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "ui-projects.sqlite3"
    monkeypatch.setenv("PYBI_PROJECT_DB", str(db_path))
    app = _app()
    assert not app.exception
    assert len(app.session_state[ws.CHARTS_KEY]) == 1
    assert app.get("plotly_chart")

    # Create a second chart: the workspace must accept multiple charts.
    _click_key(app, "viz_create_chart")
    assert not app.exception
    assert len(app.session_state[ws.CHARTS_KEY]) == 2

    # Close the editor, then edit only the first chart and verify the second
    # chart keeps its own configuration.
    cancel = [button for button in app.button if button.key and button.key.endswith("::cancel")]
    assert cancel
    cancel[0].click().run()
    charts = app.session_state[ws.CHARTS_KEY]
    first_id, second_id = charts[0].id, charts[1].id
    second_before = charts[1].name
    _click_key(app, f"viz_edit::{first_id}")
    name_input = [
        widget
        for widget in app.text_input
        if widget.key and widget.key.endswith("::chart_name")
    ][0]
    name_input.set_value("Edited independently").run()
    apply = [button for button in app.button if button.key and button.key.endswith("::apply")]
    apply[0].click().run()
    charts = app.session_state[ws.CHARTS_KEY]
    assert charts[0].name == "Edited independently"
    assert charts[1].id == second_id
    assert charts[1].name == second_before

    # Duplicate the first chart and delete the last one.
    duplicate_key = f"viz_duplicate::{charts[0].id}"
    _click_key(app, duplicate_key)
    assert len(app.session_state[ws.CHARTS_KEY]) == 3

    charts = app.session_state[ws.CHARTS_KEY]
    _click_key(app, f"viz_delete::{charts[-1].id}")
    assert len(app.session_state[ws.CHARTS_KEY]) == 2

    # Save the project to SQLite via the persistence service (UI controls are
    # intentionally not part of the Data Visualization page).
    app.session_state[ws.PROJECT_NAME_KEY] = "Workspace integration"
    repository = ProjectRepository(db_path)
    project = ws.save_project_from_state(
        app.session_state,
        repository,
        name="Workspace integration",
        dataset_filename="workspace.csv",
        dataset_fingerprint="test-fingerprint",
    )
    project_id = project.id
    assert project_id
    saved = repository.list_charts(project_id)
    assert len(saved) == 2
    assert repository.get_project(project_id).name == "Workspace integration"

    # Add an unsaved chart, then reopen the project: restoration must replace
    # the workspace with exactly the persisted charts.
    _click_key(app, "viz_create_chart")
    assert len(app.session_state[ws.CHARTS_KEY]) == 3
    cancel = [button for button in app.button if button.key and button.key.endswith("::cancel")]
    cancel[0].click().run()

    ws.load_project_into_state(app.session_state, repository, project_id)
    app.run()
    assert not app.exception
    assert len(app.session_state[ws.CHARTS_KEY]) == 2
    assert app.session_state[ws.PROJECT_ID_KEY] == project_id
    assert app.session_state[ws.PROJECT_DIRTY_KEY] is False
    assert [chart.name for chart in app.session_state[ws.CHARTS_KEY]] == [
        chart.name for chart in saved
    ]



def test_recommended_charts_apply_is_idempotent_and_selection_aware(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("PYBI_PROJECT_DB", str(tmp_path / "viz-reco.sqlite3"))
    app = _app()
    assert not app.exception
    base_count = len(app.session_state[ws.CHARTS_KEY])

    # Select two recommendations.
    rec_keys = [w.key for w in app.get("checkbox") if w.key and w.key.startswith("viz_rec_")]
    assert len(rec_keys) >= 2
    first, second = rec_keys[0], rec_keys[1]
    app.checkbox(key=first).check().run()
    app.checkbox(key=second).check().run()
    _click_key(app, "viz_add_recommended")
    assert not app.exception
    assert len(app.session_state[ws.CHARTS_KEY]) == base_count + 2

    # Repeated click with same selection must not duplicate charts.
    _click_key(app, "viz_add_recommended")
    assert not app.exception
    assert len(app.session_state[ws.CHARTS_KEY]) == base_count + 2
    assert any(
        "already been added to your workspace" in str(item.value)
        for item in app.info
    )

    # Rapid repeated submissions (queued clicks) must also not duplicate.
    button = [b for b in app.button if b.key == "viz_add_recommended"][0]
    button.click()
    button.click()
    app.run()
    assert not app.exception
    assert len(app.session_state[ws.CHARTS_KEY]) == base_count + 2

    # Changing selection allows adding new charts.
    app.checkbox(key=second).uncheck().run()
    _click_key(app, "viz_add_recommended")
    assert not app.exception
    assert len(app.session_state[ws.CHARTS_KEY]) == base_count + 3


def test_dashboard_includes_workspace_charts_automatically(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("PYBI_PROJECT_DB", str(tmp_path / "dashboard-auto.sqlite3"))
    app = _app()
    charts = app.session_state[ws.CHARTS_KEY]
    chart_id = charts[0].id
    assert charts[0].include_in_dashboard is True

    def navigate(page: str) -> None:
        [radio for radio in app.radio if radio.label == "Navigation"][0].set_value(
            page
        ).run()

    navigate("Dashboard & KPIs")
    assert not app.exception
    assert app.get("plotly_chart")
    # Workspace charts are read live, not copied into dashboard custom state.
    assert app.session_state["dashboard_visuals"] == ()

    # An edit in Data Visualization is reflected on the dashboard.
    navigate("Data Visualization")
    renamed = ws.update_chart(
        app.session_state[ws.CHARTS_KEY], chart_id, name="Renamed for dashboard"
    )
    app.session_state[ws.CHARTS_KEY] = renamed
    navigate("Dashboard & KPIs")
    assert not app.exception
    assert any("Renamed for dashboard" in str(item.value) for item in app.markdown)

    # Excluding a chart keeps it in the workspace but removes it from Dashboard.
    navigate("Data Visualization")
    app.checkbox(key=f"viz_dashboard_include::{chart_id}").set_value(False).run()
    assert not app.exception
    assert not next(
        chart for chart in app.session_state[ws.CHARTS_KEY] if chart.id == chart_id
    ).include_in_dashboard
    navigate("Dashboard & KPIs")
    assert not app.exception
    assert not app.get("plotly_chart")

    # Deleting the chart also removes it from the dashboard automatically.
    navigate("Data Visualization")
    _click_key(app, f"viz_delete::{chart_id}")
    navigate("Dashboard & KPIs")
    assert not app.exception
    assert not app.get("plotly_chart")
