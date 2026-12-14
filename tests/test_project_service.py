"""Project lifecycle, dataset persistence, cleaning replay and isolation tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pybi.data.cleaning import KIND_TRIM, run_operation
from pybi.models.cleaning import ChangeSummary, CleaningOperation, OperationRecord
from pybi.models.visualization import ChartSpec, ChartType
from pybi.models.workspace import ChartDocument
from pybi.services.project_service import ProjectService


CSV = b"name,value\n Alice ,1\n Bob ,2\n Alice ,1\n"


@pytest.fixture()
def service(tmp_path: Path) -> ProjectService:
    return ProjectService(tmp_path / "projects.sqlite3", artifact_root=tmp_path / "artifacts")


def _chart(identifier: str = "c1", title: str = "Chart") -> ChartDocument:
    return ChartDocument(
        id=identifier,
        name=title,
        spec=ChartSpec(chart_type=ChartType.BAR, x="name", y="value"),
    )


def _record(parameters: dict, summary: ChangeSummary | None = None) -> OperationRecord:
    result = run_operation(
        pd.DataFrame({"name": [" Alice ", " Bob "], "value": [1, 2]}),
        CleaningOperation(kind=KIND_TRIM, params=parameters),
    )
    assert result.ok and result.summary is not None
    return _raw_record(parameters, summary=summary or result.summary)


def _raw_record(parameters: dict, summary: ChangeSummary | None = None) -> OperationRecord:
    return OperationRecord(
        operation_name="Trim whitespace",
        description="Trim text",
        columns=("name",),
        parameters=parameters,
        summary=summary
        or ChangeSummary(
            rows_before=2,
            rows_after=2,
            columns_before=2,
            columns_after=2,
            missing_before=0,
            missing_after=0,
            duplicates_before=0,
            duplicates_after=0,
            affected_count=0,
            changed_columns=("name",),
        ),
        timestamp="2026-01-01T00:00:00",
        kind=KIND_TRIM,
    )


def test_create_search_rename_and_recent(service: ProjectService) -> None:
    first = service.create_project("Sales study", "Quarterly")
    second = service.create_project("Education report", "Schools")
    service.mark_opened(first.id, "Data Explorer")

    assert [p.id for p in service.list_projects()] == [first.id, second.id]
    assert [p.id for p in service.list_projects("sales")] == [first.id]
    assert [p.id for p in service.list_projects("SCHOOLS")] == [second.id]
    assert service.recent_projects(1)[0].id == first.id

    renamed = service.rename_project(second.id, "Education review")
    assert renamed is not None and renamed.name == "Education review"
    changed = service.update_description(first.id, "Updated")
    assert changed is not None and changed.description == "Updated"

    service.set_last_page(first.id, "Dashboard & KPIs")
    assert service.get_project(first.id).last_page == "Dashboard & KPIs"


def test_save_and_load_dataset_with_checksum(service: ProjectService) -> None:
    project = service.create_project("Data")
    artifact = service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    assert artifact.kind == "dataset"
    assert artifact.size_bytes == len(CSV)

    content, error = service.load_dataset_bytes(project.id)
    assert error is None
    assert content == CSV
    assert service.get_project(project.id).dataset_filename == "people.csv"


def test_replacing_dataset_removes_old_artifact(service: ProjectService) -> None:
    project = service.create_project("Data")
    first = service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    old_path = service.resolve_artifact_path(first)
    second = service.save_dataset_bytes(project.id, b"x\n1\n", "other.txt", "fp-2")
    assert service.load_dataset_bytes(project.id)[0] == b"x\n1\n"
    assert not old_path.exists()
    assert [item.id for item in service.artifacts.list(project.id, kind="dataset")] == [second.id]


def test_restore_original_and_cleaned_dataset(service: ProjectService) -> None:
    project = service.create_project("Data")
    service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")

    original = service.restore_dataset(project.id)
    assert original.ok
    assert original.recovery_state == "original"
    assert original.working_dataframe is not None
    assert original.working_dataframe.loc[0, "name"] == " Alice "

    service.save_cleaning_history(project.id, (_record({"columns": ["name"]}),))
    cleaned = service.restore_dataset(project.id)
    assert cleaned.ok
    assert cleaned.recovery_state == "cleaned"
    assert cleaned.working_dataframe.loc[0, "name"] == "Alice"
    assert cleaned.cleaning is not None and cleaned.cleaning.completed == 1


def test_failed_cleaning_replay_is_explicit_and_never_claims_clean_data(
    service: ProjectService,
) -> None:
    project = service.create_project("Data")
    service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    bad = _raw_record({"columns": ["missing_column"]})
    service.save_cleaning_history(project.id, (bad,))

    restored = service.restore_dataset(project.id)

    assert restored.ok is False
    assert restored.recovery_state == "cleaning_replay_failed"
    assert restored.working_dataframe is None
    assert restored.dataset is not None  # the original remains preserved
    assert "could not be replayed" in (restored.error or "")


def test_invalid_cleaning_history_is_explicit(service: ProjectService) -> None:
    project = service.create_project("Data")
    service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    service.state.set(project.id, "cleaning_history", {"version": 99, "records": []})
    restored = service.restore_dataset(project.id)
    assert restored.ok is False
    assert restored.recovery_state == "cleaning_history_invalid"
    assert restored.working_dataframe is None
    assert restored.dataset is not None


def test_corrupt_cleaning_history_json_is_explicit(service: ProjectService) -> None:
    from pybi.persistence.database import connect

    project = service.create_project("Data")
    service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    service.state.set(project.id, "cleaning_history", {"version": 1, "records": []})
    with connect(service.db_path) as connection:
        connection.execute(
            "UPDATE project_state SET payload_json = ? WHERE project_id = ? AND state_key = ?",
            ("{not valid json", project.id, "cleaning_history"),
        )
    restored = service.restore_dataset(project.id)
    assert restored.ok is False
    assert restored.recovery_state == "cleaning_history_invalid"
    assert restored.working_dataframe is None
    assert "corrupt" in (restored.error or "").lower()


def test_missing_dataset_and_corrupt_dataset_are_distinct(service: ProjectService) -> None:
    project = service.create_project("Data")
    missing = service.restore_dataset(project.id)
    assert missing.recovery_state == "missing_dataset"
    assert missing.working_dataframe is None

    artifact = service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    path = service.resolve_artifact_path(artifact)
    path.write_bytes(b"tampered")
    corrupt = service.restore_dataset(project.id)
    assert corrupt.recovery_state == "corrupt_dataset"
    assert corrupt.working_dataframe is None


def test_projects_are_isolated(service: ProjectService) -> None:
    one = service.create_project("One")
    two = service.create_project("Two")
    service.save_dataset_bytes(one.id, CSV, "one.csv", "fp-one")
    service.save_dataset_bytes(two.id, b"a,b\n9,8\n", "two.csv", "fp-two")
    service.save_charts(one.id, (_chart("one-chart"),))
    service.save_charts(two.id, (_chart("two-chart", "Other"),))
    service.autosave(one.id, configs={"explorer_config": {"search": "one"}})
    service.autosave(two.id, configs={"explorer_config": {"search": "two"}})

    assert service.load_dataset_bytes(one.id)[0] == CSV
    assert service.load_dataset_bytes(two.id)[0] == b"a,b\n9,8\n"
    assert [c.id for c in service.load_charts(one.id)] == ["one-chart"]
    assert [c.id for c in service.load_charts(two.id)] == ["two-chart"]
    assert service.load_config(one.id, "explorer_config") == {"search": "one"}
    assert service.load_config(two.id, "explorer_config") == {"search": "two"}

    assert service.delete_project(one.id)
    assert service.get_project(two.id) is not None
    assert service.load_dataset_bytes(two.id)[0] == b"a,b\n9,8\n"


def test_duplicate_project_copies_charts_state_and_dataset(service: ProjectService) -> None:
    source = service.create_project("Source", "Description")
    service.save_dataset_bytes(source.id, CSV, "people.csv", "fp-1")
    service.save_charts(source.id, (_chart("source-chart"),))
    service.autosave(source.id, configs={"report_config": {"title": "Report"}})

    duplicate = service.duplicate_project(source.id, new_name="Copy")
    assert duplicate is not None
    assert duplicate.id != source.id
    assert duplicate.name == "Copy"
    assert service.load_dataset_bytes(duplicate.id)[0] == CSV
    copied = service.load_charts(duplicate.id)
    assert len(copied) == 1
    assert copied[0].id != "source-chart"
    assert copied[0].name == "Chart"
    assert copied[0].spec == service.load_charts(source.id)[0].spec
    assert service.load_config(duplicate.id, "report_config") == {"title": "Report"}
    assert service.load_snapshot(duplicate.id).recovery_state == "ok"


def test_delete_project_removes_files_and_is_safe_to_repeat(service: ProjectService) -> None:
    project = service.create_project("Delete me")
    service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    directory = service.project_storage_dir(project.id)
    assert directory.exists()
    assert service.delete_project(project.id)
    assert not directory.exists()
    assert service.get_project(project.id) is None
    assert service.delete_project(project.id) is False


def test_autosave_fingerprint_and_dirty_tracking(service: ProjectService) -> None:
    from pybi.services.project_service import DirtyTracker

    project = service.create_project("Dirty")
    service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    service.save_charts(project.id, (_chart("dirty-chart"),))
    saved = service.state_fingerprint(project.id)

    tracker = DirtyTracker()
    tracker.attach(project.id, saved)
    assert tracker.dirty is False

    candidate = service.state_fingerprint(
        project.id, configs={"explorer_config": {"search": "pending"}}
    )
    assert tracker.observe(candidate) is True
    assert tracker.dirty is True

    service.autosave(project.id, configs={"explorer_config": {"search": "pending"}})
    tracker.mark_saved(service.state_fingerprint(project.id))
    assert tracker.dirty is False
    assert tracker.saved_fingerprint == service.state_fingerprint(project.id)

    changed_chart = _chart("dirty-chart", "Renamed")
    assert service.state_fingerprint(project.id, charts=(changed_chart,)) != saved
    assert tracker.observe(service.state_fingerprint(project.id, charts=(changed_chart,)))


def test_autosave_does_not_rewrite_dataset_bytes(service: ProjectService) -> None:
    project = service.create_project("Data")
    artifact = service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    path = service.resolve_artifact_path(artifact)
    before = path.stat().st_mtime_ns

    service.autosave(project.id, configs={"report_config": {"title": "Report"}})

    assert path.stat().st_mtime_ns == before
    assert service.load_dataset_bytes(project.id)[0] == CSV
