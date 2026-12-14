"""Schema creation, migration and database-integrity tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from pybi.models.workspace import ChartDocument
from pybi.models.visualization import ChartSpec, ChartType
from pybi.persistence.database import SCHEMA_VERSION, connect, initialize_database
from pybi.persistence.projects import ProjectRepository


def _create_v1_database(path: Path, *, set_version: bool = False) -> None:
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            dataset_filename TEXT NOT NULL DEFAULT '',
            dataset_fingerprint TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE project_charts (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            position INTEGER NOT NULL,
            spec_json TEXT NOT NULL,
            include_in_dashboard INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "INSERT INTO projects VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("old", "Old project", "Legacy", "sales.csv", "fp-old", "2020-01-01", "2020-01-02"),
    )
    connection.execute(
        "INSERT INTO project_charts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("chart-old", "old", "Legacy chart", 0, '{"chart_type": "Bar"}', 1, "2020-01-01", "2020-01-02"),
    )
    if set_version:
        connection.execute("PRAGMA user_version = 1")
    connection.commit()
    connection.close()


def _table_names(path: Path) -> set[str]:
    with sqlite3.connect(path) as connection:
        return {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }


def test_fresh_database_creates_schema_v2(tmp_path: Path) -> None:
    db = tmp_path / "projects.sqlite3"
    backup = initialize_database(db)
    assert backup is None
    with sqlite3.connect(db) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert {
        "projects",
        "project_charts",
        "project_state",
        "project_artifacts",
        "app_settings",
    } <= _table_names(db)
    with sqlite3.connect(db) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(projects)")}
    assert {"last_opened_at", "last_page", "schema_note"} <= columns


@pytest.mark.parametrize("set_version", [False, True])
def test_v1_database_migrates_preserves_data_and_backs_up(
    tmp_path: Path, set_version: bool
) -> None:
    db = tmp_path / "legacy.sqlite3"
    _create_v1_database(db, set_version=set_version)

    backup = initialize_database(db)

    assert backup is not None and backup.exists()
    with sqlite3.connect(db) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert {"project_state", "project_artifacts", "app_settings"} <= _table_names(db)
    with sqlite3.connect(db) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(projects)")}
    assert {"last_opened_at", "last_page", "schema_note"} <= columns

    repository = ProjectRepository(db)
    project = repository.get_project("old")
    assert project is not None
    assert project.name == "Old project"
    assert project.dataset_fingerprint == "fp-old"
    assert [chart.id for chart in repository.list_charts("old")] == ["chart-old"]


def test_migration_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "legacy.sqlite3"
    _create_v1_database(db)
    first = initialize_database(db)
    second = initialize_database(db)
    assert first is not None
    assert second is None
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 1


def test_newer_schema_is_rejected(tmp_path: Path) -> None:
    db = tmp_path / "future.sqlite3"
    initialize_database(db)
    with sqlite3.connect(db) as connection:
        connection.execute("PRAGMA user_version = 99")
        connection.commit()
    with pytest.raises(RuntimeError, match="newer"):
        initialize_database(db)


def test_state_and_artifacts_cascade_with_project(tmp_path: Path) -> None:
    from pybi.persistence.project_state import ArtifactRepository, ProjectStateRepository

    db = tmp_path / "projects.sqlite3"
    repository = ProjectRepository(db)
    project = repository.create_project("Cascade")
    state = ProjectStateRepository(db)
    artifacts = ArtifactRepository(db)
    state.set(project.id, "explorer_config", {"search": "x"})
    artifacts.upsert(
        project.id,
        kind="dataset",
        name="data.csv",
        relative_path=f"{project.id}/data/original.csv",
        size_bytes=3,
        checksum_sha256="abc",
    )
    assert repository.delete_project(project.id)
    with connect(db) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM project_state WHERE project_id = ?", (project.id,)
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM project_artifacts WHERE project_id = ?", (project.id,)
        ).fetchone()[0] == 0


def test_chart_api_survives_repository_reopen_after_migration(tmp_path: Path) -> None:
    db = tmp_path / "legacy.sqlite3"
    _create_v1_database(db)
    repository = ProjectRepository(db)
    chart = ChartDocument(
        id="new-chart",
        name="New chart",
        spec=ChartSpec(chart_type=ChartType.PIE, x="region"),
    )
    repository.replace_charts("old", (chart,))
    reopened = ProjectRepository(db)
    loaded = reopened.list_charts("old")
    assert [item.id for item in loaded] == ["new-chart"]
    assert loaded[0].spec.chart_type is ChartType.PIE
