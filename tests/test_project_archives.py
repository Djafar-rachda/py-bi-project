"""Safe ZIP export/import tests for complete projects."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

import pybi.persistence.archives as archives
from pybi.models.visualization import ChartSpec, ChartType
from pybi.models.workspace import ChartDocument
from pybi.persistence.archives import (
    ProjectArchiveError,
    export_project_archive,
    import_project_archive,
)
from pybi.services.project_service import ProjectService

CSV = b"name,value\nAlice,1\nBob,2\n"


@pytest.fixture()
def service(tmp_path: Path) -> ProjectService:
    return ProjectService(tmp_path / "projects.sqlite3", artifact_root=tmp_path / "artifacts")


def _chart(identifier: str = "chart-source") -> ChartDocument:
    return ChartDocument(
        id=identifier,
        name="Revenue",
        spec=ChartSpec(chart_type=ChartType.BAR, x="name", y="value"),
    )


def _populate(service: ProjectService) -> tuple[str, str]:
    project = service.create_project("Quarterly", "Archive me")
    service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    service.save_charts(project.id, (_chart(),))
    service.autosave(
        project.id,
        configs={
            "dashboard_config": {"layout": ["chart-source"], "title": "Dashboard"},
            "report_config": {"title": "Report"},
        },
    )
    return project.id, "chart-source"


def _rewrite_zip(source: Path, destination: Path, mutation) -> None:
    with zipfile.ZipFile(source, "r") as original:
        entries = {info.filename: original.read(info.filename) for info in original.infolist()}
    mutation(entries)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for name, content in entries.items():
            target.writestr(name, content)


def test_export_import_round_trip_remaps_chart_references(
    service: ProjectService, tmp_path: Path
) -> None:
    project_id, old_chart_id = _populate(service)
    archive = service.export_archive(project_id, tmp_path / "project.zip")
    assert archive.path.exists()
    assert archive.manifest["project"]["name"] == "Quarterly"

    imported_id = service.import_archive(archive.path)

    assert imported_id != project_id
    assert service.load_dataset_bytes(imported_id)[0] == CSV
    charts = service.load_charts(imported_id)
    assert len(charts) == 1
    assert charts[0].id != old_chart_id
    assert charts[0].spec.chart_type is ChartType.BAR
    dashboard = service.load_config(imported_id, "dashboard_config")
    assert dashboard["layout"] == [charts[0].id]
    assert service.load_config(imported_id, "report_config") == {"title": "Report"}
    assert service.load_snapshot(imported_id).recovery_state == "ok"


def test_import_twice_creates_unique_projects(service: ProjectService, tmp_path: Path) -> None:
    project_id, _ = _populate(service)
    archive = export_project_archive(
        db_path=service.db_path,
        project_id=project_id,
        destination=tmp_path / "project.zip",
        artifact_root=service.root,
    )
    first = import_project_archive(
        db_path=service.db_path, archive_path=archive.path, artifact_root=service.root
    )
    second = import_project_archive(
        db_path=service.db_path, archive_path=archive.path, artifact_root=service.root
    )
    assert len({project_id, first, second}) == 3
    assert service.get_project(first) is not None
    assert service.get_project(second) is not None


def test_export_refuses_missing_artifact(service: ProjectService, tmp_path: Path) -> None:
    project = service.create_project("Broken")
    artifact = service.save_dataset_bytes(project.id, CSV, "people.csv", "fp-1")
    service.resolve_artifact_path(artifact).unlink()

    with pytest.raises(ProjectArchiveError, match="missing"):
        service.export_archive(project.id, tmp_path / "broken.zip")


def test_import_rejects_path_traversal(service: ProjectService, tmp_path: Path) -> None:
    project = service.create_project("Safe")
    before = {p.id for p in service.list_projects()}
    bad = tmp_path / "traversal.zip"
    with zipfile.ZipFile(bad, "w") as target:
        target.writestr("../escape.txt", b"bad")
        target.writestr("manifest.json", "{}")
        target.writestr("project.sqlite3", b"not a database")

    with pytest.raises(ProjectArchiveError, match="Unsafe archive path"):
        import_project_archive(
            db_path=service.db_path, archive_path=bad, artifact_root=service.root
        )
    assert {p.id for p in service.list_projects()} == before
    assert not (service.root.parent / "escape.txt").exists()


def test_import_rejects_symlink_entries(service: ProjectService, tmp_path: Path) -> None:
    bad = tmp_path / "link.zip"
    with zipfile.ZipFile(bad, "w") as target:
        info = zipfile.ZipInfo("manifest.json")
        info.external_attr = (0o120777 << 16)
        target.writestr(info, "{}")
        target.writestr("project.sqlite3", b"not a database")

    with pytest.raises(ProjectArchiveError, match="links"):
        import_project_archive(
            db_path=service.db_path, archive_path=bad, artifact_root=service.root
        )


def test_import_rejects_checksum_mismatch(service: ProjectService, tmp_path: Path) -> None:
    project_id, _ = _populate(service)
    archive = service.export_archive(project_id, tmp_path / "project.zip")
    tampered = tmp_path / "tampered.zip"

    def mutate(entries: dict[str, bytes]) -> None:
        artifact = next(name for name in entries if name.startswith("prj_") or "/data/" in name)
        # Keep the same length so the checksum (not the size) is what fails.
        entries[artifact] = b"x" * len(entries[artifact])

    _rewrite_zip(archive.path, tampered, mutate)
    before = {p.id for p in service.list_projects()}
    with pytest.raises(ProjectArchiveError, match="checksum mismatch"):
        import_project_archive(
            db_path=service.db_path, archive_path=tampered, artifact_root=service.root
        )
    assert {p.id for p in service.list_projects()} == before


def test_import_rolls_back_project_directory_when_database_fails(
    service: ProjectService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_id, _ = _populate(service)
    archive = service.export_archive(project_id, tmp_path / "project.zip")
    before_projects = {p.id for p in service.list_projects()}
    before_dirs = {path.name for path in service.root.iterdir() if path.is_dir()}

    def _broken_connect(_path):
        raise RuntimeError("simulated database failure")

    monkeypatch.setattr(archives, "connect", _broken_connect)
    with pytest.raises(RuntimeError, match="simulated"):
        import_project_archive(
            db_path=service.db_path, archive_path=archive.path, artifact_root=service.root
        )

    assert {p.id for p in service.list_projects()} == before_projects
    assert {path.name for path in service.root.iterdir() if path.is_dir()} == before_dirs


def test_import_rejects_missing_required_manifest_files(
    service: ProjectService, tmp_path: Path
) -> None:
    bad = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(bad, "w") as target:
        target.writestr("manifest.json", "{}")
    with pytest.raises(ProjectArchiveError, match="missing required"):
        import_project_archive(
            db_path=service.db_path, archive_path=bad, artifact_root=service.root
        )
