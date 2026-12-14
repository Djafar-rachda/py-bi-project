"""Atomic file storage, path safety and checksum tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from pybi.persistence.files import (
    artifact_dir,
    atomic_write_bytes,
    file_info,
    project_dir,
    safe_resolve,
    sanitize_filename,
    storage_root,
)


def test_sanitize_filename_blocks_traversal_and_control_characters() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\secret.txt") == "secret.txt"
    assert sanitize_filename("\x00name.csv") == "name.csv"
    assert sanitize_filename("   ") == "file.bin"


def test_atomic_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "data.bin"
    atomic_write_bytes(target, b"first")
    atomic_write_bytes(target, b"second")
    assert target.read_bytes() == b"second"
    assert [path.name for path in target.parent.iterdir()] == ["data.bin"]


def test_safe_resolve_keeps_paths_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    assert safe_resolve(root, "a/b.txt") == (root / "a/b.txt").resolve()
    with pytest.raises(ValueError):
        safe_resolve(root, "../outside.txt")
    with pytest.raises(ValueError):
        safe_resolve(root, "/etc/passwd")


def test_project_and_artifact_directories_are_sanitized(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    project = project_dir(root, "../../escape")
    data = artifact_dir(root, "../../escape", "data")
    assert project.parent == root
    assert data.parent == project
    assert project.name == "escape"


def test_file_info_reports_size_and_checksum(tmp_path: Path) -> None:
    target = tmp_path / "file.csv"
    target.write_bytes(b"a,b\n1,2\n")
    info = file_info(target)
    assert info["size_bytes"] == 8
    assert len(info["checksum_sha256"]) == 64
    assert info["checksum_sha256"] == file_info(target)["checksum_sha256"]


def test_storage_root_is_next_to_database(tmp_path: Path) -> None:
    assert storage_root(tmp_path / "projects.sqlite3") == tmp_path / "projects"
