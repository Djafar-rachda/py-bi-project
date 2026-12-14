"""Atomic file storage for project artifacts.

Large or binary data (datasets, models, generated reports) is stored as files
under the project storage root. SQLite stores only metadata and relative paths.

Safety properties:
- atomic writes (temp file + fsync + os.replace);
- paths are always resolved inside the storage root;
- checksums are recorded so corruption can be detected;
- file names are sanitized.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Any

SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def storage_root(db_path: str | Path) -> Path:
    path = Path(db_path)
    if str(path) == ":memory:":
        # Defensive fallback only; persistence services use file-backed DBs.
        return Path.cwd() / ".pybi" / "memory-projects"
    return path.parent / "projects"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_filename(name: str, *, fallback: str = "file.bin") -> str:
    text = Path(str(name or "")).name.strip().replace("\x00", "")
    text = SAFE_NAME_RE.sub("_", text).strip(" ._")
    return text or fallback


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def project_dir(root: Path, project_id: str) -> Path:
    safe_id = sanitize_filename(project_id, fallback="project")
    return ensure_dir(root / safe_id)


def artifact_dir(root: Path, project_id: str, kind: str) -> Path:
    return ensure_dir(project_dir(root, project_id) / sanitize_filename(kind, fallback="artifacts"))


def atomic_write_bytes(path: Path, content: bytes) -> None:
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with tmp.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def safe_resolve(root: Path, relative_path: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root_resolved / relative_path).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError("Refusing to access a path outside the project storage root.")
    return candidate


def relative_to_root(root: Path, path: Path) -> str:
    return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")


def remove_tree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def file_info(path: Path) -> dict[str, Any]:
    content = path.read_bytes()
    return {
        "size_bytes": len(content),
        "checksum_sha256": sha256_bytes(content),
    }
