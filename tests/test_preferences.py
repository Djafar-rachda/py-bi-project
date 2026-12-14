"""Global preference persistence tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from pybi.persistence.settings import SettingsRepository
from pybi.services.preferences_service import (
    DEFAULT_LANGUAGE,
    DEFAULT_THEME,
    PreferencesService,
)


def test_defaults_when_nothing_is_saved(tmp_path: Path) -> None:
    service = PreferencesService(tmp_path / "projects.sqlite3")
    preferences = service.load()
    assert preferences.theme == DEFAULT_THEME
    assert preferences.language == DEFAULT_LANGUAGE


def test_preferences_survive_new_service_instance(tmp_path: Path) -> None:
    db = tmp_path / "projects.sqlite3"
    PreferencesService(db).save(theme="Dark", language="Français")
    reloaded = PreferencesService(db).load()
    assert reloaded.theme == "Dark"
    assert reloaded.language == "Français"


def test_invalid_values_are_rejected_without_overwriting(tmp_path: Path) -> None:
    service = PreferencesService(tmp_path / "projects.sqlite3")
    service.save(theme="Dark", language="العربية")
    with pytest.raises(ValueError):
        service.save_theme("Neon")
    with pytest.raises(ValueError):
        service.save_language("Klingon")
    assert service.load().theme == "Dark"
    assert service.load().language == "العربية"


def test_unknown_stored_values_fall_back_to_defaults(tmp_path: Path) -> None:
    db = tmp_path / "projects.sqlite3"
    settings = SettingsRepository(db)
    settings.set("ui_theme", "Not a theme")
    settings.set("ui_language", "Not a language")
    preferences = PreferencesService(db).load()
    assert preferences.theme == DEFAULT_THEME
    assert preferences.language == DEFAULT_LANGUAGE


def test_settings_are_global_and_sorted(tmp_path: Path) -> None:
    settings = SettingsRepository(tmp_path / "projects.sqlite3")
    settings.set("b", "2")
    settings.set("a", "1")
    settings.set("b", "3")
    assert settings.all() == {"a": "1", "b": "3"}
    assert settings.get("missing", "fallback") == "fallback"
