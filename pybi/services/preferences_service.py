"""Persistent UI preferences (theme and language)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pybi.persistence.settings import SettingsRepository

THEME_KEY = "ui_theme"
LANGUAGE_KEY = "ui_language"
DEFAULT_THEME = "Navy Blue"
DEFAULT_LANGUAGE = "English"
ALLOWED_THEMES = ("Navy Blue", "Light", "Dark")
ALLOWED_LANGUAGES = ("English", "Français", "العربية")


@dataclass(frozen=True)
class Preferences:
    theme: str = DEFAULT_THEME
    language: str = DEFAULT_LANGUAGE


class PreferencesService:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.repository = SettingsRepository(db_path)

    def load(self) -> Preferences:
        theme = self.repository.get(THEME_KEY, DEFAULT_THEME) or DEFAULT_THEME
        language = self.repository.get(LANGUAGE_KEY, DEFAULT_LANGUAGE) or DEFAULT_LANGUAGE
        if theme not in ALLOWED_THEMES:
            theme = DEFAULT_THEME
        if language not in ALLOWED_LANGUAGES:
            language = DEFAULT_LANGUAGE
        return Preferences(theme=theme, language=language)

    def save_theme(self, theme: str) -> Preferences:
        if theme not in ALLOWED_THEMES:
            raise ValueError(f"Unsupported theme: {theme!r}")
        self.repository.set(THEME_KEY, theme)
        return self.load()

    def save_language(self, language: str) -> Preferences:
        if language not in ALLOWED_LANGUAGES:
            raise ValueError(f"Unsupported language: {language!r}")
        self.repository.set(LANGUAGE_KEY, language)
        return self.load()

    def save(self, *, theme: str | None = None, language: str | None = None) -> Preferences:
        if theme is not None:
            if theme not in ALLOWED_THEMES:
                raise ValueError(f"Unsupported theme: {theme!r}")
            self.repository.set(THEME_KEY, theme)
        if language is not None:
            if language not in ALLOWED_LANGUAGES:
                raise ValueError(f"Unsupported language: {language!r}")
            self.repository.set(LANGUAGE_KEY, language)
        return self.load()
