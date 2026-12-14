"""Tests for the English / French interface switcher."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from pybi.ui.i18n import (
    DEFAULT_LANGUAGE,
    FRENCH,
    LANGUAGE_OPTIONS,
    current_language,
    is_french,
    t,
    tf,
)


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_defaults_to_english_outside_a_session() -> None:
    assert DEFAULT_LANGUAGE == "English"
    assert current_language() == DEFAULT_LANGUAGE
    assert not is_french()
    assert t("Data Visualization") == "Data Visualization"
    assert tf("{rows:,} rows", rows=1000) == "1,000 rows"


def test_french_dictionary_covers_new_pages() -> None:
    for english in (
        "Data Visualization",
        "Dashboard & KPIs",
        "Report Builder",
        "Machine Learning Studio",
        "Chart builder",
        "KPI configuration",
        "Generate report",
        "Train model",
    ):
        assert english in FRENCH
        assert FRENCH[english] != english


def test_language_selector_translates_navigation_and_page_copy() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    app.run()
    assert [s.label for s in app.selectbox if s.key == "ui_language"] == ["Language"]
    app.selectbox(key="ui_language").set_value("Français").run()
    assert not app.exception
    assert app.session_state["ui_language"] == "Français"
    options = [r for r in app.radio if r.label == "Navigation"][0].options
    assert options[0] == "Bienvenue"
    assert any(button.label == "Démarrer mon projet" for button in app.button)
    [r for r in app.radio if r.label == "Navigation"][0].set_value(
        "Studio de Machine Learning"
    ).run()
    assert not app.exception
    bodies = "\n".join(
        element.value for element in app.get("html") if isinstance(element.value, str)
    )
    assert "Studio de Machine Learning" in bodies
    assert "Entraînez, comparez et enregistrez" in bodies


def test_language_options_are_stable() -> None:
    assert LANGUAGE_OPTIONS == ("English", "Français")
