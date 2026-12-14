"""Design-system and shell regression tests for the PyBI Studio redesign."""

from __future__ import annotations

import html
from pathlib import Path

from streamlit.testing.v1 import AppTest

from pybi.ui.theme import THEMES, THEME_OPTIONS, build_theme_css, get_theme


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
UI_PATH = Path(__file__).resolve().parents[1] / "pybi" / "ui"

PAGE_NAMES = (
    "Data Import & Profiling",
    "Data Cleaning & Transformation",
    "Data Explorer",
    "Data Visualization",
    "Dashboard & KPIs",
    "Report Builder",
    "Machine Learning Studio",
)

NAVIGATION_PAGES = ("Welcome",) + PAGE_NAMES


def _run_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    return app


def _navigate(app: AppTest, page: str) -> None:
    radio = [item for item in app.radio if item.label == "Navigation"][0]
    radio.set_value(page).run()


def _html_bodies(app: AppTest) -> str:
    return "\n".join(
        element.value
        for element in app.get("html")
        if isinstance(element.value, str)
    )


def test_all_seven_pages_load_without_exceptions():
    app = _run_app()
    for page in PAGE_NAMES:
        _navigate(app, page)
        assert not app.exception, f"{page} raised an exception"
        assert app.session_state["current_page"] == page
        assert html.escape(page) in _html_bodies(app)


def test_sidebar_has_brand_navigation_and_theme_selector():
    app = _run_app()

    assert not app.exception
    radio = [item for item in app.radio if item.label == "Navigation"][0]
    assert list(radio.options) == list(NAVIGATION_PAGES)

    assert "ui_theme" in app.session_state
    assert app.session_state["ui_theme"] in THEME_OPTIONS

    body = _html_bodies(app)
    assert "pybi-brand" in body
    assert "PyBI Studio" in body
    assert "pybi-sidebar-spacer" in body


def test_no_unsafe_allow_html_in_ui_layer():
    """The raw-HTML bug must not reappear in any UI module."""

    sources = sorted(UI_PATH.rglob("*.py"))
    assert sources
    for path in sources:
        assert "unsafe_allow_html" not in path.read_text(encoding="utf-8"), path


def test_no_raw_html_text_on_any_page():
    app = _run_app()
    for page in PAGE_NAMES:
        _navigate(app, page)
        for element in app.get("markdown"):
            assert not element.proto.allow_html
            assert "<div" not in element.value
            assert "pybi-metric-card" not in element.value


def test_theme_tokens_keep_surfaces_distinct():
    navy = THEMES["Navy Blue"]
    light = THEMES["Light"]
    dark = THEMES["Dark"]

    # Default identity: navy rail, light canvas, white cards.
    assert navy.sidebar != navy.background
    assert navy.sidebar.startswith("#0B")
    assert navy.surface == "#FFFFFF"
    assert navy.sidebar_text != navy.text

    # Light is neutral with restrained accents.
    assert light.background != light.surface
    assert light.sidebar.startswith("#FC")

    # Dark uses charcoal/neutral surfaces, not the same navy on everything.
    assert dark.background != dark.surface
    assert dark.surface != dark.sidebar
    assert len({theme.background for theme in THEMES.values()}) == 3

    assert get_theme("missing-theme") is navy


def test_theme_css_exposes_sidebar_and_surface_tokens():
    css = build_theme_css(THEMES["Navy Blue"])
    for token in (
        "--pybi-bg",
        "--pybi-surface",
        "--pybi-sidebar",
        "--pybi-sidebar-text",
        "--pybi-sidebar-active",
        "--pybi-primary",
    ):
        assert token in css
    assert css.startswith("<style>")
    assert css.endswith("</style>")
