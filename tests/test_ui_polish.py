"""UI polish regression tests: equal navigation cards and cohesive themes.

These tests pin the visual-refinement contract without a browser:
- navigation cards use one shared fixed-dimension grid for every page;
- Dark mode never uses bright white control surfaces;
- Light mode is soft blue, not pure white;
- Navy Blue keeps its brand identity;
- text stays readable (WCAG contrast) in every theme.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from pybi.ui.theme import THEMES, THEME_OPTIONS, build_theme_css


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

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


def _hex_to_rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))


def _luminance(rgb: tuple[float, float, float]) -> float:
    def channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(fore: str, back: str) -> float:
    l1, l2 = _luminance(_hex_to_rgb(fore)), _luminance(_hex_to_rgb(back))
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _is_bright(value: str) -> bool:
    return _luminance(_hex_to_rgb(value)) > 0.6


# ---------- Navigation cards ----------


def test_navigation_rail_uses_equal_vertical_rows():
    css = build_theme_css(THEMES["Navy Blue"])
    # One flex rule drives every row; dimensions never come from content.
    assert "display: flex;" in css
    assert "flex-direction: column;" in css
    assert "min-height: 2.55rem" in css
    assert "overflow-wrap: break-word" in css
    # Every page gets a monochrome icon in navigation order, never an emoji.
    for index in range(1, len(NAVIGATION_PAGES) + 1):
        assert f'> div:nth-child({index}) p::before' in css
    assert "mask-image:" in css
    assert "📥" not in css


def test_navigation_radio_still_exposes_all_workspaces():
    app = _run_app()
    radio = [item for item in app.radio if item.label == "Navigation"][0]
    assert list(radio.options) == list(NAVIGATION_PAGES)
    # Rows are presentation-only: navigation still works through the radio.
    radio.set_value("Data Explorer").run()
    assert not app.exception
    assert app.session_state["current_page"] == "Data Explorer"


# ---------- Dark mode: no bright control surfaces ----------


def test_dark_tokens_are_cohesive_charcoal():
    dark = THEMES["Dark"]
    for surface in (
        dark.background,
        dark.sidebar,
        dark.surface,
        dark.surface_alt,
        dark.input_bg,
        dark.sidebar_active,
    ):
        assert not _is_bright(surface), f"{surface} is too bright for Dark mode"
    # Charcoal, not pure black; sidebar darker than canvas; cards lighter.
    assert dark.background != "#000000"
    assert _luminance(_hex_to_rgb(dark.sidebar)) < _luminance(_hex_to_rgb(dark.background))
    assert _luminance(_hex_to_rgb(dark.surface)) > _luminance(_hex_to_rgb(dark.background))
    # Soft off-white text, not pure white.
    assert dark.text != "#FFFFFF"
    assert _luminance(_hex_to_rgb(dark.text)) > 0.7


def test_dark_css_covers_every_native_widget_surface():
    css = build_theme_css(THEMES["Dark"])
    for hook in (
        ".react-aria-ComboBox",
        '[data-testid="stSelectboxVirtualDropdown"]',
        '[data-testid="stMultiSelectDropdown"]',
        '[data-testid="stTextInputRootElement"]',
        '[data-testid="stNumberInputContainer"]',
        '[data-testid="stDateInputField"]',
        '[data-testid="stDateInputCalendar"]',
        '[data-testid="stMultiSelectTagsContainer"]',
        '[data-testid="stCheckbox"]',
        '[data-testid="stAlertContainer"]',
        '[data-testid="stExpander"]',
        '[data-testid="stTable"]',
    ):
        assert hook in css, f"Dark CSS missing surface hook: {hook}"


# ---------- Light mode: soft blue, readable ----------


def test_light_tokens_are_soft_blue_not_pure_white():
    light = THEMES["Light"]
    assert light.background != "#FFFFFF"
    assert light.surface != "#FFFFFF"
    assert light.input_bg != "#FFFFFF"
    assert light.sidebar.startswith("#FC")
    # Blue-grey cast: blue channel leads on canvas and input surfaces.
    for surface in (light.background, light.input_bg, light.surface):
        r, g, b = _hex_to_rgb(surface)
        assert b > r, f"{surface} should carry a blue cast"
    assert light.background != THEMES["Navy Blue"].background


def test_light_and_all_themes_have_readable_text():
    for theme in THEMES.values():
        assert _contrast(theme.text, theme.background) >= 4.5, theme.name
        assert _contrast(theme.text, theme.surface) >= 4.5, theme.name
        assert _contrast(theme.muted, theme.surface) >= 4.5, theme.name
        assert _contrast(theme.sidebar_text, theme.sidebar) >= 4.5, theme.name
        assert _contrast(theme.primary_text, theme.primary) >= 4.5, theme.name


# ---------- Navy identity and theme persistence ----------


def test_navy_identity_is_preserved():
    navy = THEMES["Navy Blue"]
    assert navy.sidebar.startswith("#0B")
    assert navy.surface == "#FFFFFF"
    assert navy.text == "#102A43"
    assert navy.primary == "#2563EB"
    assert navy.sidebar != THEMES["Light"].sidebar
    assert navy.background != THEMES["Dark"].background


def test_theme_selection_persists_across_navigation():
    app = _run_app()
    select = [item for item in app.selectbox if item.label == "Theme"][0]
    assert list(select.options) == list(THEME_OPTIONS)
    select.set_value("Dark").run()
    assert app.session_state["ui_theme"] == "Dark"

    radio = [item for item in app.radio if item.label == "Navigation"][0]
    radio.set_value("Data Cleaning & Transformation").run()
    assert not app.exception
    assert app.session_state["ui_theme"] == "Dark"
    bodies = "\n".join(
        element.value for element in app.get("html") if isinstance(element.value, str)
    )
    assert THEMES["Dark"].background in bodies
