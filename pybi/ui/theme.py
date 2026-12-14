"""Shared visual theme system for PyBI Studio.

Design direction
----------------
Navy Blue is the brand identity, expressed through a deep navy sidebar and blue
accents. It is deliberately *not* painted onto every surface: the main canvas
is a light blue-grey and cards are white or neutral. Light and Dark themes are
handled by swapping the same design tokens.

Streamlit loads a static base theme from ``.streamlit/config.toml`` when the
server starts. There is no official Python API for changing that base theme at
runtime, so we keep a light base and inject CSS variables plus component
overrides for the selected theme. The CSS is grouped into small, labelled
sections so each selector is easy to audit.

Streamlit 1.67 renders selectboxes/multiselects as react-aria ComboBoxes and
date inputs as react-aria DateFields; the selectors below target those stable
hooks (plus baseweb fallbacks). Known limitation: ``st.dataframe`` paints a
canvas using the static base theme passed from the server config, so the grid
itself cannot be recoloured at runtime from CSS or Python. Everything around
the grid is themed; the canvas stays light in Dark mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


DEFAULT_THEME = "Navy Blue"
THEME_OPTIONS: tuple[str, ...] = ("Navy Blue", "Light", "Dark")


@dataclass(frozen=True)
class Theme:
    """Colour and depth tokens for one application theme."""

    name: str
    # Main canvas and cards
    background: str
    surface: str
    surface_alt: str
    border: str
    shadow: str
    # Typography
    text: str
    muted: str
    # Interaction
    primary: str
    primary_hover: str
    primary_text: str
    input_bg: str
    # Sidebar has its own palette so a navy rail works with a light canvas
    sidebar: str
    sidebar_text: str
    sidebar_muted: str
    sidebar_active: str
    sidebar_border: str
    # Status colours
    info: str
    success: str
    warning: str
    error: str


# Central design tokens. Keeping them in one dictionary makes theme changes a
# single-file edit and keeps page code free of colour literals.
THEMES: dict[str, Theme] = {
    "Navy Blue": Theme(
        name="Navy Blue",
        background="#F3F6FB",
        surface="#FFFFFF",
        surface_alt="#EAF0F8",
        border="rgba(16, 42, 67, 0.12)",
        shadow="0 1px 2px rgba(16, 42, 67, 0.05), 0 8px 24px rgba(16, 42, 67, 0.06)",
        text="#102A43",
        muted="#5A718A",
        primary="#2563EB",
        primary_hover="#1D4ED8",
        primary_text="#FFFFFF",
        input_bg="#FFFFFF",
        sidebar="#0B1F3A",
        sidebar_text="#EAF2FF",
        sidebar_muted="#9DB4D0",
        sidebar_active="#16345C",
        sidebar_border="#1C3B63",
        info="#2563EB",
        success="#0F9D6E",
        warning="#B9690B",
        error="#C0392B",
    ),
    "Light": Theme(
        name="Light",
        background="#E9EFF7",
        surface="#F7FAFD",
        surface_alt="#E3EBF5",
        border="rgba(30, 64, 124, 0.14)",
        shadow="0 1px 2px rgba(30, 64, 124, 0.05), 0 8px 22px rgba(30, 64, 124, 0.06)",
        text="#16283C",
        muted="#51667E",
        primary="#2563EB",
        primary_hover="#1D4ED8",
        primary_text="#FFFFFF",
        input_bg="#F1F5FA",
        sidebar="#FCFDFF",
        sidebar_text="#1E3A5F",
        sidebar_muted="#5C7291",
        sidebar_active="#E3EDFA",
        sidebar_border="#D8E2F0",
        info="#2563EB",
        success="#0F8060",
        warning="#A45309",
        error="#B42318",
    ),
    "Dark": Theme(
        name="Dark",
        background="#14181F",
        surface="#1D232D",
        surface_alt="#262E3A",
        border="rgba(148, 163, 184, 0.16)",
        shadow="0 1px 2px rgba(0, 0, 0, 0.28), 0 10px 28px rgba(0, 0, 0, 0.26)",
        text="#E2E8F0",
        muted="#97A5B8",
        primary="#5B8DEF",
        primary_hover="#7AA3F2",
        primary_text="#0D1B2E",
        input_bg="#171C25",
        sidebar="#10141A",
        sidebar_text="#E2E8F0",
        sidebar_muted="#97A5B8",
        sidebar_active="#232C3A",
        sidebar_border="#2A3342",
        info="#5B8DEF",
        success="#3FB950",
        warning="#D29922",
        error="#F87171",
    ),
}


def get_theme(name: str | None) -> Theme:
    """Return a known theme, falling back safely to Navy Blue."""

    return THEMES.get(name or DEFAULT_THEME, THEMES[DEFAULT_THEME])


# Component rules consume the variables below. This is a plain string (not an
# f-string) so CSS braces stay readable. Rules are grouped by concern rather
# than scattered across page modules.
_COMPONENT_CSS = """
/* ---------- 1. App canvas ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--pybi-bg);
    color: var(--pybi-text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}

[data-testid="stHeader"], [data-testid="stToolbar"] {
    background: transparent;
}

[data-testid="stDecoration"] {
    background: var(--pybi-primary);
}

[data-testid="stMainBlockContainer"] {
    max-width: 1440px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}

/* ---------- 2. Sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--pybi-sidebar);
    border-right: 1px solid var(--pybi-sidebar-border);
}

[data-testid="stSidebar"] > div,
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    background: var(--pybi-sidebar);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--pybi-sidebar-text);
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: var(--pybi-sidebar-muted) !important;
}

[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button {
    color: var(--pybi-sidebar-text);
}

/* Vertical navigation rail: one consistent row per workspace. The native
   radio inputs stay intact (keyboard + assistive tech); only their
   presentation changes. Icons are monochrome SVG masks, never emoji. */
[data-testid="stSidebar"] [role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 0.16rem;
    align-items: stretch;
}

/* The radio widget chain shrink-wraps by default; stretch it so every row
   uses the full sidebar width. */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] [data-testid="stRadioGroup"] {
    width: 100%;
}

[data-testid="stSidebar"] [role="radiogroup"] > div {
    width: 100%;
    min-width: 0;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] {
    display: flex;
    flex-direction: row;
    align-items: center;
    justify-content: flex-start;
    box-sizing: border-box;
    width: 100%;
    min-height: 2.55rem;
    padding: 0.42rem 0.6rem;
    border: 1px solid transparent;
    border-radius: 0.42rem;
    background: transparent;
    text-align: left;
    overflow: hidden;
    cursor: pointer;
    transition: background 0.14s ease, border-color 0.14s ease;
}

/* Promote the label's row children so the radio dot can be hidden without
   fragile hashed-class selectors. */
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div {
    display: contents;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {
    display: none;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] {
    display: flex;
    align-items: center;
    justify-content: flex-start;
    width: 100%;
    min-width: 0;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] p {
    display: flex;
    flex-direction: row;
    align-items: center;
    gap: 0.62rem;
    width: 100%;
    margin: 0;
    color: var(--pybi-sidebar-text);
    font-size: 0.8rem;
    font-weight: 540;
    line-height: 1.25;
    text-align: left;
    overflow-wrap: break-word;
}

/* One monochrome line icon per workspace, injected in navigation order so
   the labels stay plain text and fully translatable. */
[data-testid="stSidebar"] [data-testid="stRadioOption"] p::before {
    content: "";
    flex: 0 0 auto;
    width: 1.02rem;
    height: 1.02rem;
    background-color: currentColor;
    opacity: 0.82;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
}

[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(1) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 10.5 12 3l9 7.5'/%3E%3Cpath d='M5 9.5V21h14V9.5'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 10.5 12 3l9 7.5'/%3E%3Cpath d='M5 9.5V21h14V9.5'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 3v12'/%3E%3Cpath d='m7 10 5 5 5-5'/%3E%3Cpath d='M4 21h16'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 3v12'/%3E%3Cpath d='m7 10 5 5 5-5'/%3E%3Cpath d='M4 21h16'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(3) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 20 14 10'/%3E%3Cpath d='m12 8 4 4'/%3E%3Cpath d='M17 3l.8 1.7L19.5 5.5l-1.7.8L17 8l-.8-1.7L14.5 5.5l1.7-.8z'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 20 14 10'/%3E%3Cpath d='m12 8 4 4'/%3E%3Cpath d='M17 3l.8 1.7L19.5 5.5l-1.7.8L17 8l-.8-1.7L14.5 5.5l1.7-.8z'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(4) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(5) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 20V10'/%3E%3Cpath d='M10 20V4'/%3E%3Cpath d='M16 20v-7'/%3E%3Cpath d='M2 20h20'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 20V10'/%3E%3Cpath d='M10 20V4'/%3E%3Cpath d='M16 20v-7'/%3E%3Cpath d='M2 20h20'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(6) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7'/%3E%3Crect x='14' y='3' width='7' height='7'/%3E%3Crect x='3' y='14' width='7' height='7'/%3E%3Crect x='14' y='14' width='7' height='7'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7'/%3E%3Crect x='14' y='3' width='7' height='7'/%3E%3Crect x='3' y='14' width='7' height='7'/%3E%3Crect x='14' y='14' width='7' height='7'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(7) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 3h8l4 4v14H6z'/%3E%3Cpath d='M14 3v4h4'/%3E%3Cpath d='M9 12h6'/%3E%3Cpath d='M9 16h6'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 3h8l4 4v14H6z'/%3E%3Cpath d='M14 3v4h4'/%3E%3Cpath d='M9 12h6'/%3E%3Cpath d='M9 16h6'/%3E%3C/svg%3E");
}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(8) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='7' y='7' width='10' height='10' rx='1'/%3E%3Cpath d='M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='7' y='7' width='10' height='10' rx='1'/%3E%3Cpath d='M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3'/%3E%3C/svg%3E");
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
    background: var(--pybi-sidebar-active);
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) {
    background: var(--pybi-sidebar-active);
    box-shadow: inset 2px 0 0 var(--pybi-primary);
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p {
    color: var(--pybi-sidebar-text);
    font-weight: 650;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p::before {
    background-color: var(--pybi-primary);
    opacity: 1;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:focus-visible) {
    outline: 2px solid var(--pybi-primary);
    outline-offset: 2px;
}

.pybi-nav-label {
    margin: 0.15rem 0 0.5rem;
    color: var(--pybi-sidebar-muted);
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}

/* Brand block and the flexible spacer that pushes Appearance to the bottom. */
.pybi-brand {
    padding: 0.35rem 0.2rem 0.9rem;
}

.pybi-brand-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 2rem;
    height: 2rem;
    margin-bottom: 0.55rem;
    border-radius: 0.6rem;
    background: var(--pybi-primary);
    color: var(--pybi-primary-text);
    font-size: 0.95rem;
    font-weight: 800;
    letter-spacing: -0.04em;
}

.pybi-brand-name {
    margin: 0;
    color: var(--pybi-sidebar-text) !important;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}

.pybi-brand-subtitle {
    margin: 0.15rem 0 0;
    color: var(--pybi-sidebar-muted) !important;
    font-size: 0.75rem;
}

.pybi-sidebar-spacer {
    min-height: 1.5rem;
    height: clamp(1.5rem, 16vh, 9rem);
}

/* ---------- 3. Typography ---------- */
h1, h2, h3, h4, h5, h6 {
    color: var(--pybi-text);
    letter-spacing: -0.02em;
}

p, li, label, .stMarkdown, [data-testid="stMarkdownContainer"] {
    color: var(--pybi-text);
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
.pybi-muted {
    color: var(--pybi-muted) !important;
}

a { color: var(--pybi-primary); }
hr { border-color: var(--pybi-border); }

code, pre {
    background: var(--pybi-surface-alt);
    color: var(--pybi-text);
    border-radius: 0.45rem;
}

/* ---------- 4. Buttons ---------- */
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: var(--pybi-primary);
    color: var(--pybi-primary-text);
    border: 1px solid var(--pybi-primary);
    border-radius: 0.6rem;
    font-weight: 600;
    padding: 0.5rem 0.95rem;
    box-shadow: none;
    transition: background 0.15s ease, border-color 0.15s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: var(--pybi-primary-hover);
    border-color: var(--pybi-primary-hover);
}

.stButton > button:focus,
.stDownloadButton > button:focus {
    box-shadow: 0 0 0 0.2rem var(--pybi-border);
}

[data-testid="stBaseButton-secondary"] {
    background: var(--pybi-surface);
    color: var(--pybi-text);
    border-color: var(--pybi-border);
}

/* Utility chrome (toolbar, header, deploy, element toolbars) stays quiet. */
[data-testid="stBaseButton-header"],
[data-testid="stBaseButton-headerNoPadding"],
[data-testid="stAppDeployButton"] button,
[data-testid="stBaseButton-elementToolbar"] {
    background: transparent;
    color: var(--pybi-muted);
    border: none;
}

[data-testid="stBaseButton-header"]:hover,
[data-testid="stBaseButton-headerNoPadding"]:hover,
[data-testid="stAppDeployButton"] button:hover,
[data-testid="stBaseButton-elementToolbar"]:hover {
    background: var(--pybi-surface-alt);
    color: var(--pybi-text);
}

[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"] {
    color: var(--pybi-sidebar-muted);
}

[data-testid="stElementToolbarButtonContainer"] {
    background: var(--pybi-surface);
    border: 1px solid var(--pybi-border);
    border-radius: 0.5rem;
}

/* ---------- 5. Inputs and selection widgets ---------- */
/* Streamlit 1.67 renders selectbox/multiselect as react-aria ComboBoxes and
   date inputs as react-aria DateFields; baseweb selectors are kept as a
   fallback for older widget builds. Every control surface consumes tokens,
   so no theme ever shows a bright white input. */
.react-aria-ComboBox [role="group"],
[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"],
[data-baseweb="input"] > div,
[data-baseweb="select"] > div,
[data-baseweb="textarea"] > div {
    background: var(--pybi-input-bg);
    color: var(--pybi-text);
    border: 1px solid var(--pybi-border);
    border-radius: 0.6rem;
}

.react-aria-ComboBox input,
[data-baseweb="select"] span,
[data-baseweb="select"] div {
    color: var(--pybi-text);
}

.react-aria-ComboBox input::placeholder {
    color: var(--pybi-muted);
}

.react-aria-ComboBox [role="group"]:focus-within,
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stDateInputField"]:focus-within {
    border-color: var(--pybi-primary);
    box-shadow: 0 0 0 1px var(--pybi-primary);
}

/* Chevron and clear buttons inside comboboxes. */
.react-aria-ComboBox button {
    color: var(--pybi-muted);
    background: transparent;
}

.react-aria-ComboBox button:hover {
    color: var(--pybi-text);
}

/* Text, number and date fields: the container carries the surface, the
   inner field stays transparent so steppers/segments never sit on white. */
[data-testid="stTextInputRootElement"],
[data-testid="stNumberInputContainer"],
[data-testid="stDateInputField"],
[data-testid="stTextArea"] textarea {
    background: var(--pybi-input-bg);
    color: var(--pybi-text);
    border: 1px solid var(--pybi-border);
    border-radius: 0.6rem;
}

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTextArea"] textarea {
    background: transparent;
    color: var(--pybi-text);
    border-color: var(--pybi-border);
}

[data-testid="stNumberInputContainer"] button {
    background: transparent;
    color: var(--pybi-muted);
    border: none;
}

[data-testid="stNumberInputContainer"] button:hover {
    background: var(--pybi-surface-alt);
    color: var(--pybi-text);
}

/* Date segments and the calendar popover. */
.react-aria-DateField [role="spinbutton"] {
    color: var(--pybi-text);
}

.react-aria-DateField [role="spinbutton"]:focus {
    background: var(--pybi-surface-alt);
    border-radius: 0.25rem;
}

[data-testid="stDateInputCalendarButton"] {
    color: var(--pybi-muted);
    background: transparent;
}

[data-testid="stDateInputCalendarButton"]:hover {
    color: var(--pybi-text);
    background: var(--pybi-surface-alt);
}

[data-testid="stDateInputCalendar"] {
    background: var(--pybi-surface);
    color: var(--pybi-text);
    border: 1px solid var(--pybi-border);
    border-radius: 0.8rem;
    box-shadow: var(--pybi-shadow);
}

[data-testid="stDateInputCalendar"] h2,
[data-testid="stDateInputCalendar"] th {
    color: var(--pybi-text);
}

[data-testid="stDateInputCalendar"] header button {
    color: var(--pybi-text);
    background: transparent;
}

[data-testid="stDateInputCalendar"] header button:hover {
    background: var(--pybi-surface-alt);
}

[data-testid="stDateInputCalendar"] [role="gridcell"] {
    color: var(--pybi-text);
}

[data-testid="stDateInputCalendar"] [role="gridcell"]:hover {
    background: var(--pybi-surface-alt);
}

[data-testid="stDateInputCalendar"] [role="gridcell"][aria-selected="true"],
[data-testid="stDateInputCalendar"] [role="gridcell"][data-selected="true"] {
    background: var(--pybi-primary);
    color: var(--pybi-primary-text);
}

/* Native month/year fallback selects and assist buttons inside the
   calendar keep UA colours unless explicitly themed. */
[data-testid="stDateInputCalendar"] select {
    background: var(--pybi-input-bg);
    color: var(--pybi-text);
    border: 1px solid var(--pybi-border);
    border-radius: 0.4rem;
}

[data-testid="stDateInputCalendar"] button {
    background: transparent;
    color: var(--pybi-text);
}

[data-testid="stDateInputCalendar"] button:hover {
    background: var(--pybi-surface-alt);
}

[data-testid="stDateInputQuickSelect"] {
    color: var(--pybi-text);
}

/* Dropdown menus (selectbox, multiselect, calendar month/year, main menu). */
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stMultiSelectDropdown"],
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="menu"] {
    background: var(--pybi-surface);
    color: var(--pybi-text);
    border: 1px solid var(--pybi-border);
    border-radius: 0.6rem;
    box-shadow: var(--pybi-shadow);
}

[role="listbox"] {
    background: transparent;
}

[data-testid="stSelectboxVirtualDropdown"] button,
[data-testid="stMultiSelectDropdown"] button {
    background: transparent;
    color: var(--pybi-text);
}

[role="option"],
[role="menuitem"] {
    background: transparent;
    color: var(--pybi-text);
}

[role="option"]:hover,
[role="option"][aria-selected="true"],
[role="option"][data-focused="true"],
[role="menuitem"]:hover {
    background: var(--pybi-surface-alt);
}

/* Multiselect chips. */
[data-testid="stMultiSelectTagsContainer"] [data-tag] {
    background: var(--pybi-primary);
    color: var(--pybi-primary-text);
    border-radius: 0.4rem;
}

[data-testid="stMultiSelectTagsContainer"] [data-tag] button {
    color: inherit;
}

/* Checkboxes and main-area radio dots (sidebar cards hide their dots). */
[data-testid="stCheckbox"] label > div:not([data-testid="stMarkdownContainer"]):not([data-testid="stWidgetLabel"]) {
    background: var(--pybi-input-bg);
    border: 1px solid var(--pybi-border);
}

[data-testid="stCheckbox"] label:has(input:checked) > div:not([data-testid="stMarkdownContainer"]):not([data-testid="stWidgetLabel"]) {
    background: var(--pybi-primary);
    border-color: var(--pybi-primary);
    color: var(--pybi-primary-text);
}

[data-testid="stRadio"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) > div {
    background: var(--pybi-input-bg);
    border: 1px solid var(--pybi-border);
    border-radius: 50%;
}

[data-testid="stRadio"] [data-testid="stRadioOption"]:has(input:checked) > div > div:not([data-testid="stMarkdownContainer"]) > div {
    border-color: var(--pybi-primary);
}

[data-testid="stRadio"] [data-testid="stRadioOption"]:has(input:checked) > div > div:not([data-testid="stMarkdownContainer"]) > div > div {
    background: var(--pybi-primary);
}

/* Sidebar controls sit on the rail palette, not the canvas palette. */
[data-testid="stSidebar"] .react-aria-ComboBox [role="group"] {
    background: var(--pybi-sidebar-active);
    border-color: var(--pybi-sidebar-border);
}

[data-testid="stSidebar"] .react-aria-ComboBox input {
    color: var(--pybi-sidebar-text);
}

[data-testid="stSidebar"] .react-aria-ComboBox button {
    color: var(--pybi-sidebar-muted);
}

/* File uploader. */
[data-testid="stFileUploader"] section {
    background: var(--pybi-surface);
    border: 1px dashed var(--pybi-border);
    border-radius: 0.8rem;
}

[data-testid="stFileUploader"] section * {
    color: var(--pybi-text);
}

[data-testid="stFileUploaderFile"] {
    background: var(--pybi-surface-alt);
    color: var(--pybi-text);
    border-radius: 0.6rem;
}

[data-testid="stFileChip"] {
    background: var(--pybi-surface-alt);
    color: var(--pybi-text);
    border: 1px solid var(--pybi-border);
    border-radius: 0.6rem;
}

[data-testid="stFileChip"] * {
    color: var(--pybi-text);
}

/* ---------- 6. Cards, containers and expanders ---------- */
/* Bordered st.container blocks have only hashed classes in Streamlit 1.67.
   render_card() inserts a hidden marker, giving us a stable hook. */
.pybi-card-marker { display: none; }

[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .pybi-card-marker) {
    background: var(--pybi-surface);
    border: 1px solid var(--pybi-border);
    border-radius: 0.62rem;
    box-shadow: var(--pybi-shadow);
    padding: 1.05rem;
}

[data-testid="stExpander"] {
    background: var(--pybi-surface);
    border: 1px solid var(--pybi-border);
    border-radius: 0.62rem;
    box-shadow: var(--pybi-shadow);
}

[data-testid="stExpander"] summary {
    color: var(--pybi-text);
    font-weight: 600;
}

[data-testid="stTabs"] [role="tab"] {
    color: var(--pybi-muted);
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--pybi-primary);
    border-color: var(--pybi-primary);
    font-weight: 650;
}

/* ---------- 7. Metrics ---------- */
[data-testid="stMetric"] {
    background: var(--pybi-surface);
    border: 1px solid var(--pybi-border);
    border-radius: 0.62rem;
    box-shadow: var(--pybi-shadow);
    padding: 0.95rem 1.05rem;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: var(--pybi-muted);
    font-size: 0.78rem;
    font-weight: 600;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: var(--pybi-text);
    font-weight: 700;
}

/* ---------- 8. Page and section headers ---------- */
.pybi-page-header {
    margin-bottom: 1.1rem;
}

.pybi-eyebrow {
    margin-bottom: 0.3rem;
    color: var(--pybi-primary);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.pybi-page-title {
    margin: 0;
    color: var(--pybi-text) !important;
    font-size: 1.65rem;
    line-height: 1.2;
}

.pybi-page-subtitle {
    margin: 0.35rem 0 0;
    color: var(--pybi-muted) !important;
    font-size: 0.88rem;
}

.pybi-section-header {
    margin: 0.25rem 0 0.7rem;
}

.pybi-section-title {
    margin: 0;
    color: var(--pybi-text) !important;
    font-size: 1.05rem;
    font-weight: 650;
}

.pybi-section-subtitle {
    margin: 0.2rem 0 0;
    color: var(--pybi-muted) !important;
    font-size: 0.8rem;
}

/* ---------- 9. Tables and notifications ---------- */
[data-testid="stDataFrame"] {
    border: 1px solid var(--pybi-border);
    border-radius: 0.8rem;
    overflow: hidden;
}

[data-testid="stTable"] table {
    background: var(--pybi-surface);
    color: var(--pybi-text);
    border-collapse: collapse;
}

[data-testid="stTable"] th {
    background: var(--pybi-surface-alt);
    color: var(--pybi-text);
    border-color: var(--pybi-border);
}

[data-testid="stTable"] td {
    border-color: var(--pybi-border);
}

/* Subtle zebra striping where HTML tables are used. */
[data-testid="stTable"] tbody tr:nth-child(even) {
    background: var(--pybi-surface-alt);
}

/* Alerts: the outer container carries the surface in Streamlit 1.67. */
[data-testid="stAlertContainer"] {
    background: var(--pybi-surface);
    border: 1px solid var(--pybi-border);
    border-radius: 0.8rem;
}

[data-testid="stAlert"] {
    background: transparent;
    border: none;
    border-left: 3px solid var(--pybi-info);
    border-radius: 0;
    box-shadow: none;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    border-left-color: var(--pybi-success);
}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    border-left-color: var(--pybi-warning);
}

[data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
[data-testid="stAlert"]:has([data-testid="stAlertContentException"]) {
    border-left-color: var(--pybi-error);
}

[data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"],
[data-testid="stAlertContainer"] p {
    color: var(--pybi-text);
}

/* Status badges: native tints are inline light colours, so they are
   replaced with themed neutral pills; tone icons keep their own colour. */
[data-testid="stMarkdownBadge"],
[data-testid="stMarkdownContainer"] span[style*="background-color"][style*="font-size: 0.875rem"] {
    background: var(--pybi-surface-alt) !important;
    color: var(--pybi-text) !important;
    border: 1px solid var(--pybi-border);
    border-radius: 999px;
}

/* Tooltips and inline code. */
[data-testid="stTooltipContent"],
[role="tooltip"] {
    background: var(--pybi-surface);
    color: var(--pybi-text);
    border: 1px solid var(--pybi-border);
    border-radius: 0.6rem;
}

[data-testid="stMarkdown"] code,
[data-testid="stMarkdownContainer"] code {
    background: var(--pybi-surface-alt);
    color: var(--pybi-text);
}

::selection {
    background: var(--pybi-primary);
    color: var(--pybi-primary-text);
}

/* ---------- 10. Welcome / landing ---------- */
/* One brand surface, used only on the landing page. It stays deep navy in
   every theme so the identity is constant; the rest of the app follows the
   active tokens. */
.pybi-welcome {
    position: relative;
    overflow: hidden;
    margin: 0.2rem 0 1.35rem;
    padding: clamp(2rem, 5vw, 3.5rem);
    border-radius: 0.85rem;
    background: #0B1F3A;
    color: #EAF2FF;
}

.pybi-welcome::after {
    content: "";
    position: absolute;
    top: -7rem;
    right: -6rem;
    width: 24rem;
    height: 24rem;
    border: 1px solid rgba(234, 242, 255, 0.14);
    border-radius: 50%;
    box-shadow:
        0 0 0 3.5rem rgba(234, 242, 255, 0.035),
        0 0 0 7rem rgba(234, 242, 255, 0.02);
    pointer-events: none;
}

.pybi-welcome-kicker {
    position: relative;
    z-index: 1;
    margin-bottom: 1rem;
    color: #9DB4D0;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

.pybi-welcome-title {
    position: relative;
    z-index: 1;
    max-width: 18ch;
    margin: 0;
    color: #F7FAFF !important;
    font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    font-size: clamp(2.15rem, 4.4vw, 3.3rem);
    font-weight: 600;
    line-height: 1.05;
    letter-spacing: -0.025em;
}

.pybi-welcome-lede {
    position: relative;
    z-index: 1;
    max-width: 62ch;
    margin: 1.15rem 0 1.4rem;
    color: #C7D7EA !important;
    font-size: 0.98rem;
    line-height: 1.65;
}

.pybi-welcome-meta {
    position: relative;
    z-index: 1;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem 0.9rem;
    color: #9DB4D0;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.pybi-welcome-meta span + span::before {
    content: "/";
    margin-right: 0.9rem;
    color: #4E6A8C;
}

.pybi-flow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem 0.65rem;
    margin: 0.55rem 0 1.65rem;
    color: var(--pybi-muted);
    font-size: 0.76rem;
}

.pybi-flow strong {
    color: var(--pybi-text);
    font-weight: 600;
}

.pybi-flow span[aria-hidden="true"] {
    color: var(--pybi-primary);
}

.pybi-welcome-section {
    margin: 0 0 0.85rem;
}

.pybi-capability-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 1px;
    border: 1px solid var(--pybi-border);
    border-radius: 0.65rem;
    background: var(--pybi-border);
    overflow: hidden;
}

.pybi-capability {
    min-height: 8.4rem;
    padding: 1.15rem 1.2rem 1.25rem;
    background: var(--pybi-surface);
}

.pybi-capability-index {
    color: var(--pybi-primary);
    font-size: 0.7rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.14em;
}

.pybi-capability h3 {
    margin: 0.55rem 0 0.35rem;
    color: var(--pybi-text);
    font-size: 0.96rem;
    font-weight: 650;
    line-height: 1.3;
}

.pybi-capability p {
    margin: 0;
    color: var(--pybi-muted) !important;
    font-size: 0.81rem;
    line-height: 1.5;
}

/* ---------- 11. Scrollbars ---------- */
::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-track { background: var(--pybi-bg); }
::-webkit-scrollbar-thumb {
    background: var(--pybi-border);
    border-radius: 999px;
}
"""


def build_theme_css(theme: Theme) -> str:
    """Build the full style block for a theme.

    Only the CSS variables change between themes; component rules are shared.
    """

    variables = f"""
:root {{
    --pybi-bg: {theme.background};
    --pybi-surface: {theme.surface};
    --pybi-surface-alt: {theme.surface_alt};
    --pybi-border: {theme.border};
    --pybi-shadow: {theme.shadow};
    --pybi-text: {theme.text};
    --pybi-muted: {theme.muted};
    --pybi-primary: {theme.primary};
    --pybi-primary-hover: {theme.primary_hover};
    --pybi-primary-text: {theme.primary_text};
    --pybi-input-bg: {theme.input_bg};
    --pybi-sidebar: {theme.sidebar};
    --pybi-sidebar-text: {theme.sidebar_text};
    --pybi-sidebar-muted: {theme.sidebar_muted};
    --pybi-sidebar-active: {theme.sidebar_active};
    --pybi-sidebar-border: {theme.sidebar_border};
    --pybi-info: {theme.info};
    --pybi-success: {theme.success};
    --pybi-warning: {theme.warning};
    --pybi-error: {theme.error};
}}
"""

    return f"<style>{variables}{_COMPONENT_CSS}</style>"


def apply_theme(name: str | None = None) -> Theme:
    """Inject the selected theme into the current Streamlit page.

    The resolved theme is returned so callers (and tests) can inspect which
    theme was used, including the safe Navy Blue fallback.
    """

    theme = get_theme(name)
    # Style-only HTML is sent to Streamlit's event container, so it does not
    # occupy space in the page and is never shown as literal markup.
    st.html(build_theme_css(theme))
    return theme
