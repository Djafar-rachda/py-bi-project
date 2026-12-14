"""PyBI Studio - Streamlit application entry point."""

from __future__ import annotations

import streamlit as st

from pybi.ui.components import render_sidebar_brand, render_sidebar_spacer
from pybi.ui.i18n import LANGUAGE_KEY, LANGUAGE_OPTIONS, t
from pybi.ui.pages.cleaning import render_cleaning_page
from pybi.ui.pages.dashboard import render_dashboard_page
from pybi.ui.pages.explorer import render_explorer_page
from pybi.ui.pages.import_profiling import render_import_profiling_page
from pybi.ui.pages.ml_studio import render_ml_studio_page
from pybi.ui.pages.report_builder import render_report_builder_page
from pybi.ui.pages.visualization import render_visualization_page
from pybi.ui.pages.welcome import render_welcome_page
from pybi.ui.state import init_session_state
from pybi.ui.theme import DEFAULT_THEME, THEME_OPTIONS, apply_theme


PAGES = {
    "Welcome": render_welcome_page,
    "Data Import & Profiling": render_import_profiling_page,
    "Data Cleaning & Transformation": render_cleaning_page,
    "Data Explorer": render_explorer_page,
    "Data Visualization": render_visualization_page,
    "Dashboard & KPIs": render_dashboard_page,
    "Report Builder": render_report_builder_page,
    "Machine Learning Studio": render_ml_studio_page,
}


def main() -> None:
    """Configure and render the PyBI Studio application shell."""

    st.set_page_config(page_title="PyBI Studio", page_icon="◧", layout="wide")

    init_session_state()
    apply_theme(st.session_state.get("ui_theme", DEFAULT_THEME))

    with st.sidebar:
        render_sidebar_brand()
        st.html(f'<div class="pybi-nav-label">{t("Workspace")}</div>')
        # Label stays "Navigation" so assistive tech and tests can find it.
        selected_page = st.radio(
            "Navigation",
            list(PAGES.keys()),
            format_func=t,
            label_visibility="collapsed",
            key="navigation",
        )
        st.session_state["current_page"] = selected_page

        render_sidebar_spacer()
        st.selectbox(
            "Theme",
            options=THEME_OPTIONS,
            key="ui_theme",
            help=t("Appearance of the whole workspace."),
        )
        st.selectbox(
            "Language",
            options=list(LANGUAGE_OPTIONS),
            key=LANGUAGE_KEY,
            help=t("Interface language."),
        )

    # Each page owns its own header, so no repeated welcome block is rendered.
    PAGES[selected_page]()


if __name__ == "__main__":
    main()
