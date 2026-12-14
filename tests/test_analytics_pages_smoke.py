"""End-to-end AppTest coverage for the P5–P8 analytics pages.

These tests exercise the real Streamlit script and verify that every new page
renders, that charts are produced, and that the report/ML workflows complete
without exceptions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
IMPORT_PAGE = "Data Import & Profiling"


def _dataset() -> bytes:
    rng = np.random.default_rng(4)
    n = 60
    frame = pd.DataFrame(
        {
            "region": rng.choice(["North", "South", "East"], n),
            "product": rng.choice(["Widget", "Gadget"], n),
            "units": rng.integers(1, 25, n),
            "price": rng.normal(20, 4, n).round(2),
            "order_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
    frame["revenue"] = frame["units"] * frame["price"]
    frame["churn"] = np.where(frame["revenue"] > frame["revenue"].median(), "yes", "no")
    return frame.to_csv(index=False).encode("utf-8")


def _app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=180)
    app.run()
    [r for r in app.radio if r.label == "Navigation"][0].set_value(IMPORT_PAGE).run()
    app.get("file_uploader")[0].upload(
        "integration.csv", _dataset(), "text/csv"
    ).run()
    [b for b in app.button if b.key == "load_dataset_button"][0].click().run()
    return app


def _go(app: AppTest, page: str) -> None:
    [r for r in app.radio if r.label == "Navigation"][0].set_value(page).run()


@pytest.mark.parametrize(
    "page",
    [
        "Data Visualization",
        "Dashboard & KPIs",
        "Report Builder",
        "Machine Learning Studio",
    ],
)
def test_new_pages_render_without_exceptions(page: str) -> None:
    app = _app()
    _go(app, page)
    assert not app.exception
    assert app.session_state["dataset"] is not None


def test_visualization_page_draws_chart() -> None:
    app = _app()
    _go(app, "Data Visualization")
    assert not app.exception
    assert app.get("plotly_chart")


def test_dashboard_page_draws_kpis_and_visuals() -> None:
    app = _app()
    # Data Visualization creates/seeds the charts; Dashboard presents them automatically.
    _go(app, "Data Visualization")
    _go(app, "Dashboard & KPIs")
    assert not app.exception
    assert app.metric
    assert app.get("plotly_chart")


def test_dashboard_auto_kpis_and_empty_state() -> None:
    app = _app()
    _go(app, "Dashboard & KPIs")
    assert not app.exception
    assert len(app.metric) >= 4
    assert not app.get("plotly_chart")
    assert any("No charts are included yet" in str(item.value) for item in app.info)


def test_dashboard_optional_filters_update_results() -> None:
    app = _app()
    _go(app, "Dashboard & KPIs")
    before = int(app.metric[1].value.replace(",", ""))
    app.multiselect(key="dashboard_filter_columns").set_value(["region"]).run()
    app.multiselect(key="dashboard_filter_cat::region").set_value(["North"]).run()
    assert not app.exception
    after = int(app.metric[1].value.replace(",", ""))
    assert 0 < after < before


def test_report_builder_generates_html_and_pdf() -> None:
    app = _app()
    _go(app, "Report Builder")
    [b for b in app.button if b.key == "report_generate"][0].click().run()
    assert not app.exception
    downloads = {b.label for b in app.get("download_button")}
    assert any("HTML" in label for label in downloads)
    assert any("PDF" in label for label in downloads)


def test_ml_studio_trains_and_records_experiment() -> None:
    app = _app()
    _go(app, "Machine Learning Studio")
    assert not app.exception
    [b for b in app.button if b.key == "ml_train_button"][0].click().run()
    assert not app.exception
    result = app.session_state.get("ml_result")
    assert result is not None and result.ok
    assert app.metric
    assert app.session_state.get("model_bundle") is not None
    assert len(app.session_state.get("ml_history", ())) == 1
    assert not app.error
