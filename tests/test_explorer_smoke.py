"""Headless UI tests for the P4 Data Explorer page."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
EXPLORER_PAGE = "Data Explorer"
CLEANING_PAGE = "Data Cleaning & Transformation"
IMPORT_PAGE = "Data Import & Profiling"

CSV_CONTENT = (
    b"ref,category,score,flag,recorded\n"
    b"A01,alpha,10,true,2024-01-01\n"
    b"A02,beta,20,false,2024-01-02\n"
    b"A03,alpha,,true,2024-01-03\n"
    b"A04,gamma,40,false,2024-01-04\n"
    b"A05,beta,50,true,2024-01-05\n"
)
OTHER_CSV = b"station,reading\nalpha,21.5\nbeta,19.8\n"


def _large_csv(rows: int = 120) -> bytes:
    lines = ["id,city,score"]
    for index in range(1, rows + 1):
        city = "North" if index % 2 else "South"
        lines.append(f"{index},{city},{index}.0")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _run_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    _go_to(app, IMPORT_PAGE)
    return app


def _navigation_radio(app: AppTest):
    return [radio for radio in app.radio if radio.label == "Navigation"][0]


def _go_to(app: AppTest, page: str) -> None:
    _navigation_radio(app).set_value(page).run()


def _upload_and_load(app: AppTest, filename: str, content: bytes) -> None:
    _go_to(app, IMPORT_PAGE)
    app.get("file_uploader")[0].upload(filename, content, "text/csv").run()
    [button for button in app.button if button.key == "load_dataset_button"][0].click().run()


def _button(app: AppTest, key: str):
    return [button for button in app.button if button.key == key][0]


def _widget(app: AppTest, kind: str, key: str):
    return [widget for widget in getattr(app, kind) if widget.key == key][0]


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def _captions(app: AppTest) -> str:
    return "\n".join(caption.value for caption in app.caption)


def _apply_missing_row_removal(app: AppTest) -> None:
    prefix = f"cleaning_{app.session_state['dataset'].fingerprint[:8]}"
    column_digest = hashlib.sha1("score".encode("utf-8")).hexdigest()[:10]
    _widget(
        app, "selectbox", f"{prefix}_missing_action_{column_digest}"
    ).set_value("Remove rows").run()
    _button(app, f"{prefix}_missing_plan_preview").click().run()
    _button(app, "cleaning_apply_operation").click().run()


def test_explorer_empty_state_without_dataset():
    app = _run_app()
    _go_to(app, EXPLORER_PAGE)

    assert not app.exception
    assert any("Load a CSV or XLSX" in info.value for info in app.info)
    assert not app.dataframe
    assert not app.metric


def test_explorer_renders_status_metrics_table_and_export():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    assert not app.exception
    assert _metrics(app) == {
        "Total rows": "5",
        "Total columns": "5",
        "Filtered rows": "5",
        "Active filters": "0",
    }
    assert app.dataframe[0].value.shape == (5, 5)
    assert "records.csv" in _captions(app)
    assert "Original dataset" in _captions(app)
    assert _button(app, "explorer_prepare_export").label == "Prepare CSV export"
    assert _widget(app, "selectbox", "explorer_sort_column") is not None
    assert _widget(app, "selectbox", "explorer_page_size") is not None
    assert "Filters" in [expander.label for expander in app.expander]


def test_ui_export_prepare_download_and_staleness():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    _button(app, "explorer_prepare_export").click().run()
    assert not app.exception
    downloads = app.get("download_button")
    assert [button.label for button in downloads] == ["Download CSV"]
    assert "records_explored.csv" in _captions(app)
    assert "5 rows" in _captions(app)

    # Changing the view marks the prepared export stale instead of reusing it.
    _widget(app, "text_input", "explorer_search").set_value("alpha").run()
    assert not app.get("download_button")
    assert any("view changed" in info.value for info in app.info)

    _button(app, "explorer_prepare_export").click().run()
    assert "2 rows" in _captions(app)


def test_ui_search_and_clear_search():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    _widget(app, "text_input", "explorer_search").set_value("ALPHA").run()
    assert _metrics(app)["Filtered rows"] == "2"
    assert _metrics(app)["Active filters"] == "1"
    assert app.dataframe[0].value.shape == (2, 5)

    _button(app, "explorer_clear_search").click().run()
    assert _metrics(app)["Filtered rows"] == "5"
    assert _metrics(app)["Active filters"] == "0"
    assert _widget(app, "text_input", "explorer_search").value == ""


def test_ui_filters_combine_and_reset_keeps_dataset():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    # Add filter: category equals alpha
    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_0").set_value("category").run()
    _widget(app, "selectbox", "explorer_rule_cond_0").set_value("equals").run()
    _widget(app, "selectbox", "explorer_rule_sel_0").set_value("alpha").run()
    assert _metrics(app)["Filtered rows"] == "2"
    assert "Filters (1 active)" in [expander.label for expander in app.expander]

    # Add second filter: score greater than 15 (AND)
    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_1").set_value("score").run()
    _widget(app, "selectbox", "explorer_rule_cond_1").set_value("greater_than").run()
    _widget(app, "number_input", "explorer_rule_v_1").set_value(15).run()
    assert _metrics(app)["Filtered rows"] == "0"  # alpha rows have scores 10 and missing
    assert _metrics(app)["Active filters"] == "2"

    _button(app, "explorer_reset_filters").click().run()
    assert _metrics(app)["Filtered rows"] == "5"

    # Rebuild filters using the builder
    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_0").set_value("category").run()
    _widget(app, "selectbox", "explorer_rule_cond_0").set_value("equals").run()
    _widget(app, "selectbox", "explorer_rule_sel_0").set_value("beta").run()
    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_1").set_value("recorded").run()
    _widget(app, "selectbox", "explorer_rule_cond_1").set_value("between").run()
    _widget(app, "date_input", "explorer_rule_d1_1").set_value(date(2024, 1, 2)).run()
    _widget(app, "date_input", "explorer_rule_d2_1").set_value(date(2024, 1, 4)).run()
    assert _metrics(app)["Filtered rows"] == "1"
    assert _metrics(app)["Active filters"] == "2"

    _button(app, "explorer_reset_filters").click().run()
    assert not app.exception
    assert _metrics(app)["Filtered rows"] == "5"
    assert _metrics(app)["Active filters"] == "0"
    assert len(app.session_state["dataset"].dataframe) == 5
    assert app.session_state.get("explorer_filter_rules", []) == []


def test_ui_sorting_visible_columns_and_export_option():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    _widget(app, "selectbox", "explorer_sort_column").set_value("score").run()
    _widget(app, "radio", "explorer_sort_direction").set_value("Descending").run()
    scores = app.dataframe[0].value["score"].tolist()
    assert scores[:4] == [50.0, 40.0, 20.0, 10.0]
    assert "sorted by: score (descending)" in _captions(app)

    _widget(app, "multiselect", "explorer_visible_columns").set_value(
        ["ref", "category"]
    ).run()
    assert list(app.dataframe[0].value.columns) == ["ref", "category"]

    _widget(app, "checkbox", "explorer_export_visible_only").check().run()
    assert "2 columns" in _captions(app)
    _button(app, "explorer_prepare_export").click().run()
    assert "records_explored.csv" in _captions(app)
    assert "2 columns" in _captions(app)


def test_ui_pagination_windows_and_clamping():
    app = _run_app()
    _upload_and_load(app, "large.csv", _large_csv())
    _go_to(app, EXPLORER_PAGE)

    assert app.dataframe[0].value.shape == (100, 3)
    assert "Showing 1–100 of 120 matching rows" in _captions(app)

    _button(app, "explorer_next_page").click().run()
    assert app.dataframe[0].value.shape == (20, 3)
    assert "Showing 101–120 of 120 matching rows" in _captions(app)
    assert _button(app, "explorer_next_page").disabled

    _button(app, "explorer_previous_page").click().run()
    assert "Showing 1–100 of 120 matching rows" in _captions(app)

    _widget(app, "selectbox", "explorer_page_size").set_value(50).run()
    assert "Showing 1–50 of 120 matching rows" in _captions(app)
    _button(app, "explorer_next_page").click().run()
    _button(app, "explorer_next_page").click().run()
    assert "Showing 101–120 of 120 matching rows" in _captions(app)

    # A search shrinks the result set; the stale page number must clamp.
    _widget(app, "text_input", "explorer_search").set_value("North").run()
    assert _metrics(app)["Filtered rows"] == "60"
    assert "Showing 51–60 of 60 matching rows" in _captions(app)
    markdown = "\n".join(element.value for element in app.get("markdown"))
    assert "Page 2 of 2" in markdown


def test_ui_explores_working_copy_after_cleaning_and_resets_stale_state():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)
    _widget(app, "text_input", "explorer_search").set_value("alpha").run()
    assert _metrics(app)["Filtered rows"] == "2"

    _go_to(app, CLEANING_PAGE)
    _apply_missing_row_removal(app)
    assert len(app.session_state["cleaning_session"].working_dataframe) == 4

    _go_to(app, EXPLORER_PAGE)
    assert not app.exception
    assert "Working dataset (after cleaning)" in _captions(app)
    assert _metrics(app)["Total rows"] == "4"
    # The source changed, so the stale search was invalidated.
    assert _widget(app, "text_input", "explorer_search").value == ""
    assert _metrics(app)["Filtered rows"] == "4"

    # Resetting P3 returns the explorer to the original dataset.
    _go_to(app, CLEANING_PAGE)
    _widget(app, "checkbox", "cleaning_reset_confirm").check().run()
    _button(app, "cleaning_reset_button").click().run()
    _go_to(app, EXPLORER_PAGE)
    assert "Original dataset (no cleaning applied)" in _captions(app)
    assert _metrics(app)["Total rows"] == "5"


def test_ui_replacing_dataset_resets_explorer_state():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)
    _widget(app, "text_input", "explorer_search").set_value("alpha").run()
    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_0").set_value("category").run()
    _widget(app, "selectbox", "explorer_rule_cond_0").set_value("equals").run()
    _widget(app, "selectbox", "explorer_rule_sel_0").set_value("beta").run()
    assert app.session_state["explorer_filter_rules"]

    _upload_and_load(app, "sensors.csv", OTHER_CSV)
    _go_to(app, EXPLORER_PAGE)

    assert not app.exception
    assert _metrics(app)["Total rows"] == "2"
    assert _metrics(app)["Total columns"] == "2"
    assert _widget(app, "text_input", "explorer_search").value == ""
    assert app.session_state["explorer_filter_rules"] == []
    assert app.dataframe[0].value.shape == (2, 2)
    assert "sensors.csv" in _captions(app)


def test_ui_explicit_source_selector_switches_original_and_cleaned():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    # Without cleaning there is nothing to compare, so no source radio exists.
    assert not [radio for radio in app.radio if radio.key == "explorer_source"]

    _go_to(app, CLEANING_PAGE)
    _apply_missing_row_removal(app)
    _go_to(app, EXPLORER_PAGE)

    radio = _widget(app, "radio", "explorer_source")
    assert radio.value == "cleaned"
    assert _metrics(app)["Total rows"] == "4"
    assert "Working dataset (after cleaning)" in _captions(app)

    _widget(app, "radio", "explorer_source").set_value("original").run()
    assert not app.exception
    assert _metrics(app)["Total rows"] == "5"
    assert "Original dataset (no cleaning applied)" in _captions(app)

    _widget(app, "radio", "explorer_source").set_value("cleaned").run()
    assert _metrics(app)["Total rows"] == "4"


def test_ui_missing_value_filters_and_active_summary():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_0").set_value("score").run()
    _widget(app, "selectbox", "explorer_rule_cond_0").set_value("is_missing").run()
    assert _metrics(app)["Filtered rows"] == "1"
    assert _metrics(app)["Active filters"] == "1"
    assert "score is missing" in _captions(app)

    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_1").set_value("score").run()
    _widget(app, "selectbox", "explorer_rule_cond_1").set_value("is_not_missing").run()
    assert _metrics(app)["Filtered rows"] == "0"
    assert _metrics(app)["Active filters"] == "2"

    # remove the first filter (is missing) -> only is_not_missing remains
    _button(app, "explorer_rule_remove_0").click().run()
    assert _metrics(app)["Filtered rows"] == "4"
    assert _metrics(app)["Active filters"] == "1"


def test_ui_rule_removal_and_clear_all_keep_dataset():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    _widget(app, "text_input", "explorer_search").set_value("alpha").run()
    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_0").set_value("category").run()
    _widget(app, "selectbox", "explorer_rule_cond_0").set_value("equals").run()
    _widget(app, "selectbox", "explorer_rule_sel_0").set_value("alpha").run()
    assert _metrics(app)["Active filters"] == "2"

    # Removing one rule keeps the search and the source data unchanged.
    _button(app, "explorer_rule_remove_0").click().run()
    assert _widget(app, "text_input", "explorer_search").value == "alpha"
    assert _metrics(app)["Filtered rows"] == "2"
    assert _metrics(app)["Active filters"] == "1"
    assert _metrics(app)["Total rows"] == "5"

    # Clear all rules, then reset the search without changing the dataset.
    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_0").set_value("category").run()
    _widget(app, "selectbox", "explorer_rule_cond_0").set_value("equals").run()
    _widget(app, "selectbox", "explorer_rule_sel_0").set_value("beta").run()
    _button(app, "explorer_clear_all_filters").click().run()
    assert app.session_state["explorer_filter_rules"] == []
    assert _metrics(app)["Active filters"] == "1"
    assert _metrics(app)["Filtered rows"] == "2"

    _button(app, "explorer_reset_filters").click().run()
    assert _metrics(app)["Filtered rows"] == "5"
    assert _metrics(app)["Active filters"] == "0"
    assert _metrics(app)["Total rows"] == "5"


def test_ui_column_summary_toggle_shows_filtered_statistics():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)
    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_0").set_value("category").run()
    _widget(app, "selectbox", "explorer_rule_cond_0").set_value("equals").run()
    _widget(app, "selectbox", "explorer_rule_sel_0").set_value("alpha").run()

    _widget(app, "toggle", "explorer_show_column_summary").set_value(True).run()
    assert not app.exception
    summaries = [
        frame.value for frame in app.dataframe if "Column" in frame.value.columns
    ]
    assert len(summaries) == 1
    summary = summaries[0].set_index("Column")
    assert summary.loc["score", "Non-missing"] == 1
    assert summary.loc["score", "Missing"] == 1
    assert summary.loc["score", "Min"] == "10"
    assert "Statistics use all 2 matching rows" in _captions(app)


def test_ui_searchable_categorical_filter_narrows_values():
    app = _run_app()
    _upload_and_load(app, "records.csv", CSV_CONTENT)
    _go_to(app, EXPLORER_PAGE)

    _button(app, "explorer_add_filter").click().run()
    _widget(app, "selectbox", "explorer_rule_col_0").set_value("category").run()
    _widget(app, "selectbox", "explorer_rule_cond_0").set_value("contains").run()
    _widget(app, "text_input", "explorer_rule_contains_0").set_value("gam").run()
    assert _metrics(app)["Filtered rows"] == "1"
    assert _metrics(app)["Active filters"] == "1"
