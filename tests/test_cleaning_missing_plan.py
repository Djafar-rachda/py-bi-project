"""Tests for the generic per-column missing-value cleaning workflow (P3).

The workflow has three layers:

- ``describe_missing_columns`` detects affected columns and the actions that are
  valid for each one;
- ``run_operation`` with ``KIND_MISSING_COLUMNS`` applies an independent plan
  and reports real per-column before/after values;
- the cleaning service previews, applies, cancels, and resets plans without
  touching the imported original dataset.

The tests deliberately use arbitrary column names and several data types so a
regression cannot hide behind a fixed dataset shape.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pybi.data.cleaning import (
    KIND_MISSING_COLUMNS,
    build_before_rows,
    build_preview_rows,
    describe_missing_columns,
    run_operation,
)
from pybi.models.cleaning import (
    CleaningOperation,
    ColumnMissingAction,
    MissingColumnInfo,
)
from pybi.models.dataset import DataType
from pybi.services.cleaning_service import (
    apply_preview,
    cancel_preview,
    get_cleaning_session,
    get_notice,
    get_working_dataframe,
    preview_operation,
    reset_cleaning,
)
from pybi.services.dataset_service import load_into_state


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
IMPORT_PAGE = "Data Import & Profiling"
CLEANING_PAGE = "Data Cleaning & Transformation"

CSV_CONTENT = (
    b"ref,amount,region,active\n"
    b"a,10,A,true\n"
    b"b,,B,\n"
    b"c,30,,false\n"
    b"d,40,B,true\n"
)
COMPLETE_CSV = b"station,reading\nalpha,21.5\nbeta,19.8\n"


def _plan(plan) -> CleaningOperation:
    return CleaningOperation(KIND_MISSING_COLUMNS, {"plan": plan})


def _actions(info: MissingColumnInfo) -> list[ColumnMissingAction]:
    return list(info.actions)


def _frame() -> pd.DataFrame:
    """A dataset with several affected columns and unrelated complete columns."""

    return pd.DataFrame(
        {
            "amount": [10.0, np.inf, np.nan, 40.0, 50.0],
            "region": ["A", "B", None, "B", "B"],
            "active": [True, None, True, False, True],
            "note": [None, "x", "y", None, "z"],
            "dropme": ["ok", "ok", "ok", None, "ok"],
            "untouched": [1, 2, 3, 4, 5],
        }
    )


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def test_detection_is_generic_and_lists_only_affected_columns():
    infos = describe_missing_columns(_frame())

    assert [info.name for info in infos] == [
        "amount",
        "region",
        "active",
        "note",
        "dropme",
    ]
    by_name = {info.name: info for info in infos}

    assert by_name["amount"].detected_type is DataType.NUMERIC
    assert by_name["region"].detected_type is DataType.CATEGORICAL
    assert by_name["active"].detected_type is DataType.BOOLEAN
    assert by_name["note"].detected_type is DataType.CATEGORICAL

    assert by_name["amount"].missing_count == 1
    assert by_name["note"].missing_count == 2
    assert by_name["amount"].row_count == 5
    assert by_name["note"].missing_percentage == pytest.approx(40.0)

    assert ColumnMissingAction.MEAN in by_name["amount"].actions
    assert ColumnMissingAction.MEDIAN in by_name["amount"].actions
    assert ColumnMissingAction.MEAN not in by_name["region"].actions
    assert ColumnMissingAction.MODE in by_name["region"].actions
    assert ColumnMissingAction.MODE in by_name["active"].actions
    assert all(info.actions[0] is ColumnMissingAction.KEEP for info in infos)


def test_detection_returns_nothing_when_nothing_is_missing():
    assert describe_missing_columns(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})) == ()
    assert describe_missing_columns(pd.DataFrame({"a": []})) == ()
    assert describe_missing_columns(pd.DataFrame()) == ()


def test_all_missing_columns_only_offer_constant_or_removal():
    frame = pd.DataFrame(
        {
            "numeric_empty": [np.nan, np.nan, np.nan],
            "text_empty": [None, None, None],
        }
    )
    infos = describe_missing_columns(frame)
    by_name = {info.name: info for info in infos}

    assert _actions(by_name["numeric_empty"]) == [
        ColumnMissingAction.KEEP,
        ColumnMissingAction.REMOVE_ROWS,
        ColumnMissingAction.CONSTANT,
    ]
    assert _actions(by_name["text_empty"]) == [
        ColumnMissingAction.KEEP,
        ColumnMissingAction.REMOVE_ROWS,
        ColumnMissingAction.CONSTANT,
    ]


def test_numeric_mode_is_offered_only_when_it_is_meaningful():
    discrete = pd.DataFrame({"code": [1, 2, 2, 3, None]})
    continuous = pd.DataFrame({"reading": np.linspace(0.1, 100.5, 400)})
    continuous.loc[3, "reading"] = np.nan

    discrete_info = describe_missing_columns(discrete)[0]
    continuous_info = describe_missing_columns(continuous)[0]

    assert ColumnMissingAction.MODE in discrete_info.actions
    assert ColumnMissingAction.MEAN in continuous_info.actions
    assert ColumnMissingAction.MEDIAN in continuous_info.actions
    assert ColumnMissingAction.MODE not in continuous_info.actions


# ---------------------------------------------------------------------------
# Applying one independent action per column
# ---------------------------------------------------------------------------


def test_independent_methods_per_column_apply_together():
    frame = _frame()
    operation = _plan(
        {
            "amount": {"action": ColumnMissingAction.MEAN},
            "region": {"action": ColumnMissingAction.MODE},
            "active": {"action": ColumnMissingAction.MODE},
            "note": {"action": ColumnMissingAction.REMOVE_ROWS},
            "dropme": {"action": ColumnMissingAction.REMOVE_ROWS},
        }
    )

    result = run_operation(frame, operation)

    assert result.ok is True
    assert result.dataframe is not None
    after = result.dataframe
    # note is missing in row 0, dropme in row 3: the union is removed first.
    assert after.index.tolist() == [1, 2, 4]
    # Row 1 holds +inf, row 2 is missing: only 50.0 is a finite observation.
    assert after.loc[2, "amount"] == pytest.approx(50.0)
    assert after.loc[2, "region"] == "B"
    assert bool(after.loc[1, "active"]) is True
    assert after.isna().to_numpy().sum() == 0

    assert result.summary is not None
    assert result.summary.rows_before == 5
    assert result.summary.rows_after == 3
    assert result.summary.columns_before == result.summary.columns_after == 6
    assert result.summary.missing_before == 6
    assert result.summary.missing_after == 0
    assert result.summary.affected_count == 5  # 2 removed rows + 3 filled cells
    assert result.summary.changed_columns == (
        "amount",
        "region",
        "active",
        "note",
        "dropme",
    )

    changes = {change.column: change for change in result.column_changes}
    assert changes["amount"].missing_before == 1
    assert changes["amount"].missing_after == 0
    assert changes["amount"].affected_cells == 1
    assert changes["amount"].examples == (("missing", "50.0"),)
    assert changes["note"].affected_cells == 2
    assert changes["dropme"].affected_cells == 1
    assert changes["active"].missing_before == 1
    assert changes["active"].missing_after == 0
    assert changes["active"].affected_cells == 1

    combined = " ".join(result.warnings)
    assert "non-finite" in combined
    assert "40%" in combined  # row-removal risk warning
    # The input DataFrame is never mutated.
    assert frame["amount"].isna().sum() == 1
    assert frame["note"].isna().sum() == 2


def test_mean_and_median_ignore_missing_and_non_finite_values():
    frame = pd.DataFrame({"x": [1.0, np.inf, -np.inf, np.nan, 3.0, 5.0]})

    mean_result = run_operation(
        frame, _plan({"x": {"action": ColumnMissingAction.MEAN}})
    )
    median_result = run_operation(
        frame, _plan({"x": {"action": ColumnMissingAction.MEDIAN}})
    )

    assert mean_result.ok is True
    assert mean_result.dataframe is not None
    assert mean_result.dataframe.loc[3, "x"] == pytest.approx(3.0)  # (1 + 3 + 5) / 3
    assert any("2 non-finite" in warning for warning in mean_result.warnings)

    assert median_result.ok is True
    assert median_result.dataframe is not None
    assert median_result.dataframe.loc[3, "x"] == pytest.approx(3.0)


def test_nullable_numeric_dtypes_are_supported():
    frame = pd.DataFrame(
        {"value": pd.array([1.0, pd.NA, 3.0, np.inf], dtype="Float64")}
    )

    result = run_operation(
        frame, _plan({"value": {"action": ColumnMissingAction.MEAN}})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.loc[1, "value"] == pytest.approx(2.0)
    assert str(result.dataframe["value"].dtype) == "Float64"


def test_mode_tie_uses_the_smallest_value_and_warns():
    frame = pd.DataFrame({"label": ["b", "a", None, "b", "a"]})

    result = run_operation(
        frame, _plan({"label": {"action": ColumnMissingAction.MODE}})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.loc[2, "label"] == "a"
    assert any("tie" in warning.lower() for warning in result.warnings)


def test_mode_tie_with_mixed_types_falls_back_to_text_order():
    frame = pd.DataFrame({"mixed": [1, "a", None, 1, "a"]}, dtype=object)

    result = run_operation(
        frame, _plan({"mixed": {"action": ColumnMissingAction.MODE}})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.loc[2, "mixed"] == 1


def test_row_removal_happens_before_imputation_statistics():
    frame = pd.DataFrame(
        {"x": [1.0, np.nan, 100.0], "flag": [None, "ok", "ok"]}
    )

    result = run_operation(
        frame,
        _plan(
            {
                "x": {"action": ColumnMissingAction.MEAN},
                "flag": {"action": ColumnMissingAction.REMOVE_ROWS},
            }
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.index.tolist() == [1, 2]
    # Mean is computed after row removal: 100.0, not (1 + 100) / 2.
    assert result.dataframe.loc[1, "x"] == pytest.approx(100.0)


def test_constant_values_are_validated_against_each_column_type():
    frame = pd.DataFrame(
        {
            "number": [1.0, None, 3.0],
            "flag": [True, None, False],
            "label": ["x", None, "y"],
            "when": pd.to_datetime(["2024-01-01", None, "2024-01-03"]),
        }
    )

    result = run_operation(
        frame,
        _plan(
            {
                "number": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "2.5",
                },
                "flag": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "false",
                },
                "label": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "Unknown",
                },
                "when": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "2024-06-01",
                },
            }
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.loc[1, "number"] == pytest.approx(2.5)
    assert bool(result.dataframe.loc[1, "flag"]) is False
    assert result.dataframe.loc[1, "label"] == "Unknown"
    assert result.dataframe.loc[1, "when"] == pd.Timestamp("2024-06-01")


def test_timezone_aware_datetime_constant_stays_timezone_aware():
    frame = pd.DataFrame(
        {
            "when": pd.to_datetime(
                ["2024-01-01", None, "2024-01-03"]
            ).tz_localize("UTC")
        }
    )

    result = run_operation(
        frame,
        _plan(
            {
                "when": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "2024-06-01",
                }
            }
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert str(result.dataframe["when"].dtype) == "datetime64[us, UTC]"
    assert result.dataframe.loc[1, "when"] == pd.Timestamp(
        "2024-06-01", tz="UTC"
    )


def test_keep_only_plan_is_a_safe_no_op():
    frame = pd.DataFrame({"x": [1.0, None, 3.0]})

    result = run_operation(frame, _plan({"x": {"action": ColumnMissingAction.KEEP}}))

    assert result.ok is True
    assert result.summary is not None
    assert result.summary.affected_count == 0
    assert result.summary.changed is False
    pd.testing.assert_frame_equal(result.dataframe, frame)


def test_plan_accepts_action_values_and_string_column_keys():
    frame = pd.DataFrame({"value": [1.0, None, 3.0, 5.0]})

    result = run_operation(
        frame, _plan({"value": ColumnMissingAction.MEDIAN.value})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.loc[1, "value"] == pytest.approx(3.0)


def test_row_removal_warns_when_too_much_data_would_be_lost():
    frame = pd.DataFrame({"x": [1.0, None, None, 4.0]})

    result = run_operation(
        frame, _plan({"x": {"action": ColumnMissingAction.REMOVE_ROWS}})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert len(result.dataframe) == 2
    assert any("50%" in warning for warning in result.warnings)

    empty_result = run_operation(
        pd.DataFrame({"x": [None, None, None]}),
        _plan({"x": {"action": ColumnMissingAction.REMOVE_ROWS}}),
    )

    assert empty_result.ok is True
    assert empty_result.dataframe is not None
    assert len(empty_result.dataframe) == 0
    assert any("Every row" in warning for warning in empty_result.warnings)


@pytest.mark.parametrize(
    "plan,expected_text",
    [
        ({}, "at least one"),
        (None, "at least one"),
        ("not a mapping", "at least one"),
        ({"absent": {"action": ColumnMissingAction.MEAN}}, "no longer available"),
        ({"region": {"action": "Explode"}}, "unknown column missing action"),
        ({"region": {"action": ColumnMissingAction.MEAN}}, "not available"),
        ({"numeric_empty": {"action": ColumnMissingAction.MEAN}}, "not available"),
        ({"nonfinite": {"action": ColumnMissingAction.MEAN}}, "no finite"),
        ({"nonfinite": {"action": ColumnMissingAction.MODE}}, "no finite"),
        ({"numeric_empty": {"action": ColumnMissingAction.MODE}}, "no values"),
        ({"reading": {"action": ColumnMissingAction.MODE}}, "too many distinct"),
        ({"x": {"action": ColumnMissingAction.CONSTANT, "constant": "abc"}}, "must be a number"),
        ({"flag": {"action": ColumnMissingAction.CONSTANT, "constant": "maybe"}}, "True or False"),
        ({"label": {"action": ColumnMissingAction.CONSTANT, "constant": None}}, "cannot be missing"),
        ({"label": {"action": ColumnMissingAction.CONSTANT, "constant": ["a"]}}, "single value"),
    ],
)
def test_invalid_plans_are_rejected_safely(plan, expected_text):
    length = 200
    frame = pd.DataFrame(
        {
            "x": [1.0, None] + [3.0] * (length - 2),
            "numeric_empty": [np.nan] * length,
            "nonfinite": [np.inf, -np.inf] + [np.nan] * (length - 2),
            "region": ["a", None] + ["b"] * (length - 2),
            "flag": [True, None] + [False] * (length - 2),
            "label": ["a", None] + ["b"] * (length - 2),
            "reading": [float(value) + 0.5 for value in range(length)],
        }
    )
    frame.loc[5, "reading"] = np.nan

    result = run_operation(frame, CleaningOperation(KIND_MISSING_COLUMNS, {"plan": plan}))

    assert result.ok is False
    assert result.dataframe is None
    assert result.summary is None
    assert expected_text.lower() in result.message.lower()


def test_duplicate_plan_entries_for_one_column_are_rejected():
    frame = pd.DataFrame({1: [1.0, None, 3.0]})

    result = run_operation(
        frame,
        CleaningOperation(
            KIND_MISSING_COLUMNS,
            {
                "plan": {
                    1: {"action": ColumnMissingAction.MEAN},
                    "1": {"action": ColumnMissingAction.MEDIAN},
                }
            },
        ),
    )

    assert result.ok is False
    assert "more than once" in result.message.lower()


# ---------------------------------------------------------------------------
# Preview helpers
# ---------------------------------------------------------------------------


def test_preview_helpers_pair_before_and_after_rows():
    before = pd.DataFrame(
        {"amount": [1.0, None, 3.0], "label": ["a", "b", "c"]}
    )
    result = run_operation(
        before, _plan({"amount": {"action": ColumnMissingAction.MEAN}})
    )
    assert result.dataframe is not None

    after_rows = build_preview_rows(before, result.dataframe, ["amount"])
    before_rows = build_before_rows(before, result.dataframe, ["amount"])

    assert before_rows is not None
    assert list(after_rows.index) == list(before_rows.index) == [1]
    assert after_rows.loc[1, "amount"] == pytest.approx(2.0)
    assert pd.isna(before_rows.loc[1, "amount"])


def test_preview_helpers_show_rows_removed_by_a_plan():
    before = pd.DataFrame(
        {"amount": [1.0, None, 3.0], "note": ["a", "b", None]}
    )
    result = run_operation(
        before, _plan({"note": {"action": ColumnMissingAction.REMOVE_ROWS}})
    )
    assert result.dataframe is not None

    before_rows = build_before_rows(before, result.dataframe, ["note"])

    assert before_rows is not None
    assert before_rows["note"].isna().any()
    assert build_before_rows(before, result.dataframe, ()) is None


# ---------------------------------------------------------------------------
# Service workflow: preview, apply, history, cancel, reset
# ---------------------------------------------------------------------------


@pytest.fixture
def state() -> dict:
    state: dict = {}
    load_into_state(state, CSV_CONTENT, "measurements.csv")
    return state


def _service_plan() -> CleaningOperation:
    return CleaningOperation(
        KIND_MISSING_COLUMNS,
        {
            "plan": {
                "amount": {"action": ColumnMissingAction.MEAN},
                "region": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "Unknown",
                },
                "active": {"action": ColumnMissingAction.MODE},
            }
        },
        description="Per-column missing plan",
    )


def test_preview_reports_real_per_column_results_without_changing_data(state):
    session = get_cleaning_session(state)
    original = session.working_dataframe.copy(deep=True)

    result = preview_operation(state, _service_plan())

    assert result.ok is True
    pd.testing.assert_frame_equal(session.working_dataframe, original)
    preview = state["cleaning_preview"]
    assert preview is not None
    assert preview.result.dataframe is None
    assert preview.result.summary is not None
    assert preview.result.summary.missing_before == 3
    assert preview.result.summary.missing_after == 0
    assert {change.column for change in preview.result.column_changes} == {
        "amount",
        "region",
        "active",
    }
    assert preview.before_rows is not None
    assert preview.preview_rows is not None
    assert preview.before_rows.isna().any(axis=None)
    assert not preview.preview_rows.isna().any(axis=None)
    assert get_notice(state)["kind"] == "info"
    assert session.history == ()


def test_apply_records_one_history_entry_and_updates_only_the_working_copy(state):
    dataset = state["dataset"]
    original_snapshot = dataset.dataframe.copy(deep=True)
    preview_operation(state, _service_plan())

    result = apply_preview(state)

    assert result.ok is True
    working = get_working_dataframe(state)
    assert working is not None
    assert working.isna().to_numpy().sum() == 0
    assert working.loc[1, "amount"] == pytest.approx(80.0 / 3.0)
    assert working.loc[2, "region"] == "Unknown"
    assert bool(working.loc[1, "active"]) is True

    updated = get_cleaning_session(state)
    assert len(updated.history) == 1
    record = updated.history[0]
    assert record.operation_name == "Missing values by column"
    assert record.description == "Per-column missing plan"
    assert record.columns == ("amount", "region", "active")
    assert record.parameters["plan"]["amount"]["action"] == "Fill with mean"
    assert record.summary.missing_before == 3
    assert record.summary.missing_after == 0
    assert state["cleaning_preview"] is None
    assert get_notice(state)["kind"] == "success"
    pd.testing.assert_frame_equal(dataset.dataframe, original_snapshot)


def test_apply_recomputes_on_the_current_working_copy(state):
    preview_operation(
        state,
        CleaningOperation(
            KIND_MISSING_COLUMNS,
            {
                "plan": {
                    "region": {
                        "action": ColumnMissingAction.CONSTANT,
                        "constant": "Unknown",
                    }
                }
            },
            description="First plan",
        ),
    )
    assert apply_preview(state).ok is True
    first = get_working_dataframe(state)
    assert first is not None
    assert first.loc[2, "region"] == "Unknown"
    assert pd.isna(first.loc[1, "amount"])
    first_snapshot = first.copy(deep=True)

    preview_operation(
        state,
        CleaningOperation(
            KIND_MISSING_COLUMNS,
            {"plan": {"amount": {"action": ColumnMissingAction.MEAN}}},
            description="Second plan",
        ),
    )
    assert apply_preview(state).ok is True

    second_working = get_working_dataframe(state)
    assert second_working is not None
    assert second_working.loc[1, "amount"] == pytest.approx(80.0 / 3.0)
    # The earlier imputations remain in place.
    assert second_working.loc[2, "region"] == "Unknown"
    assert len(get_cleaning_session(state).history) == 2
    assert pd.isna(first_snapshot.loc[1, "amount"])


def test_cancel_discards_a_plan_without_changing_data(state):
    original = get_cleaning_session(state).working_dataframe.copy(deep=True)
    preview_operation(state, _service_plan())

    cancel_preview(state)

    assert state["cleaning_preview"] is None
    pd.testing.assert_frame_equal(get_working_dataframe(state), original)
    assert get_cleaning_session(state).history == ()
    assert get_notice(state)["kind"] == "info"


def test_reset_restores_the_original_dataset_after_a_plan(state):
    original = state["dataset"].dataframe.copy(deep=True)
    preview_operation(state, _service_plan())
    assert apply_preview(state).ok is True

    assert reset_cleaning(state) is True

    pd.testing.assert_frame_equal(get_working_dataframe(state), original)
    pd.testing.assert_frame_equal(state["dataset"].dataframe, original)
    assert get_cleaning_session(state).history == ()
    assert state["cleaning_preview"] is None


def test_invalid_preview_keeps_the_working_copy_and_history_intact(state):
    session = get_cleaning_session(state)
    snapshot = session.working_dataframe.copy(deep=True)

    result = preview_operation(
        state,
        CleaningOperation(
            KIND_MISSING_COLUMNS,
            {"plan": {"absent": {"action": ColumnMissingAction.MEAN}}},
        ),
    )

    assert result.ok is False
    assert state["cleaning_preview"] is None
    pd.testing.assert_frame_equal(get_working_dataframe(state), snapshot)
    assert get_cleaning_session(state).history == ()
    assert get_notice(state)["kind"] == "error"


# ---------------------------------------------------------------------------
# Headless UI
# ---------------------------------------------------------------------------


def _run_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    _navigation_radio(app).set_value(IMPORT_PAGE).run()
    return app


def _navigation_radio(app: AppTest):
    return [radio for radio in app.radio if radio.label == "Navigation"][0]


def _upload_and_open_cleaning(app: AppTest) -> None:
    _navigation_radio(app).set_value(IMPORT_PAGE).run()
    app.get("file_uploader")[0].upload(
        "measurements.csv", CSV_CONTENT, "text/csv"
    ).run()
    [button for button in app.button if button.key == "load_dataset_button"][
        0
    ].click().run()
    _navigation_radio(app).set_value(CLEANING_PAGE).run()


def _prefix(app: AppTest) -> str:
    return f"cleaning_{app.session_state['dataset'].fingerprint[:8]}"


def _column_key(app: AppTest, purpose: str, column: str) -> str:
    digest = hashlib.sha1(column.encode("utf-8")).hexdigest()[:10]
    return f"{_prefix(app)}_{purpose}_{digest}"


def _widget(app: AppTest, collection: str, key: str):
    return [widget for widget in getattr(app, collection) if widget.key == key][0]


def test_ui_per_column_plan_preview_and_apply():
    app = _run_app()
    _upload_and_open_cleaning(app)

    assert not app.exception
    action_boxes = [box for box in app.selectbox if "missing_action" in box.key]
    assert len(action_boxes) == 3
    assert "Preview missing-value plan" in [button.label for button in app.button]

    _widget(app, "selectbox", _column_key(app, "missing_action", "amount")).set_value(
        "Fill with mean"
    )
    _widget(app, "selectbox", _column_key(app, "missing_action", "region")).set_value(
        "Fill with constant"
    )
    _widget(app, "selectbox", _column_key(app, "missing_action", "active")).set_value(
        "Fill with mode"
    )
    app.run()
    assert not app.exception

    _widget(app, "button", _prefix(app) + "_missing_plan_preview").click().run()

    assert not app.exception
    preview = app.session_state["cleaning_preview"]
    assert preview is not None
    assert preview.operation.kind == KIND_MISSING_COLUMNS
    assert preview.result.column_changes
    text = " ".join(
        [element.value for element in app.get("markdown")]
        + [element.value for element in app.get("caption")]
        + [element.value for element in app.get("metric")]
    )
    assert "Per-column results" in text
    assert "Representative before / after data" in text

    [button for button in app.button if button.key == "cleaning_apply_operation"][
        0
    ].click().run()

    assert not app.exception
    session = app.session_state["cleaning_session"]
    assert len(session.history) == 1
    assert session.history[0].operation_name == "Missing values by column"
    assert session.working_dataframe.isna().to_numpy().sum() == 0


def test_ui_reports_when_no_missing_values_remain():
    app = _run_app()
    _navigation_radio(app).set_value(IMPORT_PAGE).run()
    app.get("file_uploader")[0].upload(
        "complete.csv", COMPLETE_CSV, "text/csv"
    ).run()
    [button for button in app.button if button.key == "load_dataset_button"][
        0
    ].click().run()
    _navigation_radio(app).set_value(CLEANING_PAGE).run()

    assert not app.exception
    assert any(
        "No missing values were detected" in success.value
        for success in app.success
    )
    assert not [box for box in app.selectbox if "missing_action" in box.key]


def test_numeric_mode_ignores_non_finite_values():
    frame = pd.DataFrame({"x": [1.0, np.inf, np.inf, 2.0, np.nan]})

    result = run_operation(
        frame, _plan({"x": {"action": ColumnMissingAction.MODE}})
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.loc[4, "x"] == pytest.approx(1.0)
    assert any("non-finite" in warning for warning in result.warnings)
    assert any("tie" in warning.lower() for warning in result.warnings)


def test_nullable_integer_column_supports_non_integer_mean_and_constant():
    frame = pd.DataFrame({"count": pd.array([1, pd.NA, 4], dtype="Int64")})

    mean_result = run_operation(
        frame, _plan({"count": {"action": ColumnMissingAction.MEAN}})
    )
    const_result = run_operation(
        frame,
        _plan(
            {
                "count": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "2.5",
                }
            }
        ),
    )

    assert mean_result.ok is True
    assert mean_result.dataframe is not None
    assert mean_result.dataframe.loc[1, "count"] == pytest.approx(2.5)
    assert str(mean_result.dataframe["count"].dtype) == "Float64"
    assert any("changed dtype" in warning for warning in mean_result.warnings)

    assert const_result.ok is True
    assert const_result.dataframe is not None
    assert const_result.dataframe.loc[1, "count"] == pytest.approx(2.5)


def test_categorical_dtype_supports_new_constant_category():
    frame = pd.DataFrame({"tier": pd.Categorical(["gold", None, "silver"])})

    result = run_operation(
        frame,
        _plan(
            {
                "tier": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "Unknown",
                }
            }
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.loc[1, "tier"] == "Unknown"
    assert result.dataframe["tier"].isna().sum() == 0


def test_all_missing_float_column_accepts_text_constant():
    frame = pd.DataFrame({"empty": [np.nan, np.nan, np.nan], "keep": [1, 2, 3]})

    result = run_operation(
        frame,
        _plan(
            {
                "empty": {
                    "action": ColumnMissingAction.CONSTANT,
                    "constant": "Unknown",
                }
            }
        ),
    )

    assert result.ok is True
    assert result.dataframe is not None
    assert list(result.dataframe["empty"]) == ["Unknown", "Unknown", "Unknown"]


def test_ui_constant_inputs_invalid_error_cancel_and_reset():
    app = _run_app()
    _upload_and_open_cleaning(app)

    original_snapshot = app.session_state["dataset"].dataframe.copy(deep=True)

    # Invalid numeric constant produces a clear error and creates no preview.
    _widget(app, "selectbox", _column_key(app, "missing_action", "amount")).set_value(
        "Fill with constant"
    ).run()
    _widget(app, "text_input", _column_key(app, "missing_constant", "amount")).set_value(
        "not_a_number"
    ).run()
    _widget(app, "button", _prefix(app) + "_missing_plan_preview").click().run()

    assert not app.exception
    assert app.session_state["cleaning_preview"] is None
    assert any("must be a number" in error.value for error in app.error)

    # Valid mixed per-column plan: numeric constant, row removal (25% loss), boolean constant.
    _widget(app, "text_input", _column_key(app, "missing_constant", "amount")).set_value(
        "25"
    ).run()
    _widget(app, "selectbox", _column_key(app, "missing_action", "region")).set_value(
        "Remove rows"
    ).run()
    _widget(app, "selectbox", _column_key(app, "missing_action", "active")).set_value(
        "Fill with constant"
    ).run()
    _widget(app, "selectbox", _column_key(app, "missing_constant", "active")).set_value(
        "False"
    ).run()
    _widget(app, "button", _prefix(app) + "_missing_plan_preview").click().run()

    assert not app.exception
    assert app.session_state["cleaning_preview"] is not None
    assert any("25%" in warning.value for warning in app.warning)

    # Cancel discards the preview without modifying the working copy.
    _widget(app, "button", "cleaning_cancel_preview").click().run()
    assert not app.exception
    assert app.session_state["cleaning_preview"] is None
    assert app.session_state["cleaning_session"].history == ()
    pd.testing.assert_frame_equal(
        app.session_state["cleaning_session"].working_dataframe, original_snapshot
    )

    # Preview again and Apply, then Reset restores the original dataset.
    _widget(app, "button", _prefix(app) + "_missing_plan_preview").click().run()
    _widget(app, "button", "cleaning_apply_operation").click().run()

    applied_session = app.session_state["cleaning_session"]
    assert not app.exception
    assert len(applied_session.history) == 1
    assert len(applied_session.working_dataframe) == 3
    assert applied_session.working_dataframe["amount"].iloc[1] == pytest.approx(25.0)
    assert bool(applied_session.working_dataframe["active"].iloc[1]) is False
    pd.testing.assert_frame_equal(app.session_state["dataset"].dataframe, original_snapshot)

    _widget(app, "checkbox", "cleaning_reset_confirm").check().run()
    _widget(app, "button", "cleaning_reset_button").click().run()

    reset_session = app.session_state["cleaning_session"]
    assert not app.exception
    assert reset_session.history == ()
    pd.testing.assert_frame_equal(reset_session.working_dataframe, original_snapshot)


def test_ui_all_missing_float_column_offers_text_constant():
    empty_csv = b"id,empty\n1,\n2,\n3,\n"
    app = _run_app()
    _navigation_radio(app).set_value(IMPORT_PAGE).run()
    app.get("file_uploader")[0].upload("all_empty.csv", empty_csv, "text/csv").run()
    _widget(app, "button", "load_dataset_button").click().run()
    _navigation_radio(app).set_value(CLEANING_PAGE).run()

    assert not app.exception
    _widget(app, "selectbox", _column_key(app, "missing_action", "empty")).set_value(
        "Fill with constant"
    ).run()
    # Default text constant is "Unknown", compatible with Other / Unknown columns.
    assert _widget(app, "text_input", _column_key(app, "missing_constant", "empty")).value == "Unknown"

    _widget(app, "button", _prefix(app) + "_missing_plan_preview").click().run()
    _widget(app, "button", "cleaning_apply_operation").click().run()

    assert not app.exception
    working = app.session_state["cleaning_session"].working_dataframe
    assert list(working["empty"]) == ["Unknown", "Unknown", "Unknown"]
