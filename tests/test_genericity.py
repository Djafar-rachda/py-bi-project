"""Genericity tests using three unrelated synthetic datasets.

These tests prove that the import and profiling pipeline does not depend on
sales-specific columns such as revenue, customer, or product.
"""

from __future__ import annotations

import pytest

from pybi.models.dataset import DataType
from pybi.services.dataset_service import build_dataset, load_into_state


SALES_CSV = b"""order_id,region,units,unit_price,discount,ordered_on
1001,North,10,19.99,0.10,2024-01-01
1002,South,5,5.50,0.00,2024-01-02
1003,North,7,12.00,0.05,2024-01-03
1004,West,2,99.00,0.20,2024-01-04
"""

STUDENT_CSV = b"""student_ref,programme,credits,gpa,enrolled_on,passed
S001,Engineering,30,3.50,2023-09-01,true
S002,Arts,24,3.10,2023-09-01,true
S003,Engineering,30,2.40,2023-09-02,false
S004,Science,18,3.90,2023-09-03,true
"""

SENSOR_CSV = b"""sensor_code,timestamp,temperature_c,pressure_kpa,status
S-01,2024-05-01T10:00:00,21.4,101.2,ok
S-01,2024-05-01T10:05:00,21.6,101.3,ok
S-02,2024-05-01T10:00:00,19.8,99.8,warning
S-03,2024-05-01T10:00:00,22.1,101.0,ok
"""


@pytest.mark.parametrize(
    "filename,content,expected_rows,expected_columns,expected_types",
    [
        (
            "sales.csv",
            SALES_CSV,
            4,
            6,
            {DataType.NUMERIC, DataType.CATEGORICAL, DataType.DATETIME},
        ),
        (
            "student_performance.csv",
            STUDENT_CSV,
            4,
            6,
            {DataType.NUMERIC, DataType.CATEGORICAL, DataType.BOOLEAN, DataType.DATETIME},
        ),
        (
            "industrial_sensor.csv",
            SENSOR_CSV,
            4,
            5,
            {DataType.NUMERIC, DataType.CATEGORICAL, DataType.DATETIME},
        ),
    ],
)
def test_unrelated_domain_datasets_load_and_profile(
    filename, content, expected_rows, expected_columns, expected_types
):
    result = build_dataset(content, filename)

    assert result.ok is True
    assert result.dataset is not None
    dataset = result.dataset

    assert dataset.profile.row_count == expected_rows
    assert dataset.profile.column_count == expected_columns
    assert len(dataset.schema) == expected_columns
    assert [column.name for column in dataset.schema] == [
        column.name for column in dataset.profile.columns
    ]

    detected_types = {column.detected_type for column in dataset.schema}
    assert expected_types <= detected_types


def test_all_three_datasets_can_replace_each_other_safely():
    state: dict = {}

    for filename, content in (
        ("sales.csv", SALES_CSV),
        ("student_performance.csv", STUDENT_CSV),
        ("industrial_sensor.csv", SENSOR_CSV),
    ):
        outcome = load_into_state(state, content, filename)
        assert outcome.status == "loaded"
        assert state["dataset"].filename == filename

    assert state["dataset_epoch"] == 3
    assert state["dataset"].filename == "industrial_sensor.csv"


def test_pipeline_has_no_required_domain_columns():
    arbitrary = b"alpha,beta,gamma\none,1,2024-01-01\ntwo,2,2024-01-02\n"

    result = build_dataset(arbitrary, "arbitrary.csv")

    assert result.ok is True
    assert result.dataset.profile.row_count == 2
    assert [column.name for column in result.dataset.schema] == [
        "alpha",
        "beta",
        "gamma",
    ]
