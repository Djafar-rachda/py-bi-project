"""Tests for CSV/XLSX loading, validation, and content fingerprinting."""

from __future__ import annotations

import pandas as pd
import pytest

from pybi.data.loader import (
    SUPPORTED_EXTENSIONS,
    compute_fingerprint,
    get_extension,
    load_file,
)


def test_supported_extensions_are_declared():
    assert set(SUPPORTED_EXTENSIONS) == {".csv", ".xlsx"}
    assert get_extension("DATA.CSV") == ".csv"
    assert get_extension(r"C:\exports\book.XLSX") == ".xlsx"


def test_load_valid_csv_preserves_columns_and_values():
    content = b"name,age,score\nAlice,30,9.5\nBob,25,8.0\n"

    result = load_file(content, "people.csv")

    assert result.ok is True
    assert result.error is None
    assert result.dataframe is not None
    assert list(result.dataframe.columns) == ["name", "age", "score"]
    assert result.dataframe["name"].tolist() == ["Alice", "Bob"]
    assert result.dataframe["age"].tolist() == [30, 25]
    assert result.dataframe["score"].tolist() == [9.5, 8.0]
    assert result.fingerprint == compute_fingerprint(content)
    assert result.file_size_bytes == len(content)
    assert result.sheet_name is None
    assert result.csv_encoding in {"utf-8-sig", "utf-8"}


def test_load_latin1_encoded_csv():
    content = "name,city\nAndré,Zürich\n".encode("latin-1")

    result = load_file(content, "latin1.csv")

    assert result.ok is True
    assert result.dataframe is not None
    assert result.dataframe.loc[0, "name"] == "André"
    assert result.dataframe.loc[0, "city"] == "Zürich"
    assert result.csv_encoding in {"cp1252", "latin-1"}


def test_load_semicolon_separated_csv():
    result = load_file(b"alpha;beta\n1;2\n3;4\n", "semicolon.csv")

    assert result.ok is True
    assert list(result.dataframe.columns) == ["alpha", "beta"]
    assert result.dataframe.shape == (2, 2)


def test_load_tab_separated_csv():
    result = load_file(b"alpha\tbeta\n1\t2\n", "tabs.csv")

    assert result.ok is True
    assert list(result.dataframe.columns) == ["alpha", "beta"]


def test_load_valid_xlsx(tmp_path):
    path = tmp_path / "book.xlsx"
    frame = pd.DataFrame({"name": ["A", "B"], "value": [1, 2]})
    frame.to_excel(path, index=False)

    result = load_file(path.read_bytes(), "book.xlsx")

    assert result.ok is True
    assert result.dataframe is not None
    assert result.sheet_name == "Sheet1"
    assert result.dataframe["name"].tolist() == ["A", "B"]
    assert result.dataframe["value"].tolist() == [1, 2]
    assert result.csv_encoding is None


def test_unsupported_extension_is_rejected():
    result = load_file(b"alpha,beta\n1,2\n", "data.json")

    assert result.ok is False
    assert "Unsupported" in (result.error or "")
    assert ".csv" in (result.error or "")


def test_empty_file_is_rejected():
    result = load_file(b"", "empty.csv")

    assert result.ok is False
    assert "empty" in (result.error or "").lower()


def test_whitespace_only_file_is_rejected():
    result = load_file(b"   \n\t\n", "blank.csv")

    assert result.ok is False


def test_corrupted_xlsx_is_rejected_cleanly():
    result = load_file(b"this is definitely not an xlsx file", "broken.xlsx")

    assert result.ok is False
    assert "Excel" in (result.error or "")


def test_corrupt_csv_parser_error_is_reported():
    # Unclosed quotes generally cause a pandas parser error.
    result = load_file(b'a,b\n"unclosed,1\n', "broken.csv")

    assert result.ok is False
    assert "CSV" in (result.error or "")


def test_header_only_csv_is_loadable_with_zero_rows():
    result = load_file(b"alpha,beta\n", "headers.csv")

    assert result.ok is True
    assert result.dataframe is not None
    assert len(result.dataframe) == 0
    assert list(result.dataframe.columns) == ["alpha", "beta"]


def test_leading_zero_code_column_is_preserved_as_text():
    content = b"postal_code,amount\n00123,10\n00456,20\n"

    result = load_file(content, "codes.csv")

    assert result.ok is True
    assert result.dataframe["postal_code"].tolist() == ["00123", "00456"]
    assert str(result.dataframe["postal_code"].dtype) == "string"
    # Ordinary numeric columns should still receive normal pandas inference.
    assert result.dataframe["amount"].tolist() == [10, 20]
    assert str(result.dataframe["amount"].dtype).startswith("int")


def test_long_digit_identifier_column_is_preserved_as_text():
    content = b"account,balance\n1234567890,10.5\n1234567891,20.0\n"

    result = load_file(content, "accounts.csv")

    assert result.ok is True
    assert result.dataframe["account"].tolist() == ["1234567890", "1234567891"]
    assert str(result.dataframe["account"].dtype) == "string"


def test_duplicate_headers_are_made_unique():
    result = load_file(b"alpha,alpha\n1,2\n", "duplicate_headers.csv")

    assert result.ok is True
    assert len(set(result.dataframe.columns)) == 2
    assert list(result.dataframe.columns) == ["alpha", "alpha.1"]
    assert any("Duplicate column name" in warning for warning in result.warnings)


def test_fingerprint_same_content_different_filename():
    content = b"alpha,beta\n1,2\n"

    first = load_file(content, "first.csv")
    second = load_file(content, "second_name.csv")

    assert first.ok and second.ok
    assert first.fingerprint == second.fingerprint


def test_fingerprint_differs_for_different_content_same_filename():
    first = load_file(b"alpha,beta\n1,2\n", "same.csv")
    second = load_file(b"alpha,beta\n9,9\n", "same.csv")

    assert first.ok and second.ok
    assert first.fingerprint != second.fingerprint


def test_fingerprint_uses_bytes_not_filename():
    content = b"alpha,beta\n1,2\n"
    assert compute_fingerprint(content) == compute_fingerprint(bytes(content))
