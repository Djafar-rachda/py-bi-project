"""File loading for CSV and Excel (.xlsx) datasets.

Responsibilities
----------------
- Validate the file extension.
- Detect empty, corrupted, or unreadable files and return clear errors.
- Try common CSV encodings and delimiters.
- Preserve the DataFrame exactly as pandas read it (no cleaning, no coercion).
- Compute a deterministic content fingerprint used for safe replacement.

This module intentionally does not import Streamlit. It can therefore be tested
and reused independently of the user interface.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path

import pandas as pd

from pybi.models.dataset import LoadResult


# Extensions the application accepts, with human-readable labels for the UI.
SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".csv": "CSV",
    ".xlsx": "Excel (.xlsx)",
}

# Tried in order. ``utf-8-sig`` handles a UTF-8 byte-order mark; ``cp1252`` and
# ``latin-1`` cover common Western-European CSV exports. latin-1 is last because
# it decodes almost any byte sequence and would hide real problems otherwise.
CSV_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class UnsupportedFileTypeError(ValueError):
    """Raised internally when a filename has an unsupported extension."""


def compute_fingerprint(content: bytes) -> str:
    """Return a deterministic SHA-256 fingerprint of the file *content*.

    The filename is deliberately not part of the hash, so the same bytes under
    two different names produce the same fingerprint.
    """

    return hashlib.sha256(content).hexdigest()


def get_extension(filename: str) -> str:
    """Return the lowercase extension of ``filename``, including the dot."""

    # Path handles normal names; the extra replace keeps Windows-style names
    # working when tests run on macOS/Linux.
    normalised = filename.replace("\\", "/")
    return Path(normalised).suffix.lower()


def _is_blank(content: bytes) -> bool:
    """Return True for a zero-byte or whitespace-only upload."""

    return len(content) == 0 or len(content.strip()) == 0


def _normalise_column_names(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Make column labels text and unique, without touching any cell values.

    Excel can produce integer headers and CSV files can contain repeated
    headers. A schema needs stable text labels, so non-text headers are converted
    and duplicates receive a numeric suffix. Any change is reported as a warning
    so nothing happens silently.
    """

    warnings: list[str] = []
    original = list(dataframe.columns)

    text_columns = [
        column if isinstance(column, str) else str(column) for column in original
    ]
    if any(not isinstance(column, str) for column in original):
        warnings.append(
            "Some column headers were not text and were converted to text for "
            "the schema. Cell values are unchanged."
        )

    seen: dict[str, int] = {}
    unique_columns: list[str] = []
    had_duplicates = False
    for name in text_columns:
        if name in seen:
            seen[name] += 1
            unique_columns.append(f"{name}.{seen[name]}")
            had_duplicates = True
        else:
            seen[name] = 0
            unique_columns.append(name)

    if had_duplicates:
        warnings.append(
            "Duplicate column names were made unique with a numeric suffix so "
            "each column can be profiled separately. Cell values are unchanged."
        )

    if text_columns != original or had_duplicates:
        dataframe = dataframe.copy(deep=False)
        dataframe.columns = unique_columns

    return dataframe, tuple(warnings)


def _sniff_csv_separator(sample_text: str) -> str:
    """Guess the delimiter of a CSV sample, falling back to a comma."""

    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


_LEADING_ZERO_PATTERN = re.compile(r"^[+-]?0\d")
_LONG_DIGIT_CODE_PATTERN = re.compile(r"^\d{10,}$")


def _columns_that_must_stay_text(
    content: bytes, encoding: str, separator: str
) -> dict[str, str]:
    """Find CSV columns whose numeric codes would lose information.

    Pandas normally infers ``00123`` as the integer ``123``. For identifier and
    code columns, that silently changes the values. This streaming pre-scan
    detects text values with leading zeros or long digit codes and asks pandas to
    keep those specific columns as text. Regular numeric columns still receive
    normal numeric inference.

    The scan streams the decoded file instead of copying the whole content into
    one large string.
    """

    try:
        stream = io.TextIOWrapper(
            io.BytesIO(content), encoding=encoding, newline=""
        )
        reader = csv.reader(stream, delimiter=separator)
        header = next(reader)
    except (StopIteration, UnicodeDecodeError, csv.Error):
        return {}

    column_count = len(header)
    if column_count == 0:
        return {}

    has_value = [False] * column_count
    has_leading_zero = [False] * column_count
    all_long_digits = [True] * column_count

    try:
        for row in reader:
            if not row:
                continue
            for index in range(min(len(row), column_count)):
                value = row[index].strip()
                if not value:
                    continue
                has_value[index] = True
                if _LEADING_ZERO_PATTERN.match(value):
                    has_leading_zero[index] = True
                if not _LONG_DIGIT_CODE_PATTERN.match(value):
                    all_long_digits[index] = False
    except (UnicodeDecodeError, csv.Error):
        # If the scan fails, fall back to pandas' normal inference.
        return {}

    protected: dict[str, str] = {}
    for index, name in enumerate(header):
        if not has_value[index]:
            continue
        if has_leading_zero[index] or all_long_digits[index]:
            # pandas names blank headers "Unnamed: <index>".
            key = name if name else f"Unnamed: {index}"
            protected[key] = "string"

    return protected


def _duplicate_header_warnings(
    content: bytes, *, encoding: str, separator: str
) -> tuple[str, ...]:
    """Report repeated CSV header names before pandas renames them.

    Pandas silently gives duplicate headers a numeric suffix, so normalising the
    DataFrame afterwards cannot detect the original repetition. Reading the raw
    header row lets the loader explain what happened.
    """

    try:
        reader = csv.reader(
            io.StringIO(content.decode(encoding, errors="strict"), newline=""),
            delimiter=separator,
        )
        header = next(reader)
    except (UnicodeDecodeError, StopIteration, csv.Error):
        return ()

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in header:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if not duplicates:
        return ()

    listed = ", ".join(f"'{name}'" for name in duplicates)
    return (
        f"Duplicate column name(s) detected: {listed}. Pandas gave them a "
        "numeric suffix so each column can be profiled separately. Cell values "
        "are unchanged.",
    )


def _read_csv(
    content: bytes,
) -> tuple[pd.DataFrame | None, str | None, str | None, tuple[str, ...]]:
    """Read CSV bytes, trying common encodings.

    Returns ``(dataframe, encoding, error, warnings)``. The first encoding that
    decodes the header sample is used for parsing. Only Unicode decode failures
    move on to the next encoding; genuine parse failures stop immediately with a
    message.
    """

    encodings = list(CSV_ENCODINGS)
    # Explicit UTF-16 byte-order marks are unambiguous, so try that first.
    if content[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings.insert(0, "utf-16")

    last_decode_error: Exception | None = None
    for encoding in encodings:
        try:
            sample = content[:8192].decode(encoding, errors="strict")
        except UnicodeDecodeError as error:
            last_decode_error = error
            continue

        separator = _sniff_csv_separator(sample)
        # Keep leading-zero codes and long digit identifiers as text so pandas
        # cannot silently turn them into numbers.
        protected_columns = _columns_that_must_stay_text(
            content, encoding=encoding, separator=separator
        )
        warnings = _duplicate_header_warnings(
            content, encoding=encoding, separator=separator
        )
        try:
            dataframe = pd.read_csv(
                io.BytesIO(content),
                encoding=encoding,
                sep=separator,
                dtype=protected_columns or None,
            )
        except Exception as error:  # parser errors should be reported, not retried
            return (
                None,
                None,
                f"Could not parse the CSV file. It may be corrupted or use an "
                f"unusual layout. Details: {error}",
                (),
            )
        return dataframe, encoding, None, warnings

    detail = f" Last decoding error: {last_decode_error}." if last_decode_error else ""
    return (
        None,
        None,
        "Could not decode the CSV file with the supported encodings "
        f"({', '.join(encodings)}).{detail}",
        (),
    )


def _read_excel(
    content: bytes, sheet_name: int | str = 0
) -> tuple[pd.DataFrame | None, str | None, str | None]:
    """Read one sheet from XLSX bytes.

    Returns ``(dataframe, resolved_sheet_name, error)``.
    """

    try:
        workbook = pd.ExcelFile(io.BytesIO(content), engine="openpyxl")
    except Exception as error:
        return (
            None,
            None,
            "Could not open the Excel file. It may be corrupted, password "
            f"protected, or not a real .xlsx file. Details: {error}",
        )

    try:
        if isinstance(sheet_name, int):
            if sheet_name < 0 or sheet_name >= len(workbook.sheet_names):
                return (
                    None,
                    None,
                    f"The requested sheet index {sheet_name} does not exist. "
                    f"Available sheets: {', '.join(workbook.sheet_names) or 'none'}.",
                )
            resolved_name = workbook.sheet_names[sheet_name]
        else:
            if sheet_name not in workbook.sheet_names:
                return (
                    None,
                    None,
                    f"The requested sheet '{sheet_name}' does not exist. "
                    f"Available sheets: {', '.join(workbook.sheet_names) or 'none'}.",
                )
            resolved_name = sheet_name

        # ``ExcelFile.parse`` is deprecated in pandas 3; ``read_excel`` accepts
        # the already-open workbook and reads the selected sheet.
        dataframe = pd.read_excel(
            workbook, sheet_name=resolved_name, engine="openpyxl"
        )
    except Exception as error:
        return (
            None,
            None,
            f"Could not read the Excel sheet. Details: {error}",
        )

    return dataframe, resolved_name, None


def load_file(
    content: bytes,
    filename: str,
    sheet_name: int | str = 0,
) -> LoadResult:
    """Read an uploaded CSV or XLSX file into a validated ``LoadResult``.

    The function never raises for user data problems. Instead it returns
    ``LoadResult(ok=False, error=...)`` so callers can preserve previous state and
    show a readable message.
    """

    fingerprint = compute_fingerprint(content)
    extension = get_extension(filename)
    common_fields = {
        "filename": filename,
        "fingerprint": fingerprint,
        "file_extension": extension,
        "file_size_bytes": len(content),
    }

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        return LoadResult(
            ok=False,
            error=(
                f"Unsupported file type '{extension or '(none)'}'. "
                f"Supported formats: {supported}."
            ),
            **common_fields,
        )

    if _is_blank(content):
        return LoadResult(ok=False, error="The uploaded file is empty.", **common_fields)

    warnings: list[str] = []

    if extension == ".csv":
        dataframe, encoding, error, csv_warnings = _read_csv(content)
        resolved_sheet = None
        csv_encoding = encoding
        warnings.extend(csv_warnings)
    else:
        dataframe, resolved_sheet, error = _read_excel(content, sheet_name=sheet_name)
        csv_encoding = None

    if error is not None or dataframe is None:
        return LoadResult(
            ok=False,
            error=error or "The file could not be read.",
            sheet_name=resolved_sheet,
            csv_encoding=csv_encoding,
            **common_fields,
        )

    dataframe, column_warnings = _normalise_column_names(dataframe)
    warnings.extend(column_warnings)

    if len(dataframe.columns) == 0:
        return LoadResult(
            ok=False,
            error="The file does not contain any columns.",
            sheet_name=resolved_sheet,
            csv_encoding=csv_encoding,
            **common_fields,
        )

    # A file whose headers were all blank is almost always a delimiter problem
    # or a malformed export. Keep it loadable but explain the situation.
    if all(str(column).startswith("Unnamed:") for column in dataframe.columns):
        warnings.append(
            "Every column has an automatic 'Unnamed' name. The file may use an "
            "unusual delimiter or be missing a header row."
        )

    return LoadResult(
        ok=True,
        dataframe=dataframe,
        sheet_name=resolved_sheet,
        csv_encoding=csv_encoding,
        warnings=tuple(warnings),
        **common_fields,
    )
