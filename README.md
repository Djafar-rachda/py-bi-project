# PyBI Studio

PyBI Studio is a generic, interactive Python application for Business Intelligence and Machine Learning.

This project is developed as part of the ING4 Data Visualization practical software project. The goal is to provide a reusable, dataset-independent workflow that supports:

- Data import and profiling
- Data cleaning and transformation
- Data exploration
- Data visualization
- Interactive dashboards and KPIs
- Configurable report building
- A machine learning studio (supervised learning)

## Current status

Implemented:

- **Welcome page** — a separate landing surface with the PyBI Studio identity,
  a concise product description, the seven capabilities, and a functional
  **Start My Project** action that enters the workspace without clearing the
  current session dataset.
- **Data Import & Profiling** — generic CSV/XLSX import, dataset fingerprinting
  and safe replacement, automatic type detection, dataset profiling, schema
  inspection and data-quality review.
- **Data Cleaning & Transformation** — cleaning on a safe working copy:
  per-column missing-value plans (plus bulk controls), duplicate removal,
  explicit type conversion, generic transformations, before/after previews,
  history, reset and CSV export.
- **Data Explorer** — explicit Original / Cleaned working-copy source selection,
  case-insensitive search, type-aware and missing-value filters with searchable
  categorical values, per-filter summaries, sorting, pagination, visible-column
  selection, an on-demand column summary panel and CSV export.
- **Data Visualization** — a session-level multi-chart workspace with no
  arbitrary chart limit: bar, line, pie, donut, scatter, histogram, box and
  correlation heatmap. Every chart keeps independent axes, grouping,
  aggregation, sorting, top-N, filters, missing-value policy, titles,
  orientation, bins, legend/value toggles and theme-aware styling. Charts can be
  created, edited, duplicated, reordered and deleted independently, and exported
  as HTML or JSON. An optional save/reopen control stores chart *configurations*
  in a local SQLite file; it never stores the dataset.
- **Dashboard & KPIs** — suggested KPIs, count / sum / mean / median / min / max
  / distinct calculations, configurable KPI cards and formatting, multiple
  visuals, optional import of charts marked in the visualization workspace,
  date analysis by day/week/month/year, shared filters, layout columns, JSON
  save/load, HTML export and one consistent filtered snapshot for every tile.
- **Report Builder** — dataset overview, quality, cleaning summary, descriptive
  statistics, selected visualizations and custom text, reusable templates,
  section enable/disable and reordering, JSON save/load, validation, and
  self-contained HTML plus dependency-free PDF export.
- **Machine Learning Studio** — supervised regression with Linear Regression and
  classification with Logistic Regression, calibrated SVC, Gaussian Naive Bayes,
  Decision Tree and Random Forest; random, stratified and chronological splits;
  configurable test size, random state and cross-validation; optional grid
  search; leakage-safe `Pipeline` + `ColumnTransformer` preprocessing fitted on
  the training split only; classification and regression metrics, confusion
  matrix, classification report, ROC curve, actual-vs-predicted, residuals,
  feature importance, model comparison, experiment history, joblib model
  save/load and validated predictions on new rows.
- **Shared design and languages** — a professional vertical navigation rail,
  centralized design tokens, Navy Blue / Light / Dark themes, and an
  English/French switcher. English is the default and every untranslated string
  falls back safely.
- **Tests** — a pytest suite covering loading, typing, profiling, replacement
  rules, cleaning operations and state rules, exploration backend and UI,
  visualization and multi-chart workspace, dashboard, report, ML services and
  pages, the Welcome flow, three unrelated domains, large synthetic datasets,
  and headless UI smoke tests.

## Quick start

From the `pybi-studio/` directory:

```bash
# 1) Create a virtual environment (once)
python3 -m venv .venv

# 2) Activate it
source .venv/bin/activate

# 3) Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4) Launch the application
streamlit run app.py
```

Streamlit prints a local URL, typically `http://localhost:8501`.

The app opens on the **Welcome** page. Use **Start My Project** to enter the
workspace — with no dataset loaded it opens **Data Import & Profiling**; when a
dataset is already in the session it opens **Data Visualization** and keeps the
dataset. You can also jump directly to any workspace from the vertical
navigation rail. After loading a file, work through **Data Cleaning &
Transformation**, **Data Explorer**, **Data Visualization**, **Dashboard &
KPIs**, **Report Builder** and **Machine Learning Studio**. The sidebar also
contains the **Theme** and **Language** selectors.

## Welcome page

The landing page is separate from the seven analytical workspaces. It presents:

- the **PyBI Studio** product identity and a short description of the workflow;
- the seven capabilities — Data Import & Profiling, Data Cleaning &
  Transformation, Data Explorer, Data Visualization, Dashboard & KPIs, Report
  Builder and Machine Learning Studio;
- a single primary **Start My Project** action with an icon.

**Start My Project** only changes the navigation target. It never resets the
session, so a dataset, cleaning plan, chart workspace or dashboard already in
memory is preserved. If a dataset is loaded, the button opens Data Visualization;
otherwise it opens Data Import & Profiling.

## Importing a dataset

1. Open **Data Import & Profiling**.
2. Choose a `.csv` or `.xlsx` file in the upload area.
3. Click **Load / replace dataset**.
4. Review:
   - **Dataset overview** — filename, rows, columns, missing cells, duplicate
     rows, memory estimate, worksheet/encoding, fingerprint, and load time.
   - **Data preview** — choose how many rows and which columns to display.
   - **Column schema** — detected type, original pandas dtype, confidence,
     missing percentage, unique values, identifier hint, and the reason for the
     detection. A column inspector shows detailed statistics.
   - **Profiling summaries** — numeric, categorical/boolean, and datetime tables.
   - **Data quality** — dataset and column warnings plus a missing/cardinality
     table.

The loaded DataFrame is never modified. Preview controls affect only what is
displayed.

## Cleaning data

Open **Data Cleaning & Transformation** after loading a dataset. The page is
organised into eight sections: dataset status, missing values, duplicates, type
conversion, additional transformations, preview/apply, cleaning history, and
reset/export. Controls are disabled (not rendered) until a dataset is loaded.

### Original vs working dataset

| Copy | Stored in | What happens to it |
|---|---|---|
| Original | `Dataset.dataframe` inside `st.session_state["dataset"]`  | Frozen. Never cleaned, never exported directly, never mutated. |
| Working | `CleaningSession.working_dataframe`  | Created once from a deep copy of the original; every applied operation replaces it with a new result. |

The status section always states whether the current working copy is still
identical to the original, shows both row/column counts and missing/duplicate
counts for both copies, and offers a read-only preview of the working rows.

### Preview and apply workflow

1. Choose an operation in one of the sections and click its **Preview** button.
2. The backend validates the request and runs it on a temporary copy. Nothing is
   saved yet.
3. The **Preview and apply** section shows before/after row counts, column
   counts, missing cells, duplicate rows, the number of affected values, any
   reported invalid values, warnings (including mode tie-breaks, ignored
   non-finite numbers, and ≥25% row-loss alerts), per-column before/after
   missing counts and affected cells for missing-value plans, and a
   representative side-by-side **Before** / **After** preview.
4. Click **Apply operation** to make the change part of the working copy, or
   **Cancel preview** to discard it. Apply re-runs the same operation on the
   *current* working copy, so preview and applied result stay consistent even
   after earlier operations.
5. Validation failures produce an error message and leave the working copy and
   history untouched.

### Available operations

| Area | Options | Validation / feedback |
|---|---|---|
| Missing values (per-column plan) | Automatically lists only columns with missing values (name, detected type, missing count, missing %). Per column: keep unchanged; fill with mean/median (numeric); fill with mode (categorical, boolean, or suitable numeric); remove rows; fill with type-checked constant (default `"Unknown"` for categorical/unknown text; numeric/boolean/datetime constants are type-validated) | Only type-compatible actions are offered per column. Nothing is auto-applied. Row removals run first (union of missing rows across selected columns) before computing imputation statistics. Mean/median ignore missing and non-finite (`±inf`) values. Mode ties select the smallest value deterministically (string order for mixed incomparable values) and emit a warning. Missing values are never silently defaulted to zero. |
| Missing values (bulk advanced) | Keep unchanged; remove rows; remove columns; impute numeric mean/median/constant; impute categorical/boolean mode/constant | Available under **Bulk missing-value operation (advanced)**. Columns may be selected explicitly or left empty to mean "all relevant columns". Constants must match the column type, and all-missing columns require a constant. |
| Duplicates | Count, preview duplicate groups, remove keeping first or last | Reports duplicate rows before and after and the exact number of rows removed. |
| Type conversion | Numeric, categorical/string, boolean, datetime | Invalid values are grouped and reported with counts. The user chooses to keep the original value (mixed dtype) or set it to missing. An unsupported target or column is rejected before any change. |
| Rename | One or more old → new names | Rejects empty names, unknown columns, duplicate new names, and collisions with untouched columns. |
| Drop columns | Select columns | Rejects unknown columns and a request that would remove every column. |
| Trim whitespace | Selected or all text columns | Only leading/trailing spaces in string values are removed; non-string values and missing cells stay unchanged. Reports the number of changed cells. |
| Numeric arithmetic | Two numeric columns or one column plus a constant; add, subtract, multiply, divide | Rejects non-numeric values, a missing/invalid new-column name, an existing name, and division by zero. Missing operands produce a missing result, never a guessed value. |

No domain-specific column names are used. Mean/median/mode imputation does not
guess values for all-missing columns, and conversions never silently replace
invalid values without reporting them.

### History, reset, and export

- Every applied operation is logged with its name, affected columns, plain-text
  parameters, affected/removed counts, and a timestamp. Expanding the history
  entry shows the full parameters as JSON.
- **Reset to original dataset** is protected by a confirmation checkbox. It
  creates a fresh deep copy from the imported original and clears the history and any
  pending preview. A reliable reset is provided instead of a full undo/redo
  stack.
- **Download working dataset (CSV)** exports only the working DataFrame as
  UTF-8, without the index column, preserving column names. The filename is
  based on the imported file, for example `sales.csv` → `sales_cleaned.csv` (or
  `sales.xlsx` → `sales_cleaned.csv`).
- Changing the dataset fingerprint clears cleaning state. An invalid upload
  leaves the previous dataset and its cleaning history intact; re-uploading
  identical content is reported as unchanged and keeps all results.

## Exploring data

Open **Data Explorer** after loading a dataset. The page is a read-only
workspace: it never modifies the original dataset or the cleaned working copy, and it
contains no charts, dashboards, or KPIs.

### Which dataset is explored

| Situation | Explorer behavior | Status label |
|---|---|---|
| No cleaning applied | The original imported DataFrame is the only source | `Original dataset (no cleaning applied)` |
| At least one cleaning operation applied | An **Explore source** selector appears; the cleaned copy is selected by default | `Working dataset (after data cleaning)` |
| Cleaned copy selected, then Original chosen | The original imported DataFrame is shown without changing the cleaned copy | `Original dataset (no cleaning applied)` |
| No dataset loaded | — | Empty state pointing to Data Import & Profiling |

The **Explore source** radio appears only when a cleaned working copy exists for the
current dataset. Choose **Original dataset** to inspect the imported data exactly
as loaded, or **Cleaned dataset (cleaned working copy)** to inspect the current
cleaning result. The choice persists while the dataset stays loaded; switching
source refreshes the table and resets filters that may no longer fit, but never
modifies either DataFrame.

cleaning changes are reflected immediately: applying or resetting a cleaning operation
changes the explorer's source signature, which refreshes the table and clears
exploration controls that no longer fit the data. Resetting cleaning removes the source
selector and falls back to the original dataset. Replacing the dataset in Data Import & Profiling
clears all explorer state, including the source choice.

### Search

- One search box performs a **case-insensitive literal substring** match
  (regular expressions are not interpreted, so text like `[alpha]` is safe).
- By default all text-like columns are searched (categorical, boolean, and
  numeric-looking text); native numeric and datetime columns are excluded so
  internal representations never match. A **Search in** selector can restrict
  the search to chosen columns.
- Missing values never match. Columns within the search are OR-ed; the search
  result is AND-ed with every column filter.
- **Clear search** empties the box; the match count is always visible in the
  summary metrics.

### Filters

Filters are generated from the detected column types — no column name is
hard-coded:

| Column type | Control | Behavior |
|---|---|---|
| Categorical / boolean | Searchable multi-select with **Select all shown** / **Clear** | Empty selection means "no filter". A **Find values** box narrows the list case-insensitively; every distinct value is reachable because typing more of a value keeps narrowing the matches. Up to 500 matching options are sent at once, and selected values are always kept visible. |
| Numeric | Min / max inputs | Inclusive bounds; either bound may be empty. An invalid range (min > max) is ignored with a warning instead of hiding every row. |
| Datetime | Date range picker | Inclusive; a date-only upper bound covers the whole day. Invalid ranges are ignored with a warning. |
| Any column | **Is missing** / **Is not missing** multi-selects | Keeps rows where every selected column is missing (or has a value). These combine with the other filters using the same AND logic. |

All active filters combine with **AND** logic and update the table immediately.
The **Active filters** metric counts the search plus each active column filter.
Below the metrics, an **Active filters** panel lists each condition in plain
language (for example `score: ≥ 10` or `category: alpha`) with its own **Clear**
button, so one filter can be removed without resetting the others.
**Reset filters** clears search, filters, and sorting while keeping view
preferences (visible columns, rows per page, export option) and the dataset
itself untouched.

### Column summary

Below the table, the **Column summary** expander can compute statistics for all
matching rows (not only the current page) when its toggle is switched on. This
keeps normal browsing fast on large datasets. For each column it reports:

- detected type, non-missing count, missing count, and distinct count;
- minimum, maximum, mean, and median for numeric columns (non-finite values are
  excluded from the statistics);
- earliest and latest value for datetime columns;
- the top five values and their counts for categorical and boolean columns.

The summary follows the active search and filters, so it describes exactly the
subset being explored.

### Sorting, table, and pagination

- Sort by any column, ascending or descending. Numeric, categorical, boolean,
  and datetime columns sort by their detected type (text detected as numeric or
  datetime sorts numerically/chronologically). Missing values always sort last.
  Sorting uses a temporary key; the source DataFrame is never reordered.
- The table shows only the current page (50 / 100 / 250 / 500 rows per page)
  with **Previous** / **Next** navigation and a visible page indicator. Only the
  page window is sent to the browser, so large datasets stay responsive.
- **Visible columns** controls which columns the table shows. The caption
  reports the displayed row window, matching rows, total rows, and sort state.
- Summary metrics are limited to **Total rows**, **Total columns**,
  **Filtered rows**, and **Active filters**.

### Export

- **Prepare CSV export** builds a CSV of all rows matching the current search
  and filters (every page, not just the visible one), in the current sort order.
  Building the file is explicit so normal browsing stays fast on large datasets.
- **Download CSV** then downloads the prepared file. If search, filters,
  sorting, or columns change afterwards, the page reports that the view changed
  and asks you to prepare the export again — it never exports stale rows.
- **Export only visible columns** limits the file to the selected columns;
  otherwise every source column is included. Column names are preserved.
- The file is UTF-8 without an index column, named `<original>_explored.csv`
  (for example `sales.csv` → `sales_explored.csv`). Export never writes to or
  overwrites the original or working dataset.

### State behavior

Search, filters (including missing-value filters and categorical value searches),
sorting, pagination, view preferences, and the explicit Original / Cleaned source
choice persist across reruns and page navigation within the session. They are
invalidated when the dataset is replaced or when cleaning changes the working copy, so
stale controls never point at different data; the source choice itself is kept
across filter resets. No filtered DataFrame is stored in session state; the page
window, column summary, and export bytes are computed on demand from integer row
positions.

## Visualizing data

Open **Data Visualization**. The page works on either the original dataset or
the cleaned working copy, chosen with the same source selector as the explorer, and
it never modifies the data.

### Multi-chart workspace

A project holds any number of **independent charts**. **Create New Chart** adds
another chart; every chart keeps its own type, columns, aggregation, filters and
styling. Charts are shown in a responsive 1–3 column grid and can be edited,
duplicated, reordered (move up/down) and deleted one at a time without touching
the others. When a chart is opened for editing, it is shown in a dedicated
scoped editor while the rest of the grid stays visible. A workspace initialized
from an empty session automatically starts with one sensible default chart, so
the previous single-chart workflow still works.

Each chart offers:

1. A **chart type**: Bar, Line, Pie, Donut, Scatter, Histogram, Box or
   Correlation heatmap.
2. The columns the chart needs. Labels, measures, group/colour and correlation
   columns are offered according to the detected types, so the form adapts to
   any dataset instead of expecting fixed column names.
3. Aggregation (count, sum, mean, median, minimum, maximum, distinct), sorting,
   top-N categories, orientation, bins, title and subtitle, legend and value
   labels, log scale, and missing-value handling (drop, treat as zero, or show
   as a category).
4. The shared filters (categorical, numeric range, date range, missing / not-missing)
   to chart a subset without changing the underlying data.
5. An **Include in dashboard** flag that marks the chart for reuse on
   Dashboard & KPIs without coupling the two pages.

### Projects and persistence

The project bar names, saves, reopens and deletes projects. A project stores the
complete ordered chart list (specification, name, dashboard flag, timestamps) in
a local SQLite database, so closing and reopening the app restores the workspace
exactly. Only the configuration is stored — never the dataset — and the project
records the source filename and fingerprint so reopening against a different
file shows an honest warning rather than silently reusing wrong columns. The
database defaults to `.pybi/projects.sqlite3` inside the application folder; set
`PYBI_PROJECT_DB` to move it elsewhere (as the tests do).

Charts render through a per-configuration cache keyed by the source signature,
active theme and chart specification. Editing one chart, renaming a project or
toggling an unrelated control therefore does not re-filter or re-aggregate the
other charts on large datasets.

### Export

- Download the **current chart** as a standalone HTML file.
- **Export chart collection (HTML)** builds one document containing every chart
  in workspace order.
- **Download workspace (JSON)** saves all chart configurations for backup or
  inspection.

Validation explains missing or non-numeric selections. Empty results and
charts that cannot be built show a clear message instead of a blank figure.
Chart figures are styled from the active theme (colourway, text, grid and
template), so they remain legible in all three themes.

## Dashboards and KPIs

Open **Dashboard & KPIs**. A dashboard is a saveable configuration, not a frozen
copy of the data. Every KPI and visual is computed from the same filtered
snapshot, so two tiles never describe different row sets.

- **KPIs** — Count, Sum, Mean, Median, Minimum, Maximum and Distinct count with
  number, decimal, percent or currency formatting, decimal places, prefix and
  suffix. Missing or non-numeric configurations show an honest error, not a
  misleading zero.
- **Suggestions** — a row count plus sensible numeric and categorical KPIs based
  on detected types; nothing is hard-coded to a domain.
- **Visuals** — add any visualization chart to the dashboard, choose its title and remove it
  later. A dedicated **Add charts from Visualization workspace** panel lists the
  charts explicitly marked *Include in dashboard*, so authored charts can be
  promoted to presentation tiles while the two concepts stay separate.
- **Date analysis** — an optional time-series panel by day, week, month or year,
  using counts, sums or means.
- **Layout** — dashboard title, subtitle and 1–4 columns.
- **Persistence** — save the configuration as JSON, load it later, and export a
  static HTML snapshot containing the KPIs and Plotly charts.

Filters use the same inclusive, AND-combined rules as the explorer. Replacing the
dataset or changing the cleaned working copy clears dashboard state safely.

## Building reports

Open **Report Builder**. A report combines a title block with an ordered list of
sections:

- dataset overview and file metadata
- data-quality warnings from profiling
- cleaning history from the cleaned working copy
- descriptive statistics per column
- one or more selected visualizations
- free custom text

Use a template (Full report, Executive summary, Data quality report, Blank) or
build the section list yourself, then include/exclude and remove sections. The
configuration can be saved as JSON and loaded again, and the report can be
generated as:

- **HTML** — self-contained document with embedded Plotly charts
- **PDF** — a dependency-free, printable text document (charts appear as their
  tabular data and a chart note, because no PDF rendering dependency is used)

Generation is explicit and validates that at least one enabled section exists.
Section titles and custom text are HTML-escaped.

## Machine Learning Studio

Open **Machine Learning Studio**. Only supervised learning is supported; there is
no clustering or other unsupervised workflow.

**Task and models**

| Task | Models |
|---|---|
| Regression | Linear Regression |
| Classification | Logistic Regression, Support Vector Classifier (calibrated RBF), Gaussian Naive Bayes, Decision Tree, Random Forest |

**Workflow**

1. Choose the dataset source (original or cleaned working copy), the target column,
   the task, a compatible model and the feature columns. Likely identifiers can
   be excluded automatically and included deliberately if needed.
2. Choose a random, stratified or chronological split, test size, random state
   and cross-validation folds. Chronological splitting requires a date column.
3. Optionally tune hyperparameters with grid search (training split only).
4. Train and inspect metrics and diagnostics.
5. Compare compatible models on the same configuration, record every run in the
   experiment history, save the fitted model as a `.joblib` bundle, or load a
   previously saved model and score new rows from the current dataset or a CSV.

**Leakage safety.** data cleaning and ML preprocessing are deliberately separate.
The train/test split happens first; imputation, scaling and one-hot encoding live
inside a scikit-learn `Pipeline`/`ColumnTransformer` and are fitted on the
training partition only. Cross-validation and grid search never see the test
partition. Expensive SVC fits and very large cross-validation runs use a
reproducible training sample, reported as a warning; the test partition is
never sampled, so reported metrics stay honest.

**Metrics and diagnostics**

- Classification: accuracy, balanced accuracy, weighted precision/recall/F1,
  ROC-AUC where available, confusion matrix, per-class classification report and
  ROC curve.
- Regression: MAE, MSE, RMSE, R², actual-vs-predicted scatter and residual plot.
- Both: cross-validation scores, feature importance/coefficients, best tuned
  parameters and the exact train/test row counts.

Invalid targets, a missing date column for chronological splitting, a single
class, too few rows, identifier leakage into the target, wrong task/model
combinations and incompatible prediction files return readable errors rather
than invented metrics.

## Language switcher

The sidebar **Language** selector offers **English** (default) and **Français**.
The choice is stored in session state and persists across pages. Translation is a
dictionary lookup on the English source string (`pybi/ui/i18n.py`): any string
without a French entry falls back to English, so a missing translation can never
break a page. Navigation, page headers, buttons, labels, help text, notices,
validation messages, report copy and ML labels are translated; user data and
column names are never altered.

## Supported file formats

| Format | Extension | Details |
|---|---|---|
| CSV | `.csv` | Comma, semicolon, tab, or pipe separated (auto-detected). Tries UTF-8 (with or without BOM), UTF-16 (with BOM), Windows-1252, and Latin-1. |
| Excel | `.xlsx` | Read with `openpyxl`. The first worksheet is used by default in the UI. |

Notes:

- Old binary `.xls` files are not supported.
- Other formats (JSON, Parquet, PDF, etc.) are rejected with a clear message.
- Streamlit's default maximum upload size is 200 MB. The whole file is read into
  memory for the active session.
- CSV columns whose text values have leading zeros (for example `00123`) or long
  digit codes (10+ digits) are kept as text so pandas cannot silently turn them
  into numbers. Ordinary numeric columns still receive normal pandas inference.
- Standard pandas CSV behavior applies to missing tokens such as empty fields,
  `NA`, and `NULL`.
- Non-text column headers are converted to text, and duplicate headers receive a
  numeric suffix, so every column has a stable, unique schema label. These
  adjustments are shown in the load notification as loader warnings.

## Detected data types

Every column receives one logical type. The **pandas dtype** is reported
separately because detection never converts the stored data.

| Detected type | How it is recognized | What is profiled |
|---|---|---|
| **Numeric** | Native integer/float dtype, or text where at least 95% of values are numeric and there is no strong identifier signal. | Count, mean, median, standard deviation, minimum, maximum, Q1, Q3, and frequent values. |
| **Categorical** | Text/discrete values that are not safely numeric, boolean, or datetime. Also used for numeric-looking codes that must not be converted. | Most frequent value, frequency, share, distinct count, and the top five values. |
| **Boolean** | Native boolean dtype, or at most two boolean-like text values (`true`/`false`, `yes`/`no`, `y`/`n`, `t`/`f`). The text values `0`/`1` are deliberately excluded. | Mode, frequency, distinct count, and top values. |
| **Datetime** | Native datetime dtype, or text where at least 90% of non-missing values parse as dates. | Non-missing count, minimum date, maximum date, and range in days. |
| **Other / Unknown** | Empty/all-missing columns, unsupported dtypes, or values that are not simple scalars. | No type-specific statistics; a warning is raised. |

The detector is intentionally conservative:

- It never rewrites the original DataFrame or forces a conversion.
- Identifier-like names (`id`, `code`, `key`, `index`, `uuid`, `guid`, etc.),
  fully unique sequential integers, leading zeros, and long digit codes are
  flagged as possible identifiers.
- Uncertain detections carry a lower confidence and a quality warning.
- Text columns detected as numeric or datetime are profiled on a temporary
  coerced copy; the stored values remain text.
- For long text columns, date detection probes an evenly spread sample before
  running the full mixed-format parser. High-cardinality identifiers and free
  text are therefore rejected quickly, while real date columns still report
  exact parse counts.

## Profiling metrics

**Dataset level**

- Row count and column count
- Deep in-memory usage estimate
- Duplicate row count and percentage
- Total missing cells and overall missing percentage

**Column level**

- Detected type and actual pandas dtype
- Missing count and percentage
- Unique value count and cardinality (unique values divided by non-missing rows)
- Type-specific statistics described in the table above
- Dataset/column quality warnings

**Quality warnings**

| Warning | Rule of thumb |
|---|---|
| High missing values | 40% or more missing in a column (moderate at 10%+) |
| Duplicate rows | One or more duplicate rows; severity increases at 20%+ |
| Constant column | One or no distinct non-missing value |
| High cardinality | Categorical/unknown column with 20+ distinct values and at least 90% unique |
| Possible identifier | Identifier-like name, code pattern, or sequential integer |
| Duplicate identifier | Identifier-like column with repeated non-missing values |
| Invalid numeric values | A Numeric-detected text column with values that do not parse as numbers; statistics ignore them |
| Invalid datetime values | A Datetime-detected text column with values that do not parse as dates; date statistics ignore them |
| Negative values | Numeric non-identifier column with one or more values below zero |
| Outliers | Numeric non-identifier column with values outside 1.5×IQR (at least 8 valid values) |
| Whitespace | Text value has leading or trailing whitespace |
| Inconsistent capitalization | Categorical values differ only by capitalization |
| Placeholder values | Category equals a common sentinel such as `-`, `?`, or `N/A` |
| Mixed boolean values | Categorical column where at least half the values are boolean-like but not all are |
| Invalid email values | Column name contains "email" and a value fails a basic address-format check |
| Uncertain type | Unknown type or detection confidence below 60% |
| No rows | The file has headers but no data rows |

Only generic statistical facts are reported. The application does not invent
units, business meanings, or domain interpretations. The additional checks
report observable patterns only and never change values. Invalid numeric and
date values are excluded from statistics; Cleaning → Type conversion lists and
repairs them. Duplicate identifiers, outliers, and negative values are reported
but not removed automatically.

## Dataset fingerprint and replacement

The fingerprint is a SHA-256 hash of the uploaded **file bytes**, not the
filename.

- Same content under a different filename → same fingerprint → the upload is
  reported as unchanged and existing state is kept.
- Different content under the same filename → different fingerprint → the new
  dataset replaces the old one.
- Invalid file (empty, unreadable, corrupted, unsupported) → the error is shown
  and the previous valid dataset remains loaded.

When a different valid dataset is loaded, dataset-dependent session-state keys
are cleared. These cover cleaning results, explorer widget state, filters,
charts, dashboard/KPI settings, report configuration, and ML results.
Navigation, the selected theme, and the dataset itself are preserved. A
`dataset_epoch` counter is incremented so later phases can detect a change.

Re-saving identical data can change the bytes (line endings, encoding, Excel
metadata) and therefore the fingerprint. In that case the file is treated as new
content even if the logical table looks the same.

## Data flow

```text
Uploaded bytes + filename
        │
        ▼
pybi/data/loader.py
  - extension/empty/corruption validation
  - encoding and delimiter handling
  - leading-zero code preservation
  - SHA-256 content fingerprint
        │
        ▼
pybi/data/typing.py
  - per-column detected type, confidence, reason, identifier hint
        │
        ▼
pybi/data/profiling.py
  - dataset metrics, per-column statistics, quality warnings
        │
        ▼
pybi/services/dataset_service.py
  - build a Dataset object
  - compare fingerprints
  - invalidate dependent state on replacement
  - preserve previous dataset on failure
        │
        ▼
Streamlit session state → pybi/ui/pages/import_profiling.py
```

The import flow continues into the data cleaning branch:

```text
Original Dataset (frozen)
         │
         ▼
pybi/services/cleaning_service.py
  - lazily copy the original into a CleaningSession
  - store a compact preview (never the applied change)
  - apply by recomputing on the current working copy
  - log history, reset to original, build CSV bytes
         │
         ▼
pybi/data/cleaning.py
  - validate parameters against the current DataFrame
  - pure operations returning CleaningResult + ChangeSummary
  - build a small changed-data preview
         │
         ▼
pybi/ui/pages/cleaning.py → working dataset / CSV export
```

The Data Explorer reads whichever copy is current, without modifying either:

```text
Original Dataset (frozen) ──┐
                            ├─► pybi/services/exploration_service.py
cleaned working copy (if cleaned)┘     - pick the source + detect source changes
                                  - search / filter masks on integer positions
                                  - type-aware stable sort (missing last)
                                  - .iloc page window + on-demand CSV bytes
                                        │
                                        ▼
                          pybi/ui/pages/explorer.py
                            - metrics, search, filters, sort, pager, export
                            - widget state only; no stored filtered DataFrame
```

## Theme selection

The application defaults to **Elegant Navy Blue**. The sidebar includes an
**Appearance → Theme** selector with three options: Navy Blue, Light, and Dark.
The choice is stored in Streamlit session state, so it persists while navigating
between pages and across Streamlit reruns for the active browser session.

Runtime theme switching is implemented with a shared CSS design system in
`pybi/ui/theme.py`. Streamlit does not provide an official runtime theme API, so
`.streamlit/config.toml` defines the static light base theme while the CSS
layer applies the selected theme through design tokens.

The three palettes are deliberately distinct:

- **Navy Blue** — deep navy sidebar (`#0B1F3A`), light blue-grey canvas, white
  cards, navy typography, restrained blue accents. The brand identity.
- **Light** — soft blue-grey canvas (`#E9EFF7`), subtly blue-tinted cards and
  inputs rather than pure white, dark-navy text, professional medium blue.
- **Dark** — cohesive charcoal surfaces: deep-charcoal canvas (`#14181F`),
  slightly darker sidebar, medium-grey cards, dark-grey inputs and dropdowns,
  soft off-white text, restrained blue accent. No bright white controls.

**Navigation rail.** The eight entries (Welcome plus the seven analytical
workspaces) render as a vertical rail of equal-height rows with a consistent
monochrome icon and label. Row height never depends on label length; long labels
wrap inside the row. The active page is highlighted, and hover states are
restrained.

**Known limitation.** `st.dataframe` paints a canvas whose colours come from
the static server base theme, not the runtime CSS tokens, so the data grid
itself stays light in Dark mode. Every surface around the grid (inputs,
dropdowns, expanders, cards, alerts, tables, badges) follows the selected
theme.

## Requirements

- macOS (the project is plain Python and should also run on Linux/Windows)
- Python 3.10+ recommended
- A terminal (e.g. Terminal.app)

Dependencies are listed in `requirements.txt`: Streamlit, pandas, NumPy, Plotly,
scikit-learn, joblib, openpyxl, and pytest.

## Run the tests

With the virtual environment activated:

```bash
pytest -q
```

Or without activating it:

```bash
.venv/bin/python -m pytest -q
```

The suite currently contains 583 tests. It covers:

- valid CSV and XLSX loading, encodings, delimiters, empty/corrupt/unsupported
  files, header handling, and value preservation
- fingerprint behavior for same/different content and filenames
- numeric, categorical, boolean, datetime, identifier, empty, and mixed types
- numeric/categorical/datetime statistics, duplicates, missing values, constant,
  high-cardinality, duplicate-identifier, invalid numeric/datetime, negative,
  outlier, whitespace, capitalization, placeholder, invalid-email, and
  mixed-boolean warnings
- initial load, identical reupload, different replacement, invalid upload, and
  dependent-state invalidation
- all cleaning operations: automatic per-column missing-value detection, independent
  per-column cleaning plans (keep, non-finite-aware mean/median, deterministic
  tie-breaking mode, row removal with loss warning, type-validated constants
  incl. `"Unknown"`), bulk missing-value strategies, nullable integer /
  categorical / all-missing dtype edge cases, duplicate first/last removal,
  numeric/datetime/boolean/text conversion with invalid-value reporting,
  rename/drop/trim/arithmetic, validation failures, real before/after previews,
  history, reset, UTF-8 CSV export, and dataset replacement rules
- three unrelated synthetic domains (sales, education, industrial sensors) with
  both bulk and per-column generic cleaning workflows in each
- Data exploration: explicit original/cleaned source selection and persistence,
  stale-session handling, case-insensitive multi-column search with missing
  values, categorical/boolean, numeric, datetime, and missing-value filters with
  invalid-range handling, searchable categorical values beyond the display cap,
  AND combinations, per-filter summaries and clear actions, type-aware column
  summaries on the filtered subset, sorting by type with missing-last behavior,
  pagination windows and clamping, CSV export rows/columns/names, data
  integrity, session-state lifecycle, and a 60,000-row × 21-column performance
  test
- Explorer genericity: the same search/filter/sort/page/export workflow on the real
  sales, education, and industrial-sensor sample files, plus a run with fully
  anonymized column names
- Visualization: all eight chart types on generic data, aggregation totals,
  grouping, top-N, sorting, missing-value policies, filters (categorical,
  numeric, date, missing), validation, empty states, theme styling, and HTML
  export helpers
- Multi-chart workspace: unlimited independent charts, editing one chart
  without changing others, duplication, deletion, reordering, dashboard
  inclusion flags, per-configuration render caching, combined collection HTML,
  workspace JSON round-trip, SQLite project save/reopen across a fresh
  repository instance, and a headless AppTest flow that creates, edits,
  duplicates, deletes, saves and reopens a project
- Dashboards: KPI suggestions and every aggregation/format, honest errors,
  filters shared across KPIs and visuals, date analysis periods, JSON round-trip,
  HTML export, broken-visual warnings, and importing charts marked in the visualization
  workspace
- Reports: every template, section kinds, overview/quality/statistics/
  cleaning/custom content, HTML escaping, chart embedding, invalid-section
  validation, JSON round-trip, and valid PDF structure
- Machine learning: all six models, all three split strategies, task/model
  compatibility, leakage-safe preprocessing fitted on the training split only,
  deterministic reproducibility, classification/regression metrics, confusion
  matrix/report/ROC, CV and tuning on training data only, model comparison,
  experiment records, joblib save/load, prediction validation (missing features,
  unseen categories, empty frames), nullable pandas string features with
  missing values, and input immutability
- Workspace integration: headless AppTest navigation and rendering for the visualization, dashboard, report and ML
  pages, report HTML/PDF generation, and a complete ML train/history/bundle flow
- large synthetic datasets: 60,180 × 23 sales, 8,060 × 20 education and
  12,090 × 19 industrial files with mixed types, missing values, duplicates and
  invalid readings, exercised through import, exploration, charts, dashboards,
  reports and ML on all three domains
- an imperfect-data regression suite (`sample_data/imperfect_audit.csv`) that
  runs import/profiling, cleaning, and exploration against missing values,
  duplicate rows and identifiers, mixed types, invalid dates, outliers,
  negative values, inconsistent categories and booleans, whitespace,
  placeholders, and invalid emails
- an edge-case dataset regression suite (`sample_data/edge_cases/`) covering
  leading-zero and long digit codes, grouped/currency numbers, mixed date and
  boolean spellings, invalid tokens, duplicate headers, quoted commas, embedded
  newlines, Unicode, and all-missing or constant columns
- the shared design system: three themes, shell structure, shared components,
  and a guard against raw unsafe HTML in the UI package
- the English/French switcher: default English, dictionary coverage, and a
  headless check that navigation and page copy switch to French
- headless Streamlit `AppTest` smoke tests for upload/replacement flows,
  the cleaning no-dataset, status, per-column missing-value plan, constant inputs,
  error notices, preview/apply, cancel, history, reset, export, and
  invalidation flows, and the explorer empty state, source selector, metrics, search,
  filters, missing-value filters, active-filter clear actions, searchable
  categorical values, column summary, reset, sorting, visible columns,
  pagination, working-copy integration, and dataset replacement flows, plus the
  visualization, dashboard, report and ML pages and report/ML workflows

## Sample datasets

The `sample_data/` directory contains synthetic files for manual acceptance:

- `sales.csv` — orders with dates, regions, products, prices, missing discounts,
  and one duplicate row
- `student_performance.csv` — students, programmes, credits, GPA, enrolment dates,
  booleans, and a missing value
- `industrial_sensors.csv` — sensors, timestamps, measurements, status, notes,
  and a missing temperature
- `imperfect_audit.csv` — a deliberately imperfect order table combining every
  quality issue covered by the import/profiling checks, for manual acceptance
  and the imperfect-data regression suite
- `edge_cases/` — three focused acceptance datasets:
  - `type_ambiguity.csv` — leading-zero/long codes, grouped and currency
    amounts, mixed date formats, invalid tokens, and mixed boolean spellings
  - `structural.csv` — duplicate headers, quoted commas, embedded newlines,
    embedded quotes, whitespace padding, and Unicode text
  - `all_missing_constant.csv` — an entirely empty column, a constant column,
    a mostly-empty column, and native numeric edge values
- `sales_large.csv` — **60,180 rows × 23 columns**: retail orders with dates,
  regions, countries, channels, products, SKUs, customer identifiers, units,
  price, discount, revenue, cost, profit, age, segment, rating, returns, payment,
  warehouse and sales rep, plus missing values, duplicate rows and invalid
  negatives/ratings
- `education_large.csv` — **8,060 rows × 20 columns**: students, programmes,
  departments, levels, credits, GPA, attendance, assignment/exam scores, final
  grades, pass flags, scholarships and enrolment/graduation dates, with missing
  values, duplicates and impossible GPAs/attendance/credits
- `industrial_sensors_large.csv` — **12,090 rows × 19 columns**: plants, lines,
  machines, timestamps, temperature, pressure, vibration, humidity, power, RPM,
  flow, status, alarms, maintenance flags, operators, shifts and quality scores,
  with missing values, duplicates and sentinel readings
- `sales.xlsx` — the sales data as an Excel workbook for XLSX testing
- `scripts/generate_synthetic_datasets.py` — deterministic generator for the
  three large files (fixed seed, no network)

None of the application code depends on these column names. The large files can
be regenerated with `.venv/bin/python scripts/generate_synthetic_datasets.py`.

## Project structure

```text
pybi-studio/
├── .gitignore
├── .streamlit/
│   └── config.toml
├── README.md
├── app.py
├── requirements.txt
├── docs/
│   └── screenshots/
│       └── *.jpeg
├── scripts/
│   └── generate_synthetic_datasets.py
├── pybi/
│   ├── __init__.py
│   ├── analytics/__init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   ├── typing.py
│   │   ├── profiling.py
│   │   └── cleaning.py
│   ├── ml/__init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── cleaning.py
│   │   ├── visualization.py
│   │   ├── workspace.py
│   │   ├── dashboard.py
│   │   ├── report.py
│   │   └── ml.py
│   ├── persistence/
│   │   ├── __init__.py
│   │   ├── archives.py
│   │   ├── database.py
│   │   ├── files.py
│   │   ├── project_state.py
│   │   ├── projects.py
│   │   └── settings.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── dataset_service.py
│   │   ├── cleaning_service.py
│   │   ├── exploration_service.py
│   │   ├── visualization_service.py
│   │   ├── workspace_service.py
│   │   ├── dashboard_service.py
│   │   ├── report_service.py
│   │   └── ml_service.py
│   └── ui/
│       ├── __init__.py
│       ├── components.py
│       ├── i18n.py
│       ├── state.py
│       ├── theme.py
│       └── pages/
│           ├── __init__.py
│           ├── cleaning.py
│           ├── dashboard.py
│           ├── explorer.py
│           ├── import_profiling.py
│           ├── ml_studio.py
│           ├── report_builder.py
│           ├── visualization.py
│           └── welcome.py
├── sample_data/
│   ├── sales.csv
│   ├── sales.xlsx
│   ├── sales_large.csv
│   ├── student_performance.csv
│   ├── education_large.csv
│   ├── industrial_sensors.csv
│   ├── industrial_sensors_large.csv
│   ├── imperfect_audit.csv
│   └── edge_cases/
│       ├── all_missing_constant.csv
│       ├── structural.csv
│       └── type_ambiguity.csv
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_*.py        # unit, service, genericity and headless UI tests
    └── samples/
```

## Screenshots

The screenshots in `docs/screenshots/` were captured from the running app.
Workspace screenshots use a 5,000-row demo export generated from
`sample_data/sales_large.csv`; the Welcome screenshot shows the initial state.

| File | Page / mode |
|---|---|
| `09-welcome.jpeg` | Welcome landing page, Navy Blue |
| `01-import-profiling.jpeg` | Import & profiling, Navy Blue |
| `02-data-explorer.jpeg` | Data Explorer, Navy Blue |
| `03-visualization.jpeg` | Revenue by region bar chart, Navy Blue |
| `04-dashboard.jpeg` | Suggested KPI dashboard, Navy Blue |
| `05-report-builder.jpeg` | Generated full report, Navy Blue |
| `06-machine-learning.jpeg` | Trained logistic-regression model, Navy Blue |
| `00-cleaning.jpeg` | Per-column cleaning controls |
| `07-dashboard-dark.jpeg` | Dashboard, Dark theme |
| `08-dashboard-dark-french.jpeg` | Dashboard, Dark theme, French |

Reproduce them by running the app, loading any dataset, and using the sidebar
**Theme** and **Language** selectors.

## Known limitations

- Only `.csv` and `.xlsx` are supported. Old `.xls` workbooks are not.
- The UI reads the first worksheet only. The loader accepts a `sheet_name`
  argument, but no sheet selector is exposed yet.
- The whole file is held in memory for the session; very large files may exhaust
  memory or exceed Streamlit's upload limit.
- Type detection is heuristic. Date parsing, boolean-like text, and
  numeric-looking text can be ambiguous; the schema shows confidence and reasons
  so uncertain decisions are visible.
- CSV delimiter and encoding detection use common formats only. Unusual encodings
  or layouts may need conversion before upload.
- Import/profiling is read-only. Cleaning happens only on the cleaned working
  copy after an explicit preview and apply.
- Cleaning history is a log, not an undo/redo stack. Resetting is the supported
  way to return to the original dataset.
- Imputation uses simple global statistics (mean, median, mode) or a constant;
  no model-based or group-based imputation is performed. This data cleaning is
  separate from ML preprocessing: the ML module imputes through leakage-safe
  pipelines fitted on the training split only, after the train/test split.
- Boolean conversion accepts only a small, explicit set of values
  (`true/false`, `t/f`, `yes/no`, `y/n`, `0/1`); other values are reported.
- Arithmetic creates numeric columns only; it does not provide a formula engine.
- Mean/median/mode cannot fill an entirely missing column; use a constant.
- Explorer search is a literal substring match, not a regular-expression or
  fuzzy search. Categorical filters show up to 500 options at a time to keep the
  browser payload small; the **Find values** box searches every distinct value,
  so high-cardinality values remain reachable without listing them all.
- Column summary statistics are computed only when the expander toggle is on,
  because that calculation covers every matching row rather than the current
  page. Very large filtered sets can take a moment to summarize.
- The **Is missing** / **Is not missing** controls apply AND logic across the
  selected columns. Selecting the same column in both lists therefore returns no
  rows.
- Explorer export builds the full filtered CSV in memory on demand; extremely
  large result sets can be slow to download. Only the current page is rendered
  in the table, never the full dataset.
- Duplicate identifiers are reported at import but the cleaning page only
  removes full-row duplicates. De-duplicating by key requires a later operation.
- Outliers and negative values are reported by profiling but are not removed
  automatically; review them and use filtering or explicit cleaning instead.
- Invalid emails are detected only when the column name contains "email" and the
  value fails a basic format check; this is not full RFC validation.
- Generic checks do not impose domain rules. For example, a discount above 1 is
  not flagged unless it is statistically unusual in that column.
- Keeping invalid values during conversion produces a mixed-dtype column, which
  may be less convenient for later analysis. Choose "Set to missing" for a
  single numeric/boolean/datetime dtype.
- Fingerprints use exact file bytes. Re-saving the same logical data can produce a
  different fingerprint.
- **Charts** are limited to the eight listed types and an optional top-N
  category cap. Correlation is pairwise numeric correlation; it does not run
  statistical significance tests. Very large scatter plots are sampled
  reproducibly and the sample is reported in the chart caption.
- **Project persistence** stores chart configurations, names, order and dashboard
  flags in a local SQLite database; it never copies the dataset. Opening a
  project against a different file keeps the saved column references and reports
  validation errors for missing columns instead of guessing replacements. The
  database defaults to `.pybi/projects.sqlite3` and can be relocated with
  `PYBI_PROJECT_DB`.
- **Dashboard JSON** stores the layout and KPI/visual definitions, not the data.
  Loading a dashboard against a different dataset may therefore show validation
  errors for columns that no longer exist instead of silently substituting
  another column.
- **Dashboard HTML export** is a static snapshot with Plotly loaded from a CDN;
  interactivity that needs the Streamlit server (filters, add/remove controls)
  is not included.
- **Report PDF** is generated without a PDF rendering library. It contains the
  text, tables and a chart note, while the HTML export contains the actual
  interactive Plotly charts. Report JSON stores the configuration, not the
  computed statistics.
- **Machine learning** is supervised only and trains a single model per run.
  Classification exposes balanced class weights but no resampling/SMOTE, and
  regression offers only Linear Regression. SVC probability estimates use
  sigmoid calibration, and very large SVC/CV runs use a reproducible training
  sample (reported in warnings) while the test split remains untouched.
  Hyperparameter grids are deliberately small. Feature importance reflects the
  encoded feature space (for example one-hot columns), not grouped original
  columns. Saved models are joblib/pickle files and should only be loaded from
  trusted sources.
- **Languages**: French coverage is maintained through the dictionary in
  `pybi/ui/i18n.py`; a newly added English string appears in English until its
  French entry is added. Data values, column names and imported content are
  never translated.
- Streamlit's canvas-based data grid may not fully follow the runtime theme in
  every case; the rest of the interface uses the shared theme tokens.
- Loaded state is session-scoped. Refreshing the browser starts a new session
  without the dataset; there is no database or cloud persistence. Saved
  dashboards, reports and models are files downloaded to disk.

## Notes

- The application is designed to be generic and does not rely on hard-coded,
  domain-specific dataset columns.
- The core analysis workflow uses no database, external API, cloud service or unnecessary dependency. The optional chart-workspace save/reopen control uses a small local SQLite file for chart configuration only; it never stores the dataset.
- No silent data modification is performed during import, profiling, cleaning,
  exploration, visualization, dashboards or reporting: every cleaning change is
  previewed and must be explicitly applied, the explorer and charts are strictly
  read-only, and ML training never edits the source DataFrame.
- All seven analytical workspaces are implemented: import/profiling, cleaning, exploration, visualization, dashboards/KPIs, report building and supervised machine learning, reached from a separate Welcome page. The shared design system, three themes and English/French switcher apply across every page.
