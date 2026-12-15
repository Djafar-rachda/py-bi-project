# Appendix A — Installation and Execution

## A.1 Prerequisites

- Python 3.11 or newer (the verified environment uses Python 3.14.8).
- `pip` and a virtual environment.
- Approximately 500 MB of disk space for the environment and dependencies.
- A modern browser for the Streamlit interface.

No external database, message broker or native service is required. The optional project store is a local SQLite file managed by the application; deleting it removes saved configurations only, never the source datasets.

## A.2 Installation

From the `pybi-studio/` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The declared dependencies are listed in Table A.1. `requirements.txt` specifies package names rather than exact pins; the versions below are those observed in the verified environment on 15 December 2026.

*Table A.1 — Verified runtime and documentation-build environment.*

| Component | Version | Role |
|---|---|---|
| Python | 3.14.8 | Interpreter used for verification; project declares 3.11+ |
| Streamlit | 1.67.0 | Reactive UI and `AppTest` smoke layer |
| pandas | 3.1.1 | DataFrame operations, I/O and statistics |
| NumPy | 2.5.5 | Numerical primitives |
| Plotly | 7.1.0 | Interactive charts and HTML exports |
| matplotlib | 3.11.2 | Report figure generation and chart images in report PDFs |
| ReportLab | 5.1.3 | Paginated report PDF rendering |
| scikit-learn | 1.9.1 | Estimators, pipelines, splitters and metrics |
| joblib | 1.6.0 | Model-bundle persistence |
| openpyxl | 3.1.5 | XLSX reading and writing |
| pytest | 9.2.0 | Automated verification suite |
| python-docx | 1.2.0 | DOCX report rendering |
| Pillow | 13.0.0 | Image inspection during report rendering |

## A.3 Launch

```bash
streamlit run app.py
```

Streamlit prints a local URL, typically `http://localhost:8501`. The application opens on the **Welcome** page. Use **Start My Project** or the navigation rail to reach a workspace.

## A.4 Verification

Run the same checks that produced the reported evidence:

```bash
.venv/bin/python -m compileall -q pybi tests
.venv/bin/python -m pytest -q
```

Expected outcome for the verification recorded in this report: compile exit code 0 and `608 passed in 234.55s (0:03:54)`. The complete log, including the compile result, is in `documentation/test_run_updated.log`; the earlier 583-case log is retained as `documentation/test_run.log`. To reproduce the illustrative ML runs:

```bash
.venv/bin/python documentation/run_experiments.py
```

The results are written to `documentation/experiment_results.json`.

## A.5 First analysis in five minutes

1. Open **Data Import & Profiling** and load `sample_data/imperfect_audit.csv`.
2. Review the schema, the missing-value warnings and the quality warnings.
3. Open **Data Cleaning & Transformation**, configure a per-column missing plan, preview it, then apply it.
4. Open **Data Explorer**, switch the source to the working dataset, add a filter and inspect a column summary.
5. Open **Data Visualization**, build a bar chart, then a second chart, and reorder them.
6. Open **Dashboard & KPIs**, add two KPI cards and a date analysis, then apply a shared filter.
7. Open **Report Builder**, review the automatically collected sections, edit or reorder one section if needed, then export HTML and PDF.
8. Open **Machine Learning Studio**, load `sample_data/education_large.csv`, select the `passed` target and train Logistic Regression.

## A.6 Troubleshooting

*Table A.2 — Common installation and runtime issues.*

| Symptom | Likely cause | Resolution |
|---|---|---|
| `ModuleNotFoundError: pybi` when running a script | The project root is not on `sys.path` | Run `streamlit run app.py` from the project root, or set `PYTHONPATH=.` |
| Port 8501 already in use | Another Streamlit instance is running | `streamlit run app.py --server.port 8502` |
| Excel file rejected | Missing `openpyxl`, or a legacy `.xls` file | Install requirements; convert `.xls` to `.xlsx` |
| CSV shows one column | Unusual delimiter not in the supported set | Re-export with comma, semicolon, tab or pipe |
| Accented text looks wrong | The encoding chain could not decode the file | Re-export as UTF-8; the selected encoding is displayed in the import summary |
| Tests are slow | Headless UI and ML tests dominate | Run a targeted module, for example `pytest tests/test_ml_p8.py -q` |
| Saved project does not reopen its charts | The dataset changed or columns were renamed | Re-import the original dataset or rebuild the affected charts; the warning names the missing columns |

# Appendix B — Oral Defence Guide

## B.1 Fifteen-minute plan

*Table B.1 — Suggested defence timing.*

| Time | Content | Key message |
|---:|---|---|
| 0:00–1:30 | Problem and objectives | One dataset, one workflow, auditable preparation, leakage-safe modelling |
| 1:30–6:30 | Live demonstration | Import → clean → explore → chart → dashboard → report → ML |
| 6:30–10:00 | Architecture and BI reliability | Streamlit-free core, fingerprint invalidation, validate/preview/apply, warnings |
| 10:00–13:00 | ML workflow and evaluation | Pipeline leakage boundary, splits, metrics, diagnostics, honest failures |
| 13:00–15:00 | Limitations and conclusion | Name the boundaries; explain the trade-offs; state what would come next |

If the jury prefers a shorter demo, show the import, one cleaning preview, one chart, one KPI and one trained model. The architecture and the ML boundary are the two sections that must not be cut.

## B.2 Demonstration script

Use `sample_data/imperfect_audit.csv` for the BI part and `sample_data/education_large.csv` for the ML part. Both are bundled, so the demonstration does not depend on network access.

1. **Welcome.** Show the seven capabilities and click **Start My Project**. State that the action preserves any loaded dataset.
2. **Import.** Load the audit file. Point out the detected encoding, the dimensions, the schema and the quality warnings (missing values, placeholder tokens, invalid emails). Explain that the source is unchanged.
3. **Cleaning.** Open the per-column missing plan. Choose median for a numeric measure and mode for a categorical field. Click **Preview** and read the before/after counts. Apply, then show the history entry and the reset control.
4. **Explorer.** Switch the source to *Working dataset*. Apply a categorical filter, a numeric range and a search term. Show that the matching count and the column summary refer to the filtered subset.
5. **Visualization.** Create a bar chart with Count aggregation and a second chart with a numeric measure. Duplicate, reorder and delete one chart. Mention the 5,000-point and 200-category caps and the warning they produce.
6. **Dashboard.** Add a Count KPI and a Mean KPI. Enable date analysis by month. Apply a shared filter and show that every tile changes together. Export the dashboard HTML if time permits.
7. **Report.** Open Report Builder and show that sections were collected from the dataset, cleaning summary, charts and dashboard context. Edit a section note, reorder or remove a section if needed, regenerate, and export HTML and PDF. Explain that HTML is interactive while PDF is a printable, paginated report with chart images.
8. **ML.** Load the education file. Select `passed`, keep the suggested features and choose Logistic Regression; point out that split, CV and tuning settings are configured automatically from the data. Train, then show the recorded configuration, warnings (if any), accuracy, balanced accuracy, ROC-AUC, the confusion matrix and the classification report. Then explain that grade-derived features make the score optimistic.
9. **Comparison.** Compare Logistic Regression with the calibrated SVC. Point out the SVC training cap warning and the test row count.
10. **Close.** State one limitation you consider most important and the first step you would take to address it.

## B.3 Anticipated questions

*Table B.2 — Defence questions and model answers.*

| Question | Answer |
|---|---|
| Why Streamlit rather than Flask and React? | The project's risk is analytical correctness, not front-end engineering. Streamlit provides widgets, session state and reactive reruns with a small code base, which let the effort go into tested services. The core is Streamlit-free, so the UI could be replaced without rewriting the rules. |
| How do you guarantee that every page uses the same data? | A single `Dataset` object in session state, carrying a SHA-256 fingerprint. Replacement clears every dependent key, and lazy services re-check the fingerprint before reusing a working copy. Charts, dashboards, reports and models therefore cannot outlive their dataset. |
| Two files have the same name but different content. What happens? | The fingerprint is computed from the bytes, not the name, so they are different datasets. Loading the second one invalidates the first one's derived state. |
| Why heuristic typing instead of asking the user for a schema? | Both exist. The heuristic provides a fast, explainable default with confidence and reason; the user can override it through explicit type conversion. A mandatory schema form would make the tool unusable for a quick first look. |
| How do you know the application is generic? | Three unrelated domains and deliberately ambiguous files are tested; production code contains no domain column names; behaviour is driven by logical types and user selections. A search for `gpa`, `temperature`, `profit`, `region`, `student`, `sensor` and similar terms in `pybi/` returns nothing. |
| Explain the cleaning preview/apply mechanism. | The operation is validated and executed on a copy to produce a preview with before/after counts and samples. Applying re-runs the same stored operation on the working copy, appends an immutable history record and clears the preview. If validation fails, nothing is written. |
| What is the biggest remaining reliability risk? | Semantic errors that the code cannot detect: a target-derived feature producing an optimistic model, or a user choosing an inappropriate split. The tool discloses procedural risks and warnings, but domain judgement remains necessary. |
| How do you prevent data leakage? | The split happens before the pipeline is fitted. Imputation, scaling, encoding, cross-validation and grid search are all fitted on the training partition only. The test partition is used once for evaluation. |
| Why report balanced accuracy and ROC-AUC when accuracy is available? | Accuracy and weighted F1 can be dominated by the majority class. In the `returned` run, accuracy is 0.777 but balanced accuracy is 0.501 and ROC-AUC is 0.514 — the model is at chance. Reporting only accuracy would be misleading. |
| Why use weighted F1 for cross-validation? | It is the same objective used for model selection and is robust to label order. It is reported alongside balanced accuracy, which exposes minority-class failure. |
| Why is Linear Regression the only regression model? | It is the clearest baseline and keeps the regression path fully tested. Regularised regression and gradient boosting are the first planned extensions; the estimator factory makes them bounded changes. |
| Why does the report have two export formats? | HTML is the interactive deliverable with Plotly figures. The PDF uses ReportLab and matplotlib to lay out tables, chart images, a footer and page numbers. A small dependency-free text-PDF writer remains as a fallback for minimal environments, so PDF export never depends on a headless browser. |
| What do the tests actually prove? | That the documented behaviours hold for the exercised inputs, including negative and edge cases, across three domains. They do not prove absence of defects, browser-level rendering or performance on arbitrary data. |
| Why no multi-user database? | The project is a single-user analytical tool. Adding authentication, concurrency and migrations would add risk without improving the evaluated workflow. Persistence is optional and isolated. |
| How does the SVC produce probabilities? | `SVC(probability=True)` is deprecated in scikit-learn 1.9. The model is wrapped in `CalibratedClassifierCV` with a sigmoid calibration and three internal folds, so `predict_proba` returns calibrated estimates and ROC-AUC is meaningful. |
| What would you do with one more month? | Add semantic-leakage warnings, regularised/boosted regression, schema mapping on project reopen, per-operation undo and browser-level end-to-end tests — in that order. |
| Which part was hardest, and why? | State invalidation in a reactive UI and the cleaning plan's atomicity. Both are places where a small ordering mistake produces plausible but wrong results, so they required explicit contracts and negative tests. |
| What did the AI assistant do, and how do you know the code? | It drafted and refactored modules, proposed tests and documentation under human direction. Every change was reviewed, executed and tested; the prompt log records the files and the verification. I can explain any critical path without notes. |

# Appendix C — Manual Completion Checklist

The following items are outside the generated content and must be completed by the student before submission.

*Table C.1 — Items requiring manual completion.*

| Item | Where | Status |
|---|---|---|
| Student full name | Cover page | [TO COMPLETE] |
| University or school | Cover page | [TO COMPLETE] |
| Programme, level and department | Cover page | [TO COMPLETE] |
| Supervisor name and title | Cover page | [TO COMPLETE] |
| Academic year | Cover page | [TO COMPLETE] |
| Institutional logo (if required) | Cover page | [TO COMPLETE] |
| Declaration of authorship / honour code (if required) | Front matter | [TO COMPLETE] |
| Prompt log | Separate deliverable, Appendix D format | [TO COMPLETE] |
| Screenshot recapture (if the UI changed after this report) | Figures 8–13 and 15 were recaptured from the current UI on 15 December 2026; other captures remain from the earlier verified revision | [DONE FOR AFFECTED FIGURES] |
| Check that no placeholder remains | Whole document | [TO COMPLETE] |
| Verify DOCX and PDF open and paginate correctly | Exported files | [TO COMPLETE] |
| Verify the reported commands on the submission machine | Appendix A | [TO COMPLETE] |

## C.1 Screenshot inventory

All screenshots in `docs/screenshots/` are genuine application captures. The affected Explorer, Visualization, Dashboard, Report Builder and ML Studio figures were recaptured on 15 December 2026 after the UI simplifications; the remaining images document the earlier verified revision. They are used as follows.

*Table C.2 — Screenshot inventory.*

| File | Page | Figure |
|---|---|---|
| `09-welcome.jpeg` | Welcome | Figure 3 |
| `01-import-profiling.jpeg` | Data Import & Profiling | Figure 6 |
| `00-cleaning.jpeg` | Data Cleaning & Transformation | Figure 7 |
| `02-data-explorer.jpeg` | Data Explorer | Figure 8 |
| `03-visualization.jpeg` | Data Visualization | Figure 9 |
| `04-dashboard.jpeg` | Dashboard & KPIs | Figure 10 |
| `05-report-builder.jpeg` | Report Builder | Figure 13 |
| `06-machine-learning.jpeg` | Machine Learning Studio | Figure 15 |
| `07-dashboard-dark.jpeg` | Dashboard, dark theme | Figure 11 |
| `08-dashboard-dark-french.jpeg` | Dashboard, dark theme, French UI | Figure 12 |

Figures 11 and 12, in Chapter 6, provide the theme and language evidence: the same dashboard configuration renders coherently in a dark theme and in French. They are not decorative; they demonstrate that presentation is token-driven and that switching language does not reset the analysis.

## C.2 Theme and language evidence

The application exposes three themes (Navy Blue, Light, Dark) and two interface languages (English, Français). English is the default, and untranslated strings fall back to English rather than showing a missing key. The theme drives the shell and the Plotly figures; the language switch changes labels without resetting the dataset or the analytical state.

## C.3 Final verification

Before submission, run:

```bash
.venv/bin/python -m compileall -q pybi tests
.venv/bin/python -m pytest -q
```

Then open the DOCX and the PDF, verify that the cover placeholders are replaced, that the table of contents lists the nine chapters and the appendices, that all figures render at a readable size, and that no table is split in a way that separates a header from its rows. The lists of figures and tables in this report are generated from the captions, so adding or removing a figure requires regenerating the document with `documentation/build_report.py`.

# Appendix D — Prompt Log Template

The prompt log is a separate deliverable. It should be a CSV or spreadsheet with one row per meaningful change, using the fields of Table 32. The header below is provided as `documentation/prompt_log_template.csv`.

```text
prompt_id,date,phase,intent,constraints,prompt_summary,files_touched,verification,outcome,human_review,artefact
```

## D.1 Field guidance

*Table D.1 — Prompt log field guidance.*

| Field | Guidance | Example of the level of detail |
|---|---|---|
| `prompt_id` | Sequential, never reused | `P-014` |
| `date` | ISO 8601 | `2026-11-03` |
| `phase` | One of: requirements, design, implementation, test, documentation, fix | `implementation` |
| `intent` | One sentence, written by the developer | "Prevent stale cleaning sessions when the dataset changes." |
| `constraints` | Rules the assistant had to respect | "Do not import Streamlit in the service; keep the existing public API." |
| `prompt_summary` | A concise summary, not a fabricated verbatim transcript | "Add a fingerprint check and a regression test for session reuse." |
| `files_touched` | Exact relative paths, separated by semicolons | `pybi/services/cleaning_service.py; tests/test_cleaning_service.py` |
| `verification` | Command and observed result | `pytest tests/test_cleaning_service.py -q` → 18 passed |
| `outcome` | Accepted, revised or rejected, with the reason | "Revised: first proposal recreated the session on every call; changed to compare fingerprints." |
| `human_review` | What the developer checked | "Read the diff; confirmed the working copy is not mutated; ran the full cleaning suite." |
| `artefact` | Test, figure, report section or commit-like identifier | `test_cleaning_service.py::test_session_recreated_on_fingerprint_change` |

## D.2 Retention and honesty rules

1. **Record at the time of the change.** A log reconstructed at the end of the project is a narrative, not evidence.
2. **Record rejections.** They demonstrate judgement more convincingly than accepted changes.
3. **Never invent a verification result.** If a command was not run, say so; an unverified change is a finding, not a failure to hide.
4. **Keep the log consistent with the repository.** `files_touched` must exist, and `verification` must be reproducible from the submitted tree.
5. **Protect personal data.** Do not paste credentials, API keys or private datasets into the log; summarise the prompt instead.
6. **Cross-reference the report.** Use the phase names of Table 33 so that the log and the report can be read together during the defence.

The log is assessed on traceability, not on volume. Twenty precise records with commands and outcomes are stronger than two hundred summaries without evidence.

<!-- PAGEBREAK -->
