# Chapter 9 — AI Prompt Traceability, Discussion and Conclusion

## 9.1 Why prompt traceability matters

An AI-assisted software project raises a legitimate question: which decisions were made by the developer, which were proposed by the assistant, and how was each proposal verified? Traceability answers that question with evidence rather than recollection. It is not a transcript of every message; it is a structured record that links an intent to the artefacts it produced and to the check that accepted or rejected it. The rubric assigns this criterion 10 %, which reflects the difference between using an assistant productively and being unable to explain the resulting code.

The project treats traceability as a **separate deliverable**, maintained alongside the code and summarised here. This chapter defines the record model, explains how the records connect to the repository, and states what the report does and does not claim. No prompt is reconstructed or invented: an inaccurate log would be worse than no log.

## 9.2 Development context and disclosure

The application was developed with the support of an AI coding assistant under human direction. The assistant was used for activities such as drafting and refactoring modules, proposing tests, generating documentation and reviewing consistency; the human developer selected the requirements, accepted or rejected proposals, ran the verification commands and remains responsible for the submitted code. The assistant had access to the repository and produced changes as files, which makes the outcome inspectable and testable independently of the conversation.

This disclosure matters for the oral defence. A candidate must be able to explain any line of the submitted code, including code produced with assistance. The recommended preparation is to walk through the critical paths — fingerprint invalidation, the cleaning preview/apply cycle, the leakage boundary and the metric computation — without notes, and to be able to justify why each design choice was made.

## 9.3 Traceability record model

Each record captures one meaningful unit of work. A unit is not necessarily one message; it is a change with a single purpose that can be verified independently. Table 32 defines the fields.

*Table 32 — Fields of the prompt traceability record.*

| Field | Required content | Why it is needed |
|---|---|---|
| `prompt_id` | Stable identifier, for example `P-012` | Allows the report and the log to cross-reference |
| `date` | ISO date | Establishes chronology |
| `phase` | Requirement, design, implementation, test, documentation or fix | Shows the distribution of AI assistance |
| `intent` | One-sentence goal in the developer's words | Separates the goal from the assistant's proposal |
| `constraints` | Non-negotiable rules given to the assistant | Demonstrates engineering judgement |
| `prompt_summary` | Concise summary of what was asked (not necessarily verbatim) | Makes the record readable |
| `files_touched` | Exact paths created or modified | Links the record to the repository |
| `verification` | Command run and observed outcome | Proves the change was checked |
| `outcome` | Accepted / revised / rejected, with reason | Shows critical evaluation |
| `human_review` | What the developer checked line by line | Demonstrates ownership |
| `artefact` | Test name, screenshot, report section or commit-like identifier | Connects the record to evidence |

The unit of traceability is the **change**, not the token. A record that lists 40 files and says "implemented the app" is not traceable. A record that says "add a fingerprint check to cleaning-session reuse; files: `cleaning_service.py`, `test_cleaning_service.py`; command: `pytest tests/test_cleaning_service.py`; outcome: 18 passed" is traceable.

## 9.4 Traceability matrix

Table 33 is the index that the separate prompt log should populate. It lists the phases of the project, the artefacts they should have produced and the verification that should accompany them. The status column is completed from the actual log; it is deliberately not pre-filled, because doing so would fabricate evidence.

*Table 33 — Traceability index to be completed from the prompt log.*

| Phase | Expected artefacts | Verification evidence | Log status |
|---|---|---|---|
| Requirements | Requirement list, scope decisions | Review against rubric | To be recorded |
| Architecture | Module boundaries, data-flow decisions | Import-direction check, design review | To be recorded |
| Loading and typing | `loader.py`, `typing.py`, tests | Loader/typing test runs | To be recorded |
| Profiling | `profiling.py`, warning catalogue | Profiling tests | To be recorded |
| Cleaning | Engine, service, preview/apply tests | Cleaning suite | To be recorded |
| Exploration | Service, page, genericity tests | Exploration suite | To be recorded |
| Visualization | Chart service, workspace, tests | Visualization suite | To be recorded |
| Dashboard and report | Services, exporters, tests | Dashboard/report suite | To be recorded |
| Machine learning | Pipeline, metrics, diagnostics, tests | ML suite, illustrative runs | To be recorded |
| Genericity | Multi-domain and edge-case tests | Full suite | To be recorded |
| Documentation | Report, README, screenshots | Build and visual review | To be recorded |
| Fixes and refactors | Targeted changes | Regression command and result | To be recorded |

The matrix is intentionally coarse. The separate log contains the individual records; the matrix shows that every phase has a corresponding artefact and a corresponding check. A missing row is a visible gap, which is the point of a traceability instrument.

## 9.5 From traceability to defence

Three questions are likely in the oral defence, and the log should make them answerable without ambiguity.

**"What did the AI actually write?"** The honest answer is a distribution: some modules were drafted with assistance, some were substantially rewritten, and some were written directly. The log's `files_touched` and `outcome` fields make this concrete. The candidate should be able to open any listed file and explain its logic.

**"How did you verify it?"** The `verification` field must contain a command and an observed result, not "it looked right". The 608-case suite and the compile check are the global evidence; individual records should point to the targeted subset that was run at the time.

**"What did you reject, and why?"** Rejected proposals are the strongest evidence of judgement. A log that records only accepted changes looks like a transcript; a log that records a rejected design (for example, fitting preprocessing before the split because it was simpler) demonstrates that the developer understood the trade-off.

## 9.6 Discussion against the objectives

Table 34 evaluates the six objectives of Chapter 1 against the implemented evidence.

*Table 34 — Objective attainment.*

| Objective | Status | Evidence | Remaining gap |
|---|---|---|---|
| O1 Generic import and profiling | Achieved | CSV/XLSX loader, encodings, delimiter sniffing, fingerprint, schema, profile, warnings | First worksheet only; in-memory loading |
| O2 Conservative type detection | Achieved | Ordered heuristics, confidence, reason, identifier protection | Heuristic, not semantic; user override required in ambiguous cases |
| O3 Auditable cleaning | Achieved | Eight operations, atomic validation, preview, before/after summary, history, reset, export | No per-operation undo; no key-based dedupe |
| O4 Reliable BI outputs | Achieved | Explorer, eight chart families, multi-chart workspace, automatically included dashboard charts, automatic editable reports, HTML/charted-PDF exports | No cross-filtering; standalone chart image export is not offered; report edits are session-bound |
| O5 Complete supervised ML workflow | Achieved | Six estimators, service-level split strategies, automatic training defaults, leakage-safe pipeline, CV, metrics, diagnostics, comparison, save/load, prediction | No regularised regression, no resampling; the UI does not expose split or tuning controls |
| O6 Quality and genericity | Achieved | 608 passing cases, compile check, three domains, edge cases, large files, manual browser walkthrough | No formal verification; no automated browser regression suite; single platform |

The table is deliberately not a list of unqualified successes. Each "achieved" row is paired with a remaining gap, because the value of the evaluation depends on the precision of its limits.

## 9.7 Consolidated limitations

Machine-learning systems carry hidden technical debt that extends well beyond the model code [14]. Table 35 consolidates the limitations stated throughout the report and the mitigation that exists for each. This table is the reference for the defence: it is better to name a limitation and explain the trade-off than to be surprised by the question.

*Table 35 — Consolidated limitations and mitigations.*

| Area | Limitation | Mitigation / rationale |
|---|---|---|
| Data size | Files are held in memory | Documented; large files are supported in practice, not unbounded |
| Excel | Only the first worksheet is read | Explicit in the loader; multi-sheet selection is future work |
| Typing | Heuristic; ambiguous columns may need override | Confidence and reason are shown; explicit conversion is available |
| Cleaning | No model-based imputation | Mean/median/mode/constant are explainable and testable |
| Cleaning | No per-operation undo | Preview before apply, reset to source, export intermediate copy |
| Duplicates | Whole-row only | Key-based dedupe requires a business rule; out of scope |
| Persistence | Dataset is session-only | Configurations can be saved; the dataset is re-imported |
| Visualization | 5,000-point and 200-category display caps | Warning states the truncation; filters and aggregation remain exact |
| Visualization | No standalone image export | Interactive HTML is the deliverable; report PDFs embed internally rendered chart images |
| Dashboard | No cross-filtering or drill-down | Shared global filters keep tiles consistent |
| Report | Edits are session-bound and collection rebuilds on state changes | HTML/PDF are regenerated from current state; no report-file load/save controls are exposed |
| ML | Supervised only; one regression model | Scope decision; the classification catalogue is broader |
| ML | Semantic leakage cannot be detected automatically | Documented protocol; illustrative runs show the risk |
| ML | Joblib bundles are not a security boundary | Load only trusted files; type validation is not sandboxing |
| Platform | Single-user, local | Appropriate for the project; no authentication or concurrency claims |

## 9.8 Future work

The limitations suggest a prioritised roadmap. The first priority is **semantic leakage assistance**: detecting columns whose values are deterministically derived from the target, or whose names and distributions suggest post-outcome information, and warning the user before training. This would extend the current procedural guarantee with a heuristic semantic check.

The second priority is **richer regression**: regularised linear models, gradient boosting and support-vector regression, with the same pipeline and metric contract. The model catalogue and the estimator factory already make this a bounded change.

The third priority is **stronger persistence**: saving a project together with a content hash and a column mapping, so that reopening against a renamed or reordered schema is explicit rather than name-based. This would build on the existing fingerprint and project modules without changing the analysis core.

Further work includes multi-sheet Excel selection, per-operation undo, key-based deduplication with a user-selected key and survivor rule, cross-filtering in dashboards, standalone chart image export, persisted report edits with explicit load/save controls, and an automated browser-based end-to-end test layer. None of these is required to validate the current design; each addresses a limitation that is already documented.

## 9.9 Conclusion

PyBI Studio demonstrates that a generic analytical workflow can be both useful and trustworthy. The application imports arbitrary tabular files, detects their structure conservatively, profiles their quality, cleans them through validated and measured operations, explores and visualises them, composes dashboards and reports, and trains supervised models with a leakage-safe pipeline. The same code serves retail, education and industrial telemetry without a domain-specific branch.

The reliability argument rests on four properties: the source data is never mutated, operations are validated and previewed before they are applied, every dataset is fingerprinted and every dependent result is invalidated on replacement, and failures are returned as explicit results rather than hidden behind defaults. The machine-learning argument rests on a strict boundary between training and test data, task-appropriate metrics, diagnostic figures and honest warnings when a computation is capped, skipped or statistically meaningless.

The evidence is reproducible: 608 passing tests, a successful byte-compilation, a multi-domain dataset portfolio, and five genuine model runs whose limitations are analysed rather than celebrated. The report has also stated what the system does not do. That boundary — session-only data, heuristic typing, whole-row deduplication, supervised learning only, session-bound report edits — is part of the contribution, because a tool that knows its limits can be trusted within them.

The most important lesson is architectural rather than statistical. Separating a testable core from a reactive interface, modelling expected failures as values, and treating state invalidation as a first-class concern made it possible to add seven analytical workspaces without losing control of correctness. That lesson generalises beyond this application: reliability in data software is mostly the discipline of making silent failure impossible.

# References

[1] R. Kimball and M. Ross, *The Data Warehouse Toolkit: The Definitive Guide to Dimensional Modeling*, 3rd ed. Indianapolis, IN: Wiley, 2013.

[2] B. Shneiderman, "The Eyes Have It: A Task by Data Type Taxonomy for Information Visualizations," in *Proceedings of the IEEE Symposium on Visual Languages*, Boulder, CO, 1996, pp. 336–343.

[3] S. Few, *Information Dashboard Design: Displaying Data for At-a-Glance Monitoring*, 2nd ed. Burlingame, CA: Analytics Press, 2013.

[4] W. McKinney, "Data Structures for Statistical Computing in Python," in *Proceedings of the 9th Python in Science Conference*, Austin, TX, 2010, pp. 56–61.

[5] C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585, no. 7825, pp. 357–362, 2020.

[6] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[7] Plotly Technologies Inc., "Plotly Python Open Source Graphing Library," 2026. [Online]. Available: https://plotly.com/python/

[8] Streamlit Inc., "Streamlit Documentation," 2026. [Online]. Available: https://docs.streamlit.io/

[9] ISO/IEC, *ISO/IEC 25010:2011 — Systems and software engineering — Systems and software Quality Requirements and Evaluation (SQuaRE) — System and software quality models*, Geneva: ISO, 2011.

[10] J. W. Tukey, *Exploratory Data Analysis*. Reading, MA: Addison-Wesley, 1977.

[11] S. Kaufman, S. Rosset, and C. Perlich, "Leakage in Data Mining: Formulation, Detection, and Avoidance," *ACM Transactions on Knowledge Discovery from Data*, vol. 6, no. 4, article 15, 2012.

[12] L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[13] R. Kohavi, "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection," in *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, Montreal, 1995, pp. 1137–1143.

[14] D. Sculley et al., "Hidden Technical Debt in Machine Learning Systems," in *Advances in Neural Information Processing Systems 28*, 2015, pp. 2503–2511.

[15] E. Gamma, R. Helm, R. Johnson, and J. Vlissides, *Design Patterns: Elements of Reusable Object-Oriented Software*. Reading, MA: Addison-Wesley, 1994.

[16] R. C. Martin, *Clean Architecture: A Craftsman's Guide to Software Structure and Design*. Boston, MA: Prentice Hall, 2017.

[17] Python Software Foundation, "Python 3 Documentation," 2026. [Online]. Available: https://docs.python.org/3/

<!-- PAGEBREAK -->
