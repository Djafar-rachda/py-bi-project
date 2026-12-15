<!-- COVER_START -->
TITLE: PyBI Studio
SUBTITLE: Design and Development of a Generic Business Intelligence and Machine Learning Application
KIND: Technical Report
AUTHOR: [TO COMPLETE: Student full name]
INSTITUTION: [TO COMPLETE: University or engineering school]
PROGRAM: [TO COMPLETE: Programme, level and academic department]
SUPERVISOR: [TO COMPLETE: Supervisor name and title]
YEAR: [TO COMPLETE: Academic year]
<!-- COVER_END -->

<!-- PAGEBREAK -->

# Abstract

Business intelligence (BI) and machine learning (ML) are usually taught and practised with different tools: a spreadsheet or a dashboard product for descriptive analysis, and a notebook for predictive modelling. This separation forces analysts to duplicate data preparation, loses the traceability of transformations, and makes it difficult to reuse the same cleaned dataset across reporting and modelling. This report presents **PyBI Studio**, a generic, interactive Python application that covers the complete analytical workflow in one workspace: file import, logical type detection, profiling and data-quality review, validated cleaning on a working copy, exploration, multi-chart visualization, KPI dashboards, automatically assembled and editable reports, and supervised machine learning.

The application is built with Streamlit for the user interface, with pandas, scikit-learn and Plotly for the analytical engine, and with matplotlib and ReportLab for rendered report PDFs. Its architecture separates a Streamlit-free core — loaders, type inference, profiling, cleaning rules, visualization specifications, dashboard and report models, and the ML service — from the presentation layer. This boundary makes the behaviour testable without a running server and keeps dataset-specific logic out of the code: no column name, business rule or file schema is hard-coded. Dataset replacement is guarded by a SHA-256 content fingerprint that invalidates every dependent result, and the imported DataFrame is never mutated. Machine-learning preprocessing is fitted inside a scikit-learn `Pipeline` on the training partition only, which prevents test-set leakage; invalid configurations return explicit errors instead of invented metrics.

The implementation comprises approximately 22,300 lines of Python across five architectural layers and is verified by an automated suite of 506 test functions, parametrised into 608 cases, covering loading, typing, profiling, cleaning plans, exploration, visualization, dashboards, automatic reports, ML, multi-domain genericity, large synthetic datasets and headless UI smoke tests. The full suite passes (608 passed) and byte-compilation succeeds. The report documents the algorithms, validation rules, architectural decisions and limitations, and provides installation instructions, a demonstration script and an oral-defence guide.

**Keywords:** business intelligence; data profiling; data cleaning; exploratory data analysis; interactive visualization; dashboards; automated reporting; PDF rendering; supervised machine learning; scikit-learn; Streamlit; software architecture; automated testing.

<!-- PAGEBREAK -->

# Table of Contents

<!-- TOC -->

<!-- PAGEBREAK -->

# List of Figures

<!-- LIST_OF_FIGURES -->

# List of Tables

<!-- LIST_OF_TABLES -->

# List of Abbreviations

| Abbreviation | Meaning |
|---|---|
| BI | Business Intelligence |
| CSV | Comma-Separated Values |
| CV | Cross-Validation |
| DOCX | Microsoft Word Open XML document |
| EDA | Exploratory Data Analysis |
| HTML | HyperText Markup Language |
| i18n | Internationalisation |
| IQR | Interquartile Range |
| JSON | JavaScript Object Notation |
| KPI | Key Performance Indicator |
| MAE | Mean Absolute Error |
| ML | Machine Learning |
| MSE | Mean Squared Error |
| NB | Naive Bayes |
| OLS | Ordinary Least Squares |
| PDF | Portable Document Format |
| RBF | Radial Basis Function |
| RMSE | Root Mean Squared Error |
| ROC-AUC | Area Under the Receiver Operating Characteristic curve |
| SHA-256 | Secure Hash Algorithm, 256-bit |
| SVC | Support Vector Classifier |
| UI | User Interface |
| XLSX | Microsoft Excel Open XML workbook |

<!-- PAGEBREAK -->
