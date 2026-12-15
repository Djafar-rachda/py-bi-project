# PyBI Studio – Installation and Running Guide

This guide explains how to install the required dependencies and launch PyBI Studio locally.

## 1. System Requirements

Before starting, make sure you have:

- Python 3.10 or later
- pip (Python package installer)
- Git (optional, for cloning the repository)
- A modern web browser

## 2. Download the Project

Clone the GitHub repository:

```bash
git clone https://github.com/Djafar-rachda/py-bi-project.git
cd py-bi-project
```

Alternatively, download the repository as a ZIP file and extract it.

## 3. Create a Virtual Environment

A virtual environment isolates the project's dependencies from other Python installations.

Create it:

```bash
python3 -m venv .venv
```

Activate it:

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

## 4. Install Required Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install all project dependencies:

```bash
pip install -r requirements.txt
```

### Main Dependencies

| Package | Purpose |
|---|---|
| Streamlit | Interactive web application |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Plotly | Interactive visualizations |
| Matplotlib | Statistical plotting |
| ReportLab | PDF report generation |
| Scikit-learn | Machine Learning algorithms |
| Joblib | Model serialization |
| OpenPyXL | Excel file support |
| Pytest | Automated testing |

## 5. Run PyBI Studio

From the project root, execute:

```bash
streamlit run app.py
```

The application will start locally.

Open the URL displayed in your terminal, usually:

```text
http://localhost:8501
```

You can now interact with PyBI Studio through your browser.

## 6. Stop the Application

To stop the application, return to the terminal and press:

```text
Ctrl + C
```

## 7. Run Automated Tests (Optional)

To execute the project's automated tests:

```bash
pytest
```

## 8. Troubleshooting

**Problem: Streamlit command not found**

Make sure the virtual environment is activated and install dependencies again:

```bash
pip install -r requirements.txt
```

**Problem: Port already in use**

Run the application using another port:

```bash
streamlit run app.py --server.port 8502
```

**Problem: Python version issues**

Check your installed Python version:

```bash
python --version
```

Use Python 3.10 or later.

---

**PyBI Studio – ING4 Data Visualization Project**  
Developed using Python, Streamlit, Pandas, Plotly and Scikit-learn.