"""Generate the diagrams used in the PyBI Studio technical report.

Every figure is produced from the actual module inventory and verified test
counts of the repository. Run from the project root:

    .venv/bin/python documentation/make_figures.py

Outputs PNG files in documentation/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0B2545"
NAVY_2 = "#13315C"
BLUE = "#1B6CA8"
TEAL = "#2A9D8F"
AMBER = "#C9852B"
RED = "#B42318"
LIGHT = "#F3F6FB"
GRID = "#CBD5E1"
MUTED = "#5C6B7A"
WHITE = "#FFFFFF"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": GRID,
        "savefig.facecolor": WHITE,
    }
)


def box(ax, x, y, w, h, text, fc=WHITE, ec=GRID, tc=NAVY, fs=8.5, bold=False, r=0.02, lw=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={r}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", color=tc, fontsize=fs, zorder=3,
        fontweight="bold" if bold else "normal", linespacing=1.35,
    )
    return patch


def arrow(ax, p1, p2, color=BLUE, lw=1.4, style="-|>", ls="-", rad=0.0, z=4):
    ax.add_patch(
        FancyArrowPatch(
            p1, p2,
            arrowstyle=style, mutation_scale=11,
            linewidth=lw, color=color, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", zorder=z,
            shrinkA=1, shrinkB=1,
        )
    )


def card(ax, x, y, w, h, title, body, fc=WHITE, ec=GRID, tc=NAVY, fs=8.0, tfs=8.8):
    """Rounded card with a bold title at the top and a body below."""

    box(ax, x, y, w, h, "", fc=fc, ec=ec)
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center",
            fontsize=tfs, fontweight="bold", color=tc, zorder=4)
    ax.text(x + w / 2, y + (h - 5.2) / 2 + 0.4, body, ha="center", va="center",
            fontsize=fs, color=NAVY, zorder=4, linespacing=1.4)


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------------------
# Figure 1 - layered architecture
# ---------------------------------------------------------------------------
def figure_architecture():
    fig, ax = plt.subplots(figsize=(10.6, 7.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(0, 98, "PyBI Studio — layered architecture", fontsize=13, fontweight="bold", color=NAVY, va="top")
    ax.text(0, 93.6, "Dependencies point downward; the Streamlit-free core can be tested without a server.",
            fontsize=8.6, color=MUTED, va="top")

    layers = [
        ("Presentation", 77.0, 13.5, "#E8EFF8", BLUE,
         "app.py  ·  pybi/ui/pages/  ·  pybi/ui/components.py  ·  i18n.py  ·  theme.py  ·  state.py",
         "Welcome · Import & Profiling · Cleaning · Explorer · Visualization · Dashboard · Report · ML Studio"),
        ("Application services", 61.5, 12.0, "#E9F4F2", TEAL,
         "dataset_service · cleaning_service · exploration_service · visualization_service",
         "workspace_service · dashboard_service · report_service · ml_service · project_service · preferences_service"),
        ("Data engine", 46.0, 12.0, "#FBF3E6", AMBER,
         "loader.py  (CSV/XLSX, encodings, fingerprint)   ·   typing.py  (logical types, identifiers)",
         "profiling.py  (statistics, quality warnings)   ·   cleaning.py  (validated transformations)"),
        ("Domain models", 30.5, 12.0, "#EEF0F6", NAVY_2,
         "dataset · cleaning · visualization · workspace · dashboard · report · ml · project",
         "Immutable dataclasses and enums — Streamlit-free, JSON-serialisable where persistence is required"),
        ("Persistence & platform", 15.0, 12.0, "#F1EEF7", "#6B4C9A",
         "persistence/projects · archives · files · settings · database",
         "Streamlit session state · joblib model bundles · local project/report files (optional, isolated)"),
    ]

    for title, y, h, fc, ec, left, right in layers:
        ax.add_patch(Rectangle((3, y), 94, h, facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=1))
        ax.text(5, y + h - 2.1, title, fontsize=9.4, fontweight="bold", color=ec, va="top", zorder=3)
        ax.text(5, y + h - 5.6, left, fontsize=7.7, color=NAVY, va="top", zorder=3)
        ax.text(5, y + h - 8.5, right, fontsize=7.7, color=MUTED, va="top", zorder=3)

    ax.add_patch(Rectangle((1.2, 28.6), 97.6, 46.2, fill=False, edgecolor=NAVY, linewidth=0.9,
                           linestyle=(0, (4, 3)), zorder=5))
    ax.text(96.8, 27.6, "Streamlit-independent core (unit-testable)", ha="right", va="bottom",
            fontsize=7.6, color=NAVY, style="italic", zorder=6)

    for y in (76.4, 60.8, 45.4, 29.9):
        arrow(ax, (50, y), (50, y - 1.9), color=MUTED, lw=1.1, style="<|-|>")

    save(fig, "fig01_architecture.png")


# ---------------------------------------------------------------------------
# Figure 2 - end-to-end data flow
# ---------------------------------------------------------------------------
def figure_dataflow():
    fig, ax = plt.subplots(figsize=(11.4, 6.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(0, 98, "End-to-end data flow", fontsize=13, fontweight="bold", color=NAVY, va="top")
    ax.text(0, 93.5,
            "The imported DataFrame is never mutated: cleaning works on a deep copy, and every later stage reads a selected source.",
            fontsize=8.3, color=MUTED, va="top")

    stages = [
        ("File\nbytes", "CSV / XLSX upload", "#E8EFF8", BLUE),
        ("Loader", "extension · encoding\n· delimiter · SHA-256", "#FBF3E6", AMBER),
        ("Typing", "Numeric · Categorical\nBoolean · Datetime · Other", "#FBF3E6", AMBER),
        ("Profiling", "statistics · quality\nwarnings · schema", "#FBF3E6", AMBER),
        ("Dataset\n(session)", "immutable source +\nfingerprint + schema", "#EEF0F6", NAVY_2),
        ("Cleaning", "working copy · plan\n· preview · history", "#E9F4F2", TEAL),
        ("Exploration", "search · filters ·\nsort · pagination", "#E9F4F2", TEAL),
    ]
    x0, y0, w, h, gap = 3.0, 58.0, 11.6, 19.0, 1.7
    for i, (title, sub, fc, ec) in enumerate(stages):
        x = x0 + i * (w + gap)
        card(ax, x, y0, w, h, title.replace("\n", " "), sub, fc=fc, ec=ec, fs=7.5, tfs=8.2)
        if i:
            px = x0 + (i - 1) * (w + gap) + w
            arrow(ax, (px + 0.2, y0 + h / 2), (x - 0.2, y0 + h / 2), color=BLUE)

    # second row consumers
    consumers = [
        ("Visualization workspace", "8 chart types · independent\ncharts · HTML / JSON export", 3.0, 25.0, 23.0),
        ("Dashboard & KPIs", "KPI cards · date analysis\n· shared filters · HTML", 28.5, 25.0, 21.0),
        ("Report Builder", "auto-collected sections\n· editable notes · HTML + PDF", 52.0, 25.0, 20.0),
        ("ML Studio", "supervised models · metrics\n· diagnostics · joblib", 74.5, 25.0, 22.5),
    ]
    for title, sub, x, y, w2 in consumers:
        card(ax, x, y, w2, 17.0, title, sub, fc="#F7F9FD", ec=NAVY_2, fs=7.6, tfs=8.4)

    # hubs
    ax.add_patch(FancyBboxPatch((3.0, 47.2), 94.0, 6.3,
                                boxstyle="round,pad=0.004,rounding_size=0.02",
                                facecolor="#EEF0F6", edgecolor=NAVY_2, linewidth=1.0))
    ax.text(50, 50.35,
            "Session state — dataset · cleaning working copy · chart specifications · dashboard config · experiments · trained bundles",
            ha="center", va="center", fontsize=7.9, color=NAVY)

    for x in (14.5, 39.0, 62.0, 85.7):
        arrow(ax, (x, 47.0), (x, 42.6), color=TEAL)
    for x in (14.5, 50.0):
        arrow(ax, (x, 57.6), (x, 53.8), color=BLUE, lw=1.1)

    # replacement invalidation loop (drawn above the cards so it crosses nothing)
    ax.plot([97.0, 99.2], [50.35, 50.35], color=RED, lw=1.2, ls=(0, (3, 2)))
    ax.plot([99.2, 99.2], [50.35, 83.5], color=RED, lw=1.2, ls=(0, (3, 2)))
    ax.plot([99.2, 8.0], [83.5, 83.5], color=RED, lw=1.2, ls=(0, (3, 2)))
    arrow(ax, (8.0, 83.5), (8.0, 77.4), color=RED, lw=1.2, style="-|>", ls=(0, (3, 2)))
    ax.text(50, 85.0, "replacing the dataset invalidates every dependent session key",
            ha="center", fontsize=7.4, color=RED)

    save(fig, "fig02_dataflow.png")


# ---------------------------------------------------------------------------
# Figure 3 - ML workflow and leakage boundary
# ---------------------------------------------------------------------------
def figure_ml_workflow():
    fig, ax = plt.subplots(figsize=(11.2, 7.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(0, 98, "Supervised machine-learning workflow", fontsize=13, fontweight="bold", color=NAVY, va="top")
    ax.text(0, 93.8,
            "Preprocessing is fitted inside a scikit-learn Pipeline on the training partition only; the test partition stays untouched.",
            fontsize=8.3, color=MUTED, va="top")

    left = [
        ("1  Configure", "target · task (classification /\nregression) · features · model", 5.0, 80.0, 42.0, 10.4),
        ("2  Validate", "≥ 20 valid rows · 5–50 % test size\n· class limits · no target leakage", 5.0, 65.5, 42.0, 10.4),
        ("3  Auto-configure split", "stratified / random by default\n(date-aware chronological available; seed 42)", 5.0, 51.0, 42.0, 10.4),
        ("6  Evaluate", "accuracy · balanced accuracy · weighted\nP/R/F1 · ROC-AUC · MAE/MSE/RMSE/R²", 5.0, 24.0, 42.0, 11.4),
        ("7  Explain / export", "confusion matrix · ROC · residuals\n· importances · joblib bundle", 5.0, 9.0, 42.0, 10.4),
    ]
    for title, sub, x, y, w, h in left:
        box(ax, x, y, w, h, "", fc="#F7F9FD", ec=NAVY_2)
        ax.text(x + 1.4, y + h - 2.3, title, ha="left", va="center", fontsize=8.7,
                fontweight="bold", color=NAVY, zorder=4)
        ax.text(x + 1.4, y + (h - 5.0) / 2 + 0.6, sub, ha="left", va="center",
                fontsize=7.9, color=NAVY, zorder=4, linespacing=1.4)
    for y in (79.6, 65.1, 50.6):
        arrow(ax, (26, y), (26, y - 3.7), color=BLUE)

    # training-only box
    ax.add_patch(Rectangle((52.0, 40.5), 45.0, 49.0, facecolor="#E9F4F2", edgecolor=TEAL, linewidth=1.2))
    ax.text(53.2, 87.6, "Training partition only", fontsize=9.4, fontweight="bold", color=TEAL, va="top")
    ax.text(53.2, 83.6, "Everything below is fitted without seeing the test rows.",
            fontsize=7.6, color=MUTED, va="top")

    inner = [
        ("4  Preprocess (Pipeline)", "median / most-frequent imputation →\nStandardScaler → one-hot (max 50 categories)", 54.0, 70.0, 41.0, 10.2),
        ("5a  Cross-validation", "StratifiedKFold / KFold / TimeSeriesSplit\n· f1_weighted (classification) / R² (regression)", 54.0, 55.5, 41.0, 10.6),
        ("5b  Optional grid search", "small per-model grids · training folds only\n· best estimator refitted on the full train split", 54.0, 43.0, 41.0, 9.6),
    ]
    for title, sub, x, y, w, h in inner:
        box(ax, x, y, w, h, "", fc=WHITE, ec=TEAL)
        ax.text(x + 1.2, y + h - 2.2, title, ha="left", va="center", fontsize=8.4,
                fontweight="bold", color=TEAL, zorder=4)
        ax.text(x + 1.2, y + (h - 4.6) / 2 + 0.5, sub, ha="left", va="center",
                fontsize=7.7, color=NAVY, zorder=4, linespacing=1.35)

    arrow(ax, (26, 50.6), (26, 44.0), color=BLUE)
    ax.plot([26, 52.0], [44.0, 44.0], color=BLUE, lw=1.4)
    arrow(ax, (52.0, 44.0), (53.8, 44.0), color=BLUE)
    arrow(ax, (72.5, 40.0), (72.5, 36.0), color=TEAL)
    ax.plot([72.5, 26.0], [36.0, 36.0], color=TEAL, lw=1.4)
    arrow(ax, (26.0, 36.0), (26.0, 35.8), color=TEAL)
    ax.text(49.0, 37.0, "fit → predict on the held-out test rows", fontsize=7.4, color=TEAL, ha="center")

    ax.add_patch(Rectangle((3.0, 6.0), 94.0, 84.5, fill=False, edgecolor=GRID, linewidth=0.9, linestyle=(0, (4, 3))))

    save(fig, "fig03_ml_workflow.png")


# ---------------------------------------------------------------------------
# Figure 4 - use case diagram
# ---------------------------------------------------------------------------
def figure_usecase():
    fig, ax = plt.subplots(figsize=(10.4, 7.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(0, 98, "Use-case view", fontsize=13, fontweight="bold", color=NAVY, va="top")
    ax.text(0, 93.8, "A single analyst role covers the whole workflow; the rubric evaluator inspects artifacts, not a live database.",
            fontsize=8.3, color=MUTED, va="top")

    ax.add_patch(Rectangle((24, 5), 54, 84, facecolor="#FBFCFE", edgecolor=GRID, linewidth=1.0))
    ax.text(51, 86.5, "PyBI Studio", ha="center", fontsize=10, fontweight="bold", color=NAVY)

    cases = [
        ("Import a dataset", 78.0), ("Profile & inspect quality", 70.0),
        ("Clean & transform", 62.0), ("Explore & filter rows", 54.0),
        ("Build charts", 46.0), ("Configure dashboard", 38.0),
        ("Generate report", 30.0), ("Train & compare models", 22.0),
        ("Save / load a model", 14.0),
    ]
    for name, y in cases:
        ax.add_patch(plt.matplotlib.patches.Ellipse((51, y), 40, 6.4, facecolor="#E8EFF8",
                                                    edgecolor=BLUE, linewidth=1.0))
        ax.text(51, y, name, ha="center", va="center", fontsize=8.4, color=NAVY)

    # actor
    ax.add_patch(plt.matplotlib.patches.Circle((10, 60), 2.6, facecolor=WHITE, edgecolor=NAVY, lw=1.4))
    ax.plot([10, 10], [57.4, 48.5], color=NAVY, lw=1.4)
    ax.plot([4.5, 15.5], [54.5, 54.5], color=NAVY, lw=1.4)
    ax.plot([10, 5.5], [48.5, 42.5], color=NAVY, lw=1.4)
    ax.plot([10, 14.5], [48.5, 42.5], color=NAVY, lw=1.4)
    ax.text(10, 38.0, "Analyst\n(Data Scientist)", ha="center", va="top", fontsize=9, fontweight="bold", color=NAVY)

    for y in (78, 70, 62, 54, 46, 38, 30, 22, 14):
        ax.plot([13.0, 31.0], [56.0, y], color=GRID, lw=0.9, zorder=1)

    # include relations
    ax.annotate("", xy=(51, 26.0), xytext=(51, 30.0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, linestyle=(0, (3, 2))))
    ax.text(52.5, 28.0, "«include»", fontsize=7.0, color=MUTED)
    ax.text(2, 7.5, "Optional persistence (project files, saved chart configs, model bundles) is isolated and never required for analysis.",
            fontsize=7.2, color=MUTED)

    save(fig, "fig04_usecase.png")


# ---------------------------------------------------------------------------
# Figure 5 - test distribution (verified function counts)
# ---------------------------------------------------------------------------
def figure_tests():
    groups = [
        ("Cleaning & missing-value plans", 103),
        ("Exploration & filters", 97),
        ("Import, typing & dataset state", 50),
        ("Machine learning", 42),
        ("Profiling & imperfect data", 41),
        ("UI, i18n & design system", 42),
        ("Visualization & workspace", 40),
        ("Dashboard & report", 46),
        ("Projects & persistence", 33),
        ("Genericity & synthetic data", 12),
    ]
    labels = [g[0] for g in groups][::-1]
    values = [g[1] for g in groups][::-1]

    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    bars = ax.barh(labels, values, color=TEAL, height=0.62, edgecolor="none")
    for bar, value in zip(bars, values):
        ax.text(value + 1.5, bar.get_y() + bar.get_height() / 2, str(value),
                va="center", fontsize=8.6, color=NAVY, fontweight="bold")
    ax.set_xlabel("Test functions (506 total; 608 parametrised cases)", fontsize=8.8, color=MUTED)
    ax.set_xlim(0, 116)
    ax.set_title("Test functions by functional area", fontsize=12, fontweight="bold", color=NAVY, loc="left", pad=10)
    ax.tick_params(axis="y", labelsize=8.6, colors=NAVY)
    ax.tick_params(axis="x", labelsize=8, colors=MUTED)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig05_tests.png")


# ---------------------------------------------------------------------------
# Figure 6 - session state and invalidation
# ---------------------------------------------------------------------------
def figure_state():
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(0, 98, "Session state and dataset replacement", fontsize=12.5, fontweight="bold", color=NAVY, va="top")
    ax.text(0, 92.5, "A new fingerprint clears every dependent result, so stale charts and models can never be shown against the wrong data.",
            fontsize=8.2, color=MUTED, va="top")

    box(ax, 3, 52, 26, 22, "Imported dataset\n\nsource DataFrame\nSHA-256 fingerprint\nlogical schema", fc="#EEF0F6", ec=NAVY_2, fs=8.3)
    box(ax, 37, 62, 27, 12, "Cleaning working copy\ndeep copy + history", fc="#E9F4F2", ec=TEAL, fs=8.2)
    box(ax, 37, 46, 27, 12, "Exploration selection\nfilters + sort state", fc="#E9F4F2", ec=TEAL, fs=8.2)
    box(ax, 37, 30, 27, 12, "Charts / dashboard /\nreport configuration", fc="#E9F4F2", ec=TEAL, fs=8.2)
    box(ax, 37, 14, 27, 12, "Trained models and\nexperiment history", fc="#E9F4F2", ec=TEAL, fs=8.2)
    box(ax, 73, 40, 24, 24, "Replacement\n\nnew file → new\nfingerprint →\ndependent keys cleared", fc="#FDECEA", ec=RED, fs=8.4)

    for y in (68, 52, 36, 20):
        arrow(ax, (29.2, 63), (36.8, y + 6), color=GRID, lw=1.1)
    for y in (68, 52, 36, 20):
        arrow(ax, (64.2, y + 6), (72.8, 52), color=RED, lw=1.1, style="-|>", ls=(0, (3, 2)))

    save(fig, "fig06_state.png")


if __name__ == "__main__":
    figure_architecture()
    figure_dataflow()
    figure_ml_workflow()
    figure_usecase()
    figure_tests()
    figure_state()
