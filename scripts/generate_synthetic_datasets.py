"""Generate realistic, deterministic synthetic datasets for acceptance testing.

Run from the project root::

    .venv/bin/python scripts/generate_synthetic_datasets.py

The three domains are deliberately unrelated (retail sales, higher education and
industrial sensors). Each file mixes numeric, categorical, datetime and boolean
columns and injects missing values, duplicates and out-of-range values so the
import, profiling, cleaning, visualization and ML phases can be exercised on
data that is closer to a real export than the tiny hand-written samples.

The largest file is the sales dataset: 60,000 rows × 23 columns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 2024
OUTPUT = Path(__file__).resolve().parents[1] / "sample_data"


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def _inject_missing(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    columns: dict[str, float],
) -> None:
    for column, ratio in columns.items():
        count = int(round(len(frame) * ratio))
        if count <= 0:
            continue
        positions = rng.choice(len(frame), size=count, replace=False)
        frame.loc[frame.index[positions], column] = np.nan


def _duplicate_rows(
    frame: pd.DataFrame, rng: np.random.Generator, count: int
) -> pd.DataFrame:
    if count <= 0:
        return frame
    positions = rng.choice(len(frame), size=count, replace=False)
    duplicates = frame.iloc[positions].copy()
    return pd.concat([frame, duplicates], ignore_index=True)


def build_sales(rows: int = 60_000) -> pd.DataFrame:
    rng = _rng()
    regions = np.array(["North", "South", "East", "West", "Central"])
    countries = np.array(["France", "Germany", "Spain", "Italy", "Belgium"])
    channels = np.array(["Online", "Retail", "Partner", "Marketplace"])
    categories = np.array(["Electronics", "Home", "Outdoor", "Beauty", "Grocery"])
    products = {
        "Electronics": ["Aurora Laptop", "Pulse Headphones", "Nova Monitor"],
        "Home": ["Linen Sofa", "Oak Table", "Cloud Lamp"],
        "Outdoor": ["Trail Tent", "Summit Pack", "River Kayak"],
        "Beauty": ["Glow Serum", "Silk Cream", "Pure Balm"],
        "Grocery": ["Highland Coffee", "Olive Oil", "Sea Salt"],
    }
    segments = np.array(["Consumer", "Small business", "Enterprise"])
    payments = np.array(["Card", "Transfer", "Cash", "Wallet"])
    warehouses = np.array(["WH-A", "WH-B", "WH-C", "WH-D"])
    reps = np.array(
        [f"Rep {index:02d}" for index in range(1, 26)]
    )

    order_date = pd.Timestamp("2023-01-01") + pd.to_timedelta(
        rng.integers(0, 730, rows), unit="D"
    )
    ship_lag = rng.integers(0, 12, rows)
    ship_date = order_date + pd.to_timedelta(ship_lag, unit="D")
    category = rng.choice(categories, rows)
    product = np.array(
        [rng.choice(products[item]) for item in category], dtype=object
    )
    units = rng.integers(1, 9, rows).astype(float)
    unit_price = np.round(
        np.where(
            category == "Electronics",
            rng.normal(420, 90, rows),
            np.where(
                category == "Home",
                rng.normal(180, 45, rows),
                np.where(
                    category == "Outdoor",
                    rng.normal(95, 30, rows),
                    np.where(
                        category == "Beauty",
                        rng.normal(28, 8, rows),
                        rng.normal(14, 4, rows),
                    ),
                ),
            ),
        ),
        2,
    )
    discount = np.round(rng.choice([0.0, 0.05, 0.1, 0.15, 0.2, 0.3], rows), 2)
    revenue = np.round(units * unit_price * (1 - discount), 2)
    unit_cost = np.round(unit_price * rng.uniform(0.45, 0.8, rows), 2)
    cost = np.round(units * unit_cost, 2)
    profit = np.round(revenue - cost, 2)
    age = np.round(rng.normal(41, 14, rows), 0)
    rating = rng.choice([1, 2, 3, 4, 5], rows, p=[0.05, 0.08, 0.18, 0.4, 0.29]).astype(float)
    returned = rng.choice(["true", "false"], rows, p=[0.11, 0.89])

    frame = pd.DataFrame(
        {
            "order_id": [f"ORD-{index:07d}" for index in range(1, rows + 1)],
            "order_date": order_date,
            "ship_date": ship_date,
            "region": rng.choice(regions, rows),
            "country": rng.choice(countries, rows),
            "channel": rng.choice(channels, rows),
            "product_category": category,
            "product_name": product,
            "sku": [
                f"{item.split()[0][:3].upper()}-{rng.integers(1000, 9999)}"
                for item in product
            ],
            "units": units,
            "unit_price": unit_price,
            "discount": discount,
            "revenue": revenue,
            "cost": cost,
            "profit": profit,
            "customer_id": [f"CUST-{rng.integers(1, 18_000):06d}" for _ in range(rows)],
            "customer_age": age,
            "customer_segment": rng.choice(segments, rows, p=[0.7, 0.22, 0.08]),
            "rating": rating,
            "returned": returned,
            "payment_method": rng.choice(payments, rows),
            "warehouse": rng.choice(warehouses, rows),
            "sales_rep": rng.choice(reps, rows),
        }
    )
    _inject_missing(
        frame,
        rng,
        {
            "ship_date": 0.06,
            "discount": 0.04,
            "customer_age": 0.07,
            "rating": 0.08,
            "warehouse": 0.02,
            "revenue": 0.005,
        },
    )
    # Deliberately invalid values for cleaning / outlier scenarios.
    invalid_units = rng.choice(len(frame), 120, replace=False)
    frame.loc[frame.index[invalid_units], "units"] = -rng.integers(1, 4, 120)
    invalid_price = rng.choice(len(frame), 90, replace=False)
    frame.loc[frame.index[invalid_price], "unit_price"] = -np.round(
        rng.uniform(5, 60, 90), 2
    )
    invalid_rating = rng.choice(len(frame), 75, replace=False)
    frame.loc[frame.index[invalid_rating], "rating"] = rng.choice([0.0, 6.0], 75)
    frame.loc[frame.index[:40], "customer_age"] = 150
    return _duplicate_rows(frame, rng, 180)


def build_education(rows: int = 8_000) -> pd.DataFrame:
    rng = _rng()
    programmes = np.array(
        ["Engineering", "Business", "Biology", "Design", "Law", "Physics"]
    )
    departments = np.array(["STEM", "Management", "Life Sciences", "Arts"])
    levels = np.array(["Bachelor", "Master", "Doctorate"])
    terms = np.array(["Autumn", "Spring", "Summer"])
    genders = np.array(["Female", "Male", "Other", "Prefer not to say"])
    scholarships = np.array(["yes", "no"])

    programme = rng.choice(programmes, rows)
    level = rng.choice(levels, rows, p=[0.68, 0.27, 0.05])
    credits_registered = rng.choice([15, 30, 45, 60], rows, p=[0.15, 0.55, 0.2, 0.1])
    attendance = np.clip(rng.normal(0.86, 0.12, rows), 0.15, 1.0)
    assignment = np.clip(rng.normal(68, 14, rows), 0, 100)
    exam = np.clip(rng.normal(66, 16, rows), 0, 100)
    gpa = np.clip(0.55 * assignment / 25 + 0.45 * exam / 25, 0, 4.0)
    credits_earned = np.round(credits_registered * np.clip(gpa / 4 + 0.15, 0.2, 1.0))
    passed = np.where((gpa >= 2.0) & (attendance >= 0.5), "true", "false")

    frame = pd.DataFrame(
        {
            "student_id": [f"STU-{index:06d}" for index in range(1, rows + 1)],
            "academic_year": rng.choice([2021, 2022, 2023, 2024], rows),
            "term": rng.choice(terms, rows),
            "programme": programme,
            "department": np.where(
                np.isin(programme, ["Engineering", "Physics"]),
                "STEM",
                np.where(
                    programme == "Business",
                    "Management",
                    np.where(programme == "Biology", "Life Sciences", "Arts"),
                ),
            ),
            "level": level,
            "study_year": rng.integers(1, 5, rows),
            "age": np.round(rng.normal(22, 4, rows), 0),
            "gender": rng.choice(genders, rows, p=[0.5, 0.45, 0.03, 0.02]),
            "credits_registered": credits_registered,
            "credits_earned": credits_earned.astype(float),
            "gpa": np.round(gpa, 2),
            "attendance_rate": np.round(attendance, 3),
            "assignment_score": np.round(assignment, 1),
            "exam_score": np.round(exam, 1),
            "final_grade": np.round(0.4 * assignment + 0.6 * exam, 1),
            "passed": passed,
            "scholarship": rng.choice(scholarships, rows, p=[0.18, 0.82]),
            "enrolled_on": pd.Timestamp("2019-09-01")
            + pd.to_timedelta(rng.integers(0, 1500, rows), unit="D"),
            "graduation_date": pd.Timestamp("2023-06-30")
            + pd.to_timedelta(rng.integers(-400, 400, rows), unit="D"),
        }
    )
    frame["department"] = np.where(
        rng.random(rows) < 0.01, np.nan, frame["department"]
    )
    _inject_missing(
        frame,
        rng,
        {
            "gpa": 0.03,
            "attendance_rate": 0.05,
            "exam_score": 0.04,
            "scholarship": 0.02,
            "graduation_date": 0.09,
            "credits_earned": 0.02,
        },
    )
    # Invalid values: impossible GPA, attendance > 100% and negative credits.
    frame.loc[frame.index[:25], "gpa"] = 5.0
    frame.loc[frame.index[25:45], "attendance_rate"] = 1.45
    frame.loc[frame.index[45:70], "credits_earned"] = -30
    frame.loc[frame.index[70:90], "age"] = 99
    return _duplicate_rows(frame, rng, 60)


def build_industrial_sensors(rows: int = 12_000) -> pd.DataFrame:
    rng = _rng()
    plants = np.array(["Lyon", "Grenoble", "Nantes", "Lille"])
    lines = np.array(["Line A", "Line B", "Line C"])
    machines = np.array([f"M-{index:03d}" for index in range(1, 41)])
    statuses = np.array(["ok", "warning", "fault", "maintenance"])
    alarm_codes = np.array(["", "E01", "E02", "E03", "E04", "E10"])
    operators = np.array([f"Operator {index:02d}" for index in range(1, 21)])
    shifts = np.array(["Morning", "Afternoon", "Night"])

    plant = rng.choice(plants, rows)
    machine = rng.choice(machines, rows)
    temperature = np.clip(rng.normal(62, 8, rows), 20, 95)
    pressure = np.clip(rng.normal(101.3, 4, rows), 80, 125)
    vibration = np.clip(rng.gamma(2.0, 0.85, rows), 0.05, 12)
    humidity = np.clip(rng.normal(48, 12, rows), 5, 95)
    power = np.clip(rng.normal(18, 5, rows), 1, 45)
    rpm = np.clip(rng.normal(1480, 140, rows), 500, 2200)
    flow = np.clip(rng.normal(32, 6, rows), 5, 60)
    quality = np.clip(100 - vibration * 3 - np.abs(temperature - 60), 0, 100)
    status = np.where(
        vibration > 6,
        "fault",
        np.where(vibration > 3.5, "warning", "ok"),
    )
    status = np.where(rng.random(rows) < 0.01, "maintenance", status)

    frame = pd.DataFrame(
        {
            "sensor_id": [f"S-{index:06d}" for index in range(1, rows + 1)],
            "recorded_at": pd.Timestamp("2024-01-01")
            + pd.to_timedelta(rng.integers(0, 365 * 24 * 60, rows), unit="m"),
            "plant": plant,
            "production_line": rng.choice(lines, rows),
            "machine_id": machine,
            "temperature_c": np.round(temperature, 2),
            "pressure_kpa": np.round(pressure, 2),
            "vibration_mm_s": np.round(vibration, 3),
            "humidity_pct": np.round(humidity, 1),
            "power_kw": np.round(power, 2),
            "rpm": np.round(rpm, 0),
            "flow_rate_l_min": np.round(flow, 2),
            "status": status,
            "alarm_code": rng.choice(alarm_codes, rows, p=[0.78, 0.05, 0.05, 0.04, 0.04, 0.04]),
            "maintenance_due": rng.choice(["true", "false"], rows, p=[0.14, 0.86]),
            "operator": rng.choice(operators, rows),
            "shift": rng.choice(shifts, rows),
            "calibration_note": rng.choice(
                ["baseline", "recalibrated", "drift check", "replaced probe"],
                rows,
                p=[0.6, 0.2, 0.15, 0.05],
            ),
            "quality_score": np.round(quality, 2),
        }
    )
    _inject_missing(
        frame,
        rng,
        {
            "temperature_c": 0.03,
            "pressure_kpa": 0.02,
            "vibration_mm_s": 0.04,
            "alarm_code": 0.1,
            "calibration_note": 0.08,
            "quality_score": 0.01,
        },
    )
    # Invalid readings: sensor sentinel values and impossible percentages.
    frame.loc[frame.index[:30], "temperature_c"] = -999
    frame.loc[frame.index[30:60], "pressure_kpa"] = -1
    frame.loc[frame.index[60:90], "humidity_pct"] = 150
    frame.loc[frame.index[90:110], "rpm"] = 0
    return _duplicate_rows(frame, rng, 90)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    datasets = {
        "sales_large.csv": build_sales(),
        "education_large.csv": build_education(),
        "industrial_sensors_large.csv": build_industrial_sensors(),
    }
    for filename, frame in datasets.items():
        path = OUTPUT / filename
        frame.to_csv(path, index=False)
        shape = f"{len(frame):,} × {frame.shape[1]}"
        print(f"{path.name}: {shape}")


if __name__ == "__main__":
    main()
