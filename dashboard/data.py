"""Read-only cached views. File timestamps invalidate snapshots."""
import json
import os
from pathlib import Path

import streamlit as st

from analysis.database import reader
from analysis.kpis import FILTER, reports

DEMO = os.environ.get("RETAILIQ_DEMO") == "1"
ROOT = Path("demo_workspace/data" if DEMO else "data")
DB = ROOT/"retailiq.duckdb"
ART = ROOT/"phase3"


@st.cache_data(max_entries=2, show_spinner="Checking dataset and reports…")
def check_bundle(stamps: tuple) -> str:
    from analysis.artifacts import status
    return status(ROOT, DEMO)


@st.cache_data
def snapshot(version: int) -> dict:
    """Derive available dimensions from the KPI aggregates."""
    r = query(version, {})
    return {key: [v[col] for v in r[group] if v[col] is not None]
            for key, group, col in [("regions","region","region"), ("categories","category","category"),
                                    ("years","annual","yr")]}


@st.cache_data(max_entries=64)
def query(version: int, params: dict) -> dict:
    return reports(DB, **params)


@st.cache_data(max_entries=16)
def lines(version: int, params: dict):
    with reader(DB) as con:
        return con.execute(FILTER + """SELECT row_id, order_id, region, category, profit,
            discount, sales, quantity, order_date, ship_date, returned
            FROM selected ORDER BY row_id""", params).df()


@st.cache_data(max_entries=4)
def artifact(path: Path, stamp: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read(path: Path) -> dict:
    try:
        return artifact(path, path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return {}


@st.cache_data(max_entries=24, show_spinner="Calculating selected metrics…")
def compute(version: int, params: dict, task: str, option: str = "") -> dict:
    """Lazy imports keep the landing page independent of ML and provider SDKs."""
    if task == "forecast":
        from analysis.forecasting import forecast
        return forecast(query(version, params)["monthly"])
    df = lines(version, params)
    if task == "review":
        from analysis.anomaly_detection import detect
        return detect(df, int(option)/100)
    if task == "health":
        from analysis.health_index import index
        return index(df, option)
    from analysis.statistical_analysis import correlations, regional
    return correlations(df) if task == "corr" else regional(df)


@st.cache_data(max_entries=2)
def audit(version: int) -> dict:
    """Read the full snapshot rather than merging filtered counts into the audit."""
    from analysis.validation import validate
    with reader(DB) as con:
        return validate(con.sql("SELECT * FROM orders").df(), con.sql("SELECT * FROM calendar").df())
