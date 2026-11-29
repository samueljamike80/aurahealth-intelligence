"""Loading, validation and integration (cached). Accepts datasets/raw/ or datasets/."""
from pathlib import Path

import pandas as pd
import streamlit as st

REQUIRED = ["country.csv", "date.csv", "health_system.csv",
            "fact_health_performance.csv", "workforce.csv"]


def find_data_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    for d in (root / "datasets" / "raw", root / "datasets"):
        if (d / "fact_health_performance.csv").exists():
            return d
    return root / "datasets" / "raw"


@st.cache_data(show_spinner="Loading datasets…")
def load_all() -> dict:
    d = find_data_dir()
    missing = [f for f in REQUIRED if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing files: {missing}. Place them in datasets/raw/ "
            f"(exact filenames). Looked in: {d}")
    return {f[:-4]: pd.read_csv(d / f) for f in REQUIRED}


@st.cache_data(show_spinner="Integrating datasets…")
def get_fact() -> pd.DataFrame:
    """Star-schema join via canonical route fact → health_system → country, + date."""
    t = load_all()
    hs = t["health_system"].drop(columns=["country_id"])  # avoid ambiguous country path
    return (t["fact_health_performance"]
            .merge(hs, on="system_id")
            .merge(t["country"], on="country_id")
            .merge(t["date"], on="date_id"))
