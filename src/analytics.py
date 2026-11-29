"""ML forecasting + resource-pressure scoring (pure functions, no UI)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGETS = {"ICU occupancy (%)": "icu_occupancy_pct",
           "Elective waiting time (weeks)": "elective_wait_weeks"}

BASE_FEATURES = ["beds_per_1000", "ed_4hr_pct", "doctors_per_1000",
                 "nurses_per_1000", "vacancy_rate_pct", "burnout_index",
                 "year", "quarter"]
WF_COLS = ["doctors_per_1000", "nurses_per_1000", "vacancy_rate_pct", "burnout_index"]


def with_workforce(fact: pd.DataFrame, workforce: pd.DataFrame) -> pd.DataFrame:
    """Left-join sparse workforce survey onto quarterly facts; median-impute."""
    df = fact.merge(workforce[["system_id", "date_id"] + WF_COLS],
                    on=["system_id", "date_id"], how="left")
    for c in WF_COLS:
        df[c] = (df[c].fillna(df.groupby("system_id")[c].transform("median"))
                       .fillna(df[c].median()))
    return df


def train_predict(df: pd.DataFrame, target: str):
    """Ridge regression with chronological 75/25 split.

    Categorical effects (pandemic phase, country) one-hot encoded; per-system
    baseline encoded from TRAIN data only, then mapped onto test (no leakage).
    """
    num = [c for c in BASE_FEATURES if c != target]
    data = df.sort_values("date_id").dropna(subset=num + [target]).copy()
    cut = data["date_id"].quantile(0.75)
    tr, te = data[data.date_id <= cut].copy(), data[data.date_id > cut].copy()
    sys_mean = tr.groupby("system_id")[target].mean().rename("system_baseline")
    data["system_baseline"] = (data["system_id"].map(sys_mean)
                               .fillna(tr[target].mean()))
    tr, te = data[data.date_id <= cut].copy(), data[data.date_id > cut].copy()
    cat = pd.get_dummies(data[["pandemic_phase", "country_name"]],
                         columns=["pandemic_phase", "country_name"])
    feats = num + ["system_baseline"] + list(cat.columns)
    X = pd.concat([data[num + ["system_baseline"]], cat], axis=1)
    model = make_pipeline(StandardScaler(), Ridge())
    model.fit(X.loc[tr.index], tr[target])
    pred = model.predict(X.loc[te.index])
    metrics = {"MAE": float(mean_absolute_error(te[target], pred)),
               "RMSE": float(np.sqrt(mean_squared_error(te[target], pred))),
               "R²": float(r2_score(te[target], pred)),
               "n_train": len(tr), "n_test": len(te),
               "cut_date_id": float(cut), "features": feats}
    out = te[["system_id", "system_name", "country_name",
              "year_quarter", "date_id", target]].copy()
    out["predicted"] = pred
    return metrics, out


def _norm(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def recommend(r) -> str:
    recs = []
    if r["vacancy_rate_pct"] >= 10:
        recs.append("urgent recruitment drive (vacancy ≥10%)")
    if r["burnout_index"] >= 65:
        recs.append("burnout intervention: workload review + wellbeing support")
    if r["doctors_per_1000"] < 2.5:
        recs.append("raise doctor density via retention / international recruitment")
    if r["nurses_per_1000"] < 7:
        recs.append("expand nursing pipeline")
    if r["icu_occupancy_pct"] >= 85:
        recs.append("add ICU surge capacity / defer elective load")
    return "; ".join(recs) if recs else "stable — maintain monitoring"


def pressure_table(fact: pd.DataFrame, workforce: pd.DataFrame):
    """Transparent 0–100 pressure score on latest quarter per region."""
    latest = int(fact["date_id"].max())
    f = fact[fact.date_id == latest][["system_id", "system_name", "country_name",
        "icu_occupancy_pct", "elective_wait_weeks", "ed_4hr_pct", "beds_per_1000",
        "doctors_per_1000", "nurses_per_1000", "vacancy_rate_pct",
        "burnout_index"]] if set(WF_COLS) <= set(fact.columns) else None
    if f is None:  # workforce lives in separate table → join latest survey per system
        f = fact[fact.date_id == latest][["system_id", "system_name", "country_name",
            "icu_occupancy_pct", "elective_wait_weeks", "ed_4hr_pct", "beds_per_1000"]]
        w = (workforce.sort_values("date_id").groupby("system_id").tail(1)
             [["system_id"] + WF_COLS])
        f = f.merge(w, on="system_id", how="left")
    df = f.copy()
    df["pressure_score"] = (100 * (
        0.30 * _norm(df["vacancy_rate_pct"]) + 0.30 * _norm(df["burnout_index"]) +
        0.15 * (1 - _norm(df["doctors_per_1000"])) +
        0.15 * (1 - _norm(df["nurses_per_1000"])) +
        0.10 * _norm(df["icu_occupancy_pct"]))).round(1)
    df["recommendation"] = df.apply(recommend, axis=1)
    return df.sort_values("pressure_score", ascending=False), latest
