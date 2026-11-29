"""Read-only dataset validation.

Checks: file existence, columns, missing values, duplicate rows, primary-key
uniqueness, foreign-key consistency, data types. Produces a plain-dict report;
never modifies the raw datasets.
"""

import pandas as pd

from .config import FOREIGN_KEYS, PRIMARY_KEYS
from .loader import available_datasets, dataset_path


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def check_file_existence(expected: dict) -> dict:
    rows = [
        {"dataset": name, "path": str(dataset_path(name)), "found": name in present}
        for name in expected
        for present in [available_datasets()]
    ]
    # deduplicate: available_datasets() is constant, so build cleanly
    rows = [{"dataset": n, "path": str(dataset_path(n)), "found": n in available_datasets()}
            for n in expected]
    return {"check": "file_existence", "status": _status(all(r["found"] for r in rows)), "rows": rows}


def check_columns(frames: dict) -> dict:
    rows = []
    for name, df in frames.items():
        if df is None:
            rows.append({"dataset": name, "status": "SKIP", "detail": "file missing"})
        else:
            rows.append({"dataset": name, "status": "INFO",
                         "columns": list(df.columns), "n_columns": df.shape[1]})
    return {"check": "columns", "status": "INFO", "rows": rows}


def check_missing(frames: dict) -> dict:
    rows = []
    for name, df in frames.items():
        if df is None:
            rows.append({"dataset": name, "status": "SKIP", "detail": "file missing"})
            continue
        missing = df.isna().sum()
        total = int(missing.sum())
        worst = {c: int(missing[c]) for c in df.columns if missing[c] > 0}
        rows.append({"dataset": name, "status": _status(total == 0),
                     "total_missing": total, "rows": len(df), "columns_with_missing": worst})
    return {"check": "missing_values",
            "status": _status(all(r.get("total_missing", 1) == 0 for r in rows if r["status"] != "SKIP")),
            "rows": rows}


def check_duplicates(frames: dict) -> dict:
    rows = []
    for name, df in frames.items():
        if df is None:
            rows.append({"dataset": name, "status": "SKIP", "detail": "file missing"})
            continue
        n_dup = int(df.duplicated().sum())
        rows.append({"dataset": name, "status": _status(n_dup == 0),
                     "duplicate_rows": n_dup, "rows": len(df)})
    return {"check": "duplicate_records",
            "status": _status(all(r.get("duplicate_rows", 1) == 0 for r in rows if r["status"] != "SKIP")),
            "rows": rows}


def check_primary_keys(frames: dict) -> dict:
    rows = []
    for name, df in frames.items():
        pk = PRIMARY_KEYS.get(name)
        if df is None:
            rows.append({"dataset": name, "status": "SKIP", "detail": "file missing"})
        elif pk is None:
            rows.append({"dataset": name, "status": "SKIP",
                         "detail": "no single-column PK assumed (see config.py)"})
        elif pk not in df.columns:
            rows.append({"dataset": name, "status": "SKIP",
                         "detail": f"PK column '{pk}' not in columns"})
        else:
            n_null = int(df[pk].isna().sum())
            n_dup = int(df[pk].duplicated().sum())
            ok = n_null == 0 and n_dup == 0
            rows.append({"dataset": name, "pk": pk, "status": _status(ok),
                         "null_keys": n_null, "duplicate_keys": n_dup,
                         "unique_values": int(df[pk].nunique())})
    ran = [r for r in rows if r["status"] in ("PASS", "FAIL")]
    return {"check": "primary_key_uniqueness",
            "status": _status(all(r["status"] == "PASS" for r in ran)) if ran else "SKIP",
            "rows": rows}


def check_foreign_keys(frames: dict) -> dict:
    rows = []
    for child, child_col, parent, parent_col in FOREIGN_KEYS:
        cdf, pdf = frames.get(child), frames.get(parent)
        if cdf is None or pdf is None:
            rows.append({"constraint": f"{child}.{child_col} -> {parent}.{parent_col}",
                         "status": "SKIP", "detail": "table missing"})
        elif child_col not in cdf.columns or parent_col not in pdf.columns:
            rows.append({"constraint": f"{child}.{child_col} -> {parent}.{parent_col}",
                         "status": "SKIP", "detail": "column missing"})
        else:
            orphans = cdf[~cdf[child_col].isin(pdf[parent_col].dropna()) & cdf[child_col].notna()]
            n_orph = len(orphans)
            rows.append({"constraint": f"{child}.{child_col} -> {parent}.{parent_col}",
                         "status": _status(n_orph == 0), "orphan_rows": n_orph})
    ran = [r for r in rows if r["status"] in ("PASS", "FAIL")]
    return {"check": "foreign_key_consistency",
            "status": _status(all(r["status"] == "PASS" for r in ran)) if ran else "SKIP",
            "rows": rows}


def check_dtypes(frames: dict) -> dict:
    rows = []
    for name, df in frames.items():
        if df is None:
            rows.append({"dataset": name, "status": "SKIP", "detail": "file missing"})
        else:
            rows.append({"dataset": name, "status": "INFO",
                         "dtypes": {c: str(t) for c, t in df.dtypes.items()},
                         "rows": len(df)})
    return {"check": "data_types", "status": "INFO", "rows": rows}


def validate_all(frames: dict, expected: dict) -> dict:
    """Run every check and return the full report dict."""
    checks = [
        check_file_existence(expected),
        check_columns(frames),
        check_missing(frames),
        check_duplicates(frames),
        check_primary_keys(frames),
        check_foreign_keys(frames),
        check_dtypes(frames),
    ]
    decisive = [c["status"] for c in checks if c["status"] in ("PASS", "FAIL")]
    overall = "PASS" if decisive and all(s == "PASS" for s in decisive) else (
        "FAIL" if "FAIL" in decisive else "SKIP")
    return {"overall": overall, "checks": checks}
