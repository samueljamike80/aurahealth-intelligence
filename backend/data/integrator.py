"""Read-only data integration: join facts to dimensions on canonical paths.

Canonical rule (avoids the ambiguous country path): country attributes ALWAYS
come via health_system (fact -> health_system -> country). If a fact table also
carries its own country_id, it is consistency-checked against the
health_system route, never used as a second join path.
"""

import pandas as pd


def _require_columns(df: pd.DataFrame, cols: list, table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Table '{table}' lacks columns {missing}. "
            "Align backend/data/config.py with DATA_DICTIONARY.md."
        )


def join_via_health_system(fact: pd.DataFrame, systems: pd.DataFrame,
                           countries: pd.DataFrame, dates: pd.DataFrame,
                           fact_name: str = "fact") -> pd.DataFrame:
    """Integrate one fact table: fact -> health_system -> country + date."""
    _require_columns(fact, ["system_id", "date_id"], fact_name)
    _require_columns(systems, ["system_id"], "health_system")
    _require_columns(dates, ["date_id"], "date")

    out = fact.merge(systems, on="system_id", how="left", suffixes=("", "_system"))

    # Ambiguous-path guard: a fact-level country_id must agree with the
    # health_system route, then is dropped in favour of the canonical path.
    if "country_id" in fact.columns and "country_id" in systems.columns:
        mismatch = out["country_id"].notna() & out["country_id_system"].notna() & (
            out["country_id"] != out["country_id_system"])
        if mismatch.any():
            raise ValueError(
                f"{fact_name}: {int(mismatch.sum())} rows disagree between "
                f"{fact_name}.country_id and health_system.country_id. "
                "Resolve against DATA_DICTIONARY.md before integrating."
            )
        out = out.drop(columns=["country_id"]).rename(
            columns={"country_id_system": "country_id"})

    sys_country_col = "country_id" if "country_id" in out.columns else None
    if countries is not None and sys_country_col and "country_id" in countries.columns:
        out = out.merge(countries, on="country_id", how="left", suffixes=("", "_country"))
    if dates is not None and "date_id" in dates.columns:
        out = out.merge(dates, on="date_id", how="left", suffixes=("", "_date"))
    return out


def integrate_performance(frames: dict) -> pd.DataFrame:
    """fact_health_performance -> health_system -> country + date."""
    for t in ("fact_health_performance", "health_system", "country", "date"):
        if frames.get(t) is None:
            raise FileNotFoundError(f"Cannot integrate: '{t}.csv' not loaded.")
    return join_via_health_system(
        frames["fact_health_performance"], frames["health_system"],
        frames["country"], frames["date"], fact_name="fact_health_performance")


def integrate_workforce(frames: dict) -> pd.DataFrame:
    """workforce -> health_system -> country + date."""
    for t in ("workforce", "health_system", "country", "date"):
        if frames.get(t) is None:
            raise FileNotFoundError(f"Cannot integrate: '{t}.csv' not loaded.")
    return join_via_health_system(
        frames["workforce"], frames["health_system"],
        frames["country"], frames["date"], fact_name="workforce")
