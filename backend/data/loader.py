"""Read-only dataset loading. Never writes to datasets/raw/."""

import pandas as pd

from .config import EXPECTED_FILES, RAW_DIR


def dataset_path(name: str):
    """Absolute path of ``<name>.csv`` inside datasets/raw/."""
    return RAW_DIR / f"{name}.csv"


def load_csv(name: str) -> pd.DataFrame:
    """Load one dataset by logical name; raises FileNotFoundError if absent."""
    path = dataset_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset: {path}")
    return pd.read_csv(path)


def load_all() -> dict:
    """Load every expected dataset.

    Returns {name: DataFrame | None}; missing files map to None so the
    validator can report them instead of crashing.
    """
    frames = {}
    for name in EXPECTED_FILES:
        try:
            frames[name] = load_csv(name)
        except FileNotFoundError:
            frames[name] = None
    return frames


def available_datasets() -> list:
    """Logical names whose CSV currently exists in datasets/raw/."""
    return [n for n in EXPECTED_FILES if dataset_path(n).is_file()]
