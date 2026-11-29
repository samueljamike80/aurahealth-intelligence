"""Central path + schema configuration for AURAHEALTH INTELLIGENCE.

Phase 1 note: DATA_DICTIONARY.md is not yet in the repo, so table/column/key
names below are PROVISIONAL (standard star-schema conventions from the file
names alone). Once DATA_DICTIONARY.md lands in datasets/raw/, update the
PRIMARY_KEYS / FOREIGN_KEYS / CANONICAL_JOINS sections to match it exactly.
Generic validation (existence, columns, nulls, duplicates, dtypes) always runs;
key-based checks run only for keys actually present in the loaded data.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "datasets" / "raw"
PROCESSED_DIR = BASE_DIR / "datasets" / "processed"
DATA_DICTIONARY = RAW_DIR / "DATA_DICTIONARY.md"

EXPECTED_FILES = {
    "country": "country.csv — country reference dimension",
    "date": "date.csv — time dimension",
    "health_system": "health_system.csv — simulated health system region dimension",
    "fact_health_performance": "fact_health_performance.csv — performance fact table",
    "workforce": "workforce.csv — workforce fact table",
}

# Provisional primary keys. None = no single-column PK assumed; only
# full-row duplicate checks apply until the data dictionary confirms a key.
PRIMARY_KEYS = {
    "country": "country_id",
    "date": "date_id",
    "health_system": "system_id",
    "fact_health_performance": None,
    "workforce": None,
}

# Provisional foreign-key constraints: (child_table, child_col, parent_table, parent_col).
# Checked only when all four elements exist in the loaded frames.
FOREIGN_KEYS = [
    ("health_system", "country_id", "country", "country_id"),
    ("fact_health_performance", "system_id", "health_system", "system_id"),
    ("fact_health_performance", "date_id", "date", "date_id"),
    ("workforce", "system_id", "health_system", "system_id"),
    ("workforce", "date_id", "date", "date_id"),
]

# Canonical join paths. The fact tables must NEVER join country directly when a
# health_system route exists — country attributes always come via health_system
# to avoid the ambiguous dual country path (fact->country vs fact->system->country).
CANONICAL_JOINS = [
    {
        "left": "fact_health_performance",
        "steps": [
            ("health_system", "system_id"),
            ("country", "country_id"),  # via health_system.country_id
            ("date", "date_id"),
        ],
    },
    {
        "left": "workforce",
        "steps": [
            ("health_system", "system_id"),
            ("country", "country_id"),  # via health_system.country_id
            ("date", "date_id"),
        ],
    },
]
