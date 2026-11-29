"""CLI: read-only validation report. Never modifies datasets/raw/.

Usage (from project root, inside venv):
    python scripts/validate_data.py
Exit codes: 0 = all checks pass, 1 = failures found, 2 = datasets missing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from data.config import EXPECTED_FILES, RAW_DIR  # noqa: E402
from data.loader import load_all  # noqa: E402
from data.validator import validate_all  # noqa: E402


def _print_report(report: dict) -> None:
    print("=" * 64)
    print("AURAHEALTH INTELLIGENCE — data validation report (read-only)")
    print("NOTE: all performance/workforce measurements are simulated.")
    print("=" * 64)
    for check in report["checks"]:
        print(f"\n[{check['status']}] {check['check']}")
        for row in check["rows"]:
            print(f"  - {row}")
    print("\n" + "=" * 64)
    print(f"OVERALL: {report['overall']}")
    print("=" * 64)


def main() -> int:
    print(f"Raw data dir: {RAW_DIR}")
    frames = load_all()
    missing = [n for n, df in frames.items() if df is None]
    if missing:
        print(f"Missing datasets (place CSVs in datasets/raw/): {missing}")
    report = validate_all(frames, EXPECTED_FILES)
    _print_report(report)
    if missing and report["overall"] != "FAIL":
        return 2
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
