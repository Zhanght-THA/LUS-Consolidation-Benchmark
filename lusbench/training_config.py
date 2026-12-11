"""Read the published per-model training configuration."""
import csv
from pathlib import Path

COVERAGE = Path(__file__).resolve().parents[1] / "configs" / "Model_Configuration.csv"


def read_models():
    with COVERAGE.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    indexed = {row["Model"]: row for row in records}
    if len(indexed) != len(records):
        raise ValueError("Duplicate model names in Model_Configuration.csv")
    return indexed


def track_options(row, size):
    prefix = f"{size} "
    return {key[len(prefix):]: value for key, value in row.items() if key.startswith(prefix)}
