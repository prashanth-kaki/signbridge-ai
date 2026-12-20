"""Validate required provenance fields in a SignBridge data manifest."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

REQUIRED_COLUMNS = (
    "path",
    "label",
    "signer_id",
    "source",
    "license",
    "consent_status",
    "notes",
)
REQUIRED_VALUES = ("license", "consent_status")


def validate_manifest(path: Path) -> list[str]:
    """Return human-readable validation errors for a manifest CSV."""
    with path.open("r", encoding="utf-8", newline="") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if reader.fieldnames is None:
            return ["manifest has no header row"]

        missing_columns = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
        if missing_columns:
            return [f"manifest missing required columns: {', '.join(missing_columns)}"]

        errors: list[str] = []
        for row_number, row in enumerate(reader, start=2):
            for column in REQUIRED_VALUES:
                if not (row.get(column) or "").strip():
                    errors.append(f"row {row_number}: missing {column}")
        return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a SignBridge data manifest.")
    parser.add_argument("manifest", type=Path, help="CSV file to validate")
    arguments = parser.parse_args()

    errors = validate_manifest(arguments.manifest)
    if errors:
        for error in errors:
            print(error)
        return 1

    print(f"manifest valid: {arguments.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
