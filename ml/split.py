"""Create deterministic signer-independent train, validation, and test splits."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

try:
    from .validate_manifest import REQUIRED_COLUMNS, validate_manifest
except ImportError:  # Supports `python ml/split.py` from the repository root.
    from validate_manifest import REQUIRED_COLUMNS, validate_manifest

SPLIT_NAMES = ("train", "validation", "test")


def _split_signers(signer_ids: list[str], seed: int) -> dict[str, set[str]]:
    if len(signer_ids) < 3:
        raise ValueError("at least 3 distinct signers are required for signer-independent splits")

    ordered = sorted(signer_ids)
    random.Random(seed).shuffle(ordered)
    validation_count = max(1, round(len(ordered) * 0.15))
    test_count = max(1, round(len(ordered) * 0.15))
    train_count = len(ordered) - validation_count - test_count
    if train_count < 1:
        raise ValueError("at least one signer must remain for the train split")

    return {
        "train": set(ordered[:train_count]),
        "validation": set(ordered[train_count : train_count + validation_count]),
        "test": set(ordered[train_count + validation_count :]),
    }


def create_splits(manifest_path: Path, output_dir: Path, seed: int = 0) -> dict[str, list[dict[str, str]]]:
    """Read a valid manifest and write deterministic, signer-disjoint CSV splits."""
    errors = validate_manifest(manifest_path)
    if errors:
        raise ValueError("manifest validation failed: " + "; ".join(errors))

    with manifest_path.open("r", encoding="utf-8", newline="") as manifest_file:
        rows = list(csv.DictReader(manifest_file))

    signer_ids = {row["signer_id"].strip() for row in rows if row["signer_id"].strip()}
    assignments = _split_signers(sorted(signer_ids), seed)
    split_rows: dict[str, list[dict[str, str]]] = {name: [] for name in SPLIT_NAMES}

    for row in rows:
        signer_id = row["signer_id"].strip()
        if not signer_id:
            raise ValueError("manifest contains a clip without signer_id")
        matching_splits = [name for name, signers in assignments.items() if signer_id in signers]
        if len(matching_splits) != 1:
            raise RuntimeError(f"signer {signer_id!r} has no unique split assignment")
        split_rows[matching_splits[0]].append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows_for_split in split_rows.items():
        output_path = output_dir / f"{split_name}.csv"
        with output_path.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=list(REQUIRED_COLUMNS))
            writer.writeheader()
            writer.writerows(rows_for_split)

    return split_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Create signer-independent data splits.")
    parser.add_argument("--manifest", type=Path, default=Path("data/MANIFEST.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    try:
        split_rows = create_splits(arguments.manifest, arguments.output_dir, arguments.seed)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    for split_name in SPLIT_NAMES:
        signers = {row["signer_id"].strip() for row in split_rows[split_name]}
        print(f"{split_name}: signers={len(signers)} clips={len(split_rows[split_name])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
