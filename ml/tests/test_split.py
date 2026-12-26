from __future__ import annotations

import csv
from pathlib import Path

import pytest

from ml.split import create_splits


def write_manifest(path: Path, signer_ids: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=["path", "label", "signer_id", "source", "license", "consent_status", "notes"],
        )
        writer.writeheader()
        for signer_id in signer_ids:
            for take in ("1", "2"):
                writer.writerow(
                    {
                        "path": f"raw/hello/{signer_id}_{take}.mp4",
                        "label": "hello",
                        "signer_id": signer_id,
                        "source": "synthetic-test",
                        "license": "test-only",
                        "consent_status": "test-only",
                        "notes": "",
                    }
                )


def test_split_has_no_signer_leakage_and_writes_each_split(tmp_path: Path) -> None:
    manifest = tmp_path / "MANIFEST.csv"
    output_dir = tmp_path / "splits"
    write_manifest(manifest, ["signer-a", "signer-b", "signer-c", "signer-d"])

    split_rows = create_splits(manifest, output_dir, seed=12)

    signer_sets = {
        split_name: {row["signer_id"] for row in rows} for split_name, rows in split_rows.items()
    }
    assert signer_sets["train"].isdisjoint(signer_sets["validation"])
    assert signer_sets["train"].isdisjoint(signer_sets["test"])
    assert signer_sets["validation"].isdisjoint(signer_sets["test"])
    assert all((output_dir / f"{split_name}.csv").is_file() for split_name in split_rows)


def test_split_refuses_fewer_than_three_signers(tmp_path: Path) -> None:
    manifest = tmp_path / "MANIFEST.csv"
    write_manifest(manifest, ["signer-a", "signer-b"])

    with pytest.raises(ValueError, match="at least 3 distinct signers"):
        create_splits(manifest, tmp_path / "splits")


def test_fifteen_signers_keep_all_takes_in_stable_groups(tmp_path: Path) -> None:
    manifest = tmp_path / "MANIFEST.csv"
    signers = [f"User{i:03}" for i in range(1, 16)]
    write_manifest(manifest, signers)
    first = create_splits(manifest, tmp_path / "first")
    write_manifest(manifest, signers[::-1])
    second = create_splits(manifest, tmp_path / "second")
    for split, expected in (("train", 10), ("validation", 2), ("test", 3)):
        assert len({r["signer_id"] for r in first[split]}) == expected
        assert len(first[split]) == expected * 2
        assert {r["path"] for r in first[split]} == {r["path"] for r in second[split]}
