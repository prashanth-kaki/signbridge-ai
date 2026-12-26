"""Check the local ISL500 subset and signer partitions without logging landmarks."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .extract_landmarks import FEATURE_SIZE, SEQUENCE_LENGTH
from .validate_manifest import validate_manifest


def read_rows(path: Path) -> list[dict[str, str]]:
    errors = validate_manifest(path)
    if errors:
        raise ValueError("; ".join(errors))
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_array(path: Path, label: str, signer: str) -> bool:
    """Return whether any hands were detected, and reject invalid arrays."""
    with np.load(path, allow_pickle=False) as archive:
        if archive["label"].item() != label or archive["signer_id"].item() != signer:
            raise ValueError(f"Metadata mismatch in {path}")
        frames = archive["frames"]
    if frames.shape != (SEQUENCE_LENGTH, FEATURE_SIZE) or frames.dtype != np.float32:
        raise ValueError(f"Wrong shape or type in {path}")
    if not np.isfinite(frames).all():
        raise ValueError(f"Non-finite coordinate in {path}")
    for flag in (63, 127):
        if not np.isin(frames[:, flag], [0, 1]).all():
            raise ValueError(f"Invalid hand flag in {path}")
        if frames[frames[:, flag] == 0, flag - 63 : flag].any():
            raise ValueError(f"Missing hand has nonzero coordinates in {path}")
    return bool(frames[:, [63, 127]].any())


def check_dataset(root: Path, labels: set[str]) -> None:
    rows = read_rows(root / "MANIFEST.csv")
    expected = {(label, f"User{i:03}") for label in labels for i in range(1, 16)}
    pairs = {(row["label"], row["signer_id"]) for row in rows}
    if len(labels) != 20 or pairs != expected or len(rows) != len(expected):
        raise ValueError("Expected one clip per selected label and signer")
    unassigned = {row["path"]: row for row in rows}
    assigned: set[str] = set()
    for name, count in (("train", 10), ("validation", 2), ("test", 3)):
        part = read_rows(root / "splits" / f"{name}.csv")
        signers = {row["signer_id"] for row in part}
        if len(signers) != count or assigned & signers:
            raise ValueError(f"Unexpected or overlapping signers in {name}")
        assigned.update(signers)
        for row in part:
            if unassigned.pop(row["path"], None) != row:
                raise ValueError(f"Unexpected or duplicated row in {name}")
        print(f"{name}: {len(signers)} signers, {len(part)} clips")
    if unassigned:
        raise ValueError("Some clips have no split")

    hashes: set[str] = set()
    missing_hands = 0
    for row in rows:
        signer, label = row["signer_id"], row["label"]
        path = Path(label) / f"{signer}_1.mp4"
        if row["path"] != f"raw/{path.as_posix()}":
            raise ValueError("Manifest path does not match signer and label")
        with (root / "raw" / path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in hashes or not row["notes"].endswith("SHA256 " + digest):
            raise ValueError(f"Duplicate or mismatched source in {path}")
        hashes.add(digest)
        output = root / "landmarks" / path.with_suffix(".npz")
        if not check_array(output, label, signer):
            print(f"No hands detected in {path}")
            missing_hands += 1
    print(f"Checked {len(rows)} clips and arrays. No hands detected in {missing_hands}.")
    if missing_hands:
        raise ValueError("Review clips without hand detections before use")


if __name__ == "__main__":
    vocab = json.loads(Path("ml/vocab/v1.json").read_text(encoding="utf-8"))
    check_dataset(Path("data"), {entry["label"] for entry in vocab["signs"]})
