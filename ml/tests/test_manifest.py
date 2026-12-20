from __future__ import annotations

from pathlib import Path

from ml.validate_manifest import validate_manifest


HEADER = "path,label,signer_id,source,license,consent_status,notes\n"


def test_manifest_validation_rejects_missing_license_and_consent(tmp_path: Path) -> None:
    manifest = tmp_path / "MANIFEST.csv"
    manifest.write_text(
        HEADER + "raw/hello/s1_1.mp4,hello,s1,example,,,\n",
        encoding="utf-8",
    )

    errors = validate_manifest(manifest)

    assert "row 2: missing license" in errors
    assert "row 2: missing consent_status" in errors


def test_manifest_validation_accepts_required_provenance(tmp_path: Path) -> None:
    manifest = tmp_path / "MANIFEST.csv"
    manifest.write_text(
        HEADER + "raw/hello/s1_1.mp4,hello,s1,example,CC-BY-4.0,documented,\n",
        encoding="utf-8",
    )

    assert validate_manifest(manifest) == []
