from pathlib import Path

import numpy as np
import pytest

from ml.check_dataset import check_array


def test_array_checker_distinguishes_missing_hands_and_invalid_data(tmp_path: Path) -> None:
    path = tmp_path / "sample.npz"
    frames = np.zeros((32, 149), dtype=np.float32)

    def save() -> None:
        np.savez(path, frames=frames, label="sample", signer_id="s1")

    save()
    assert not check_array(path, "sample", "s1")
    frames[0, 63] = 1
    save()
    assert check_array(path, "sample", "s1")
    with pytest.raises(ValueError, match="Metadata"):
        check_array(path, "sample", "s2")
    frames[1, 0] = 0.2
    save()
    with pytest.raises(ValueError, match="Missing hand"):
        check_array(path, "sample", "s1")
    frames[1, 63] = 0.4
    save()
    with pytest.raises(ValueError, match="Invalid hand flag"):
        check_array(path, "sample", "s1")
