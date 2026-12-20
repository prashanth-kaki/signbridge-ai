from __future__ import annotations

import numpy as np

from ml.extract_landmarks import FEATURE_SIZE, SEQUENCE_LENGTH, normalize_frame, resample_frames


def synthetic_pose() -> np.ndarray:
    """Build one in-memory, non-video pose fixture in documented pose order."""
    return np.asarray(
        [
            [0.5, 0.25, 0.0],  # nose
            [0.4, 0.5, 0.0],  # left shoulder
            [0.6, 0.5, 0.0],  # right shoulder
            [0.35, 0.65, 0.0],  # left elbow
            [0.65, 0.65, 0.0],  # right elbow
            [0.3, 0.8, 0.0],  # left wrist
            [0.7, 0.8, 0.0],  # right wrist
        ],
        dtype=np.float32,
    )


def test_normalized_frame_has_documented_shape_and_presence_flags() -> None:
    left_hand = np.tile(np.asarray([[0.5, 0.6, 0.1]], dtype=np.float32), (21, 1))

    frame = normalize_frame(left_hand, None, synthetic_pose())

    assert frame is not None
    assert frame.shape == (FEATURE_SIZE,)
    assert frame.dtype == np.float32
    assert frame[63] == 1.0
    assert frame[127] == 0.0
    np.testing.assert_array_equal(frame[64:127], np.zeros(63, dtype=np.float32))
    np.testing.assert_allclose(
        frame[131:134], np.asarray([-0.5, 0.0, 0.0], dtype=np.float32), atol=1e-6
    )
    np.testing.assert_allclose(
        frame[134:137], np.asarray([0.5, 0.0, 0.0], dtype=np.float32), atol=1e-6
    )


def test_resampling_is_deterministic_and_preserves_endpoints() -> None:
    frames = np.arange(3 * FEATURE_SIZE, dtype=np.float32).reshape(3, FEATURE_SIZE)

    first = resample_frames(frames)
    second = resample_frames(frames)

    assert first.shape == (SEQUENCE_LENGTH, FEATURE_SIZE)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[0], frames[0])
    np.testing.assert_array_equal(first[-1], frames[-1])


def test_single_frame_is_repeated_to_sequence_length() -> None:
    frame = np.ones((1, FEATURE_SIZE), dtype=np.float32)

    result = resample_frames(frame)

    assert result.shape == (SEQUENCE_LENGTH, FEATURE_SIZE)
    np.testing.assert_array_equal(result, np.ones((SEQUENCE_LENGTH, FEATURE_SIZE), dtype=np.float32))
