"""Extract deterministic, normalized landmark arrays from isolated-sign videos."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

FEATURE_SIZE = 149
SEQUENCE_LENGTH = 32
HAND_LANDMARK_COUNT = 21
POSE_INDICES = (0, 11, 12, 13, 14, 15, 16)
SHOULDER_EPSILON = 1e-6


class Landmark(Protocol):
    """The x, y, z fields shared by MediaPipe normalized landmarks."""

    x: float
    y: float
    z: float


def _as_coordinates(landmarks: Sequence[Landmark] | None, expected_count: int) -> np.ndarray | None:
    if landmarks is None or len(landmarks) != expected_count:
        return None
    coordinates = np.asarray([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32)
    if not np.isfinite(coordinates).all():
        return None
    return coordinates


def normalize_frame(
    left_hand: np.ndarray | None,
    right_hand: np.ndarray | None,
    pose: np.ndarray,
) -> np.ndarray | None:
    """Apply the v1 feature layout and shoulder-relative normalization to one frame."""
    if pose.shape != (len(POSE_INDICES), 3) or not np.isfinite(pose).all():
        return None

    left_shoulder = pose[1]
    right_shoulder = pose[2]
    shoulder_width = float(np.linalg.norm(right_shoulder[:2] - left_shoulder[:2]))
    if shoulder_width < SHOULDER_EPSILON:
        return None

    midpoint = (left_shoulder + right_shoulder) / 2.0

    def normalized_or_zero(hand: np.ndarray | None) -> tuple[np.ndarray, float]:
        if hand is None:
            return np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32), 0.0
        if hand.shape != (HAND_LANDMARK_COUNT, 3) or not np.isfinite(hand).all():
            return np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32), 0.0
        return ((hand - midpoint) / shoulder_width).astype(np.float32), 1.0

    normalized_left, left_present = normalized_or_zero(left_hand)
    normalized_right, right_present = normalized_or_zero(right_hand)
    normalized_pose = ((pose - midpoint) / shoulder_width).astype(np.float32)

    frame = np.concatenate(
        (
            normalized_left.reshape(-1),
            np.asarray([left_present], dtype=np.float32),
            normalized_right.reshape(-1),
            np.asarray([right_present], dtype=np.float32),
            normalized_pose.reshape(-1),
        )
    )
    if frame.shape != (FEATURE_SIZE,):
        raise RuntimeError(f"unexpected feature shape: {frame.shape}")
    return frame.astype(np.float32, copy=False)


def resample_frames(frames: np.ndarray, target_length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Interpolate motion, using the nearest hand block at visibility changes."""
    if frames.ndim != 2 or frames.shape[1] != FEATURE_SIZE:
        raise ValueError(f"expected frames shaped [N, {FEATURE_SIZE}], got {frames.shape}")
    if len(frames) == 0:
        raise ValueError("cannot resample an empty sequence")
    if target_length < 1:
        raise ValueError("target_length must be positive")

    positions = np.linspace(0, len(frames) - 1, target_length, dtype=np.float64)
    lower = np.floor(positions).astype(np.intp)
    upper = np.ceil(positions).astype(np.intp)
    weights = (positions - lower).astype(np.float32)[:, np.newaxis]
    sampled = frames[lower] * (1.0 - weights) + frames[upper] * weights
    nearest = np.where(positions - lower < 0.5, lower, upper)
    for flag in (63, 127):
        changed = frames[lower, flag] != frames[upper, flag]
        block = slice(flag - 63, flag + 1)
        sampled[changed, block] = frames[nearest[changed], block]
    return sampled.astype(np.float32)


def _result_to_frame(result: object) -> np.ndarray | None:
    pose_landmarks = getattr(result, "pose_landmarks", None)
    if pose_landmarks is None or len(pose_landmarks) <= max(POSE_INDICES):
        return None

    selected_pose = [pose_landmarks[index] for index in POSE_INDICES]
    pose = _as_coordinates(selected_pose, len(POSE_INDICES))
    if pose is None:
        return None

    left_hand = _as_coordinates(getattr(result, "left_hand_landmarks", None), HAND_LANDMARK_COUNT)
    right_hand = _as_coordinates(getattr(result, "right_hand_landmarks", None), HAND_LANDMARK_COUNT)
    return normalize_frame(left_hand, right_hand, pose)


def _video_timestamp_ms(frame_index: int, frames_per_second: float) -> int:
    """Return a monotonic deterministic timestamp for MediaPipe's video mode."""
    safe_fps = frames_per_second if frames_per_second > 0 else 30.0
    return round(frame_index * 1000.0 / safe_fps)


def extract_clip(video_path: Path, model_path: Path) -> tuple[np.ndarray | None, str | None]:
    """Extract a [32, 149] array, or a non-sensitive reason for skipping a clip."""
    if not model_path.is_file():
        return None, f"model file not found: {model_path}"

    try:
        import cv2
        import mediapipe as mp
    except ImportError as error:
        return None, f"missing extractor dependency: {error.name}"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None, "unreadable video"

    frames: list[np.ndarray] = []
    frames_per_second = float(capture.get(cv2.CAP_PROP_FPS))
    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )

    try:
        with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as landmarker:
            frame_index = 0
            while True:
                readable, bgr_frame = capture.read()
                if not readable:
                    break
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(
                    image,
                    _video_timestamp_ms(frame_index, frames_per_second),
                )
                frame = _result_to_frame(result)
                if frame is not None:
                    frames.append(frame)
                frame_index += 1
    except Exception as error:  # MediaPipe and codecs expose several runtime exception types.
        return None, f"extraction failed: {type(error).__name__}"
    finally:
        capture.release()

    if not frames:
        return None, "no usable frames"
    return resample_frames(np.asarray(frames, dtype=np.float32)), None


def _parse_clip_path(input_root: Path, video_path: Path) -> tuple[str, str] | None:
    relative_path = video_path.relative_to(input_root)
    if len(relative_path.parts) != 2 or relative_path.suffix.lower() != ".mp4":
        return None
    label = relative_path.parts[0]
    signer_id, separator, take = video_path.stem.rpartition("_")
    if not label or not signer_id or not separator or not take:
        return None
    return label, signer_id


def extract_directory(
    input_root: Path,
    output_root: Path,
    model_path: Path,
    log_path: Path,
) -> tuple[int, int]:
    """Extract all valid raw clips; return `(written, skipped)` without logging personal data."""
    logger = logging.getLogger("signbridge.extract_landmarks")
    written = 0
    skipped = 0
    for video_path in sorted(input_root.glob("*/*.mp4")):
        parsed = _parse_clip_path(input_root, video_path)
        if parsed is None:
            logger.warning("skipped malformed input path: %s", video_path.name)
            skipped += 1
            continue
        label, signer_id = parsed
        landmarks, error = extract_clip(video_path, model_path)
        if landmarks is None:
            logger.warning("skipped %s: %s", video_path.name, error)
            skipped += 1
            continue

        output_path = output_root / label / f"{video_path.stem}.npz"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            frames=landmarks,
            label=np.asarray(label),
            signer_id=np.asarray(signer_id),
        )
        written += 1

    logger.info("extraction complete: written=%d skipped=%d", written, skipped)
    return written, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract SignBridge v1 landmarks from local MP4 files.")
    parser.add_argument("--input-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("data/landmarks"))
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("data/models/holistic_landmarker.task"),
    )
    parser.add_argument("--log-path", type=Path, default=Path("data/extract_landmarks.log"))
    arguments = parser.parse_args()

    arguments.log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=arguments.log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    written, skipped = extract_directory(
        arguments.input_root,
        arguments.output_root,
        arguments.model_path,
        arguments.log_path,
    )
    print(f"written={written} skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
