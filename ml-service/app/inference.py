"""Load the trusted local P2 artifact and serve calibrated predictions."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ml.extract_landmarks import resample_frames
from ml.model import VOCAB, BiGRU
from pydantic import BaseModel, ConfigDict, Field

LABELS = [sign["label"] for sign in json.loads(VOCAB.read_text(encoding="utf-8"))["signs"]]


class Calibration(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    temperature: float = Field(gt=0)
    # P2 uses 1.01 when no cutoff qualifies.
    threshold: float = Field(ge=0, le=1.01)


class Candidate(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)


class Prediction(BaseModel):
    top_k: list[Candidate] = Field(min_length=3, max_length=3)
    is_confident: bool
    threshold: float
    model_version: str
    latency_ms: float


@dataclass(frozen=True)
class Predictor:
    model: BiGRU
    calibration: Calibration
    version: str

    @classmethod
    def load(cls, path: Path) -> "Predictor":
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()[:12]
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        if saved["vocab_version"] != "v1" or saved["labels"] != LABELS:
            raise ValueError("Incompatible vocabulary")
        if saved["config"]["pooled"] is not True:
            raise ValueError("Expected pooled model")
        calibration = Calibration.model_validate(saved["calibration"])
        model = BiGRU(len(LABELS), pooled=True)
        model.load_state_dict(saved["weights"], strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Invalid weights")
        return cls(model.eval(), calibration, f"pooled-v1-{digest}")

    @torch.inference_mode()
    def predict(self, frames: list[list[float]]) -> Prediction:
        start = perf_counter()
        sample = resample_frames(np.asarray(frames, dtype=np.float32))
        logits = self.model(torch.from_numpy(sample).unsqueeze(0))[0]
        scores, indices = (logits / self.calibration.temperature).softmax(0).topk(3)
        candidates = [
            Candidate(label=LABELS[int(i)], confidence=float(score))
            for i, score in zip(indices, scores, strict=True)
        ]
        visible = bool(sample[:, [63, 127]].any())
        return Prediction(
            top_k=candidates,
            is_confident=visible and candidates[0].confidence >= self.calibration.threshold,
            threshold=self.calibration.threshold,
            model_version=self.version,
            latency_ms=(perf_counter() - start) * 1000,
        )
