"""Offline service contract tests. CI needs no private weights or data."""

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from ml.model import BiGRU

from app.inference import LABELS
from app.main import create_app


def payload(n: int = 32) -> dict:
    frames = [[0.0] * 149 for _ in range(n)]
    frames[0][63] = 1
    return dict(vocab_version="v1", frames=frames)


def checkpoint(path: Path, threshold: float = 0.5, **overrides: object) -> None:
    model = BiGRU(len(LABELS), pooled=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head[-1].bias[:3] = torch.tensor([8.0, 6.0, 4.0])
    data = dict(
        config={"pooled": True},
        vocab_version="v1",
        labels=LABELS,
        calibration=dict(temperature=2.0, threshold=threshold),
        weights=model.state_dict(),
    )
    data.update(overrides)
    torch.save(data, path)


@pytest.mark.parametrize(
    "kind", ["missing", "corrupt", "wrong_order", "invalid_temperature", "wrong_model"]
)
def test_unavailable(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "test.pt"
    if kind == "corrupt":
        path.write_bytes(b"invalid checkpoint")
    if kind == "wrong_order":
        checkpoint(path, labels=LABELS[::-1])
    if kind == "invalid_temperature":
        checkpoint(path, calibration=dict(temperature=0.0, threshold=0.7))
    if kind == "wrong_model":
        checkpoint(path, config={"pooled": False})
    with TestClient(create_app(path)) as client:
        assert client.get("/v1/health").json()["model_loaded"] is False
        assert client.get("/v1/vocab").json() == dict(vocab_version="v1", labels=LABELS)
        response = client.post("/v1/predict", json=payload())
        assert response.status_code == 503
        assert response.json()["error"] == "model_not_loaded"


@pytest.mark.parametrize(
    ("length", "threshold", "confident"), [(8, 0.5, True), (32, 0.9, False), (90, 1.01, False)]
)
def test_prediction(tmp_path: Path, length: int, threshold: float, confident: bool) -> None:
    path = tmp_path / "test.pt"
    checkpoint(path, threshold)
    with TestClient(create_app(path)) as client:
        health = client.get("/v1/health").json()
        assert health["model_loaded"] is True
        response = client.post("/v1/predict", json=payload(length))
        assert response.status_code == 200
        result = response.json()
        assert result["model_version"] == health["model_version"]
        assert result["latency_ms"] >= 0
        assert result["is_confident"] is confident
        assert result["threshold"] == threshold
        assert [i["label"] for i in result["top_k"]] == LABELS[:3]
        expected = torch.tensor([4.0, 3.0, 2.0] + [0.0] * (len(LABELS) - 3)).softmax(0)
        assert [i["confidence"] for i in result["top_k"]] == pytest.approx(expected[:3].tolist())
        empty = payload()
        empty["frames"][0][63] = 0
        assert client.post("/v1/predict", json=empty).json()["is_confident"] is False


def test_invalid_input_is_private(tmp_path: Path) -> None:
    invalid = [
        payload(7),
        payload(91),
        dict(payload(), vocab_version="v2"),
        dict(payload(), raw="private"),
    ]
    for index, value in [
        (4, "private"),
        (2, True),
        (0, float("nan")),
        (1, float("inf")),
        (63, 0.5),
        (64, 1),
        (0, 1e20),
    ]:
        clip = payload()
        clip["frames"][0][index] = value
        invalid.append(clip)
    short = payload()
    short["frames"][1].pop()
    invalid.append(short)
    with TestClient(create_app(tmp_path / "missing")) as client:
        for item in invalid:
            response = client.post(
                "/v1/predict",
                content=json.dumps(item),
                headers={"content-type": "application/json"},
            )
            assert response.status_code == 422
            assert "private" not in response.text
            assert response.json()["error"] == "invalid_input"


def test_limits(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "missing", limit=3)) as client:
        assert client.post("/v1/predict", content=b"x" * 524289).status_code == 413
        assert client.post("/v1/predict", content=b"x").status_code == 415
        assert client.post("/v1/predict", content=iter([b"abc"])).status_code == 411
        assert client.post("/v1/predict", json=payload()).status_code == 429
        assert client.get("/v1/health").status_code == 200
