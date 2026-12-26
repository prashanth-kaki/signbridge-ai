"""Offline baseline tests with no real recordings or saved weights."""

import torch
from torch.nn import functional as F

from ml.metrics import metrics
from ml.model import BiGRU
from ml.train import Config, augment, calibrate, select_threshold


def test_tiny_overfit() -> None:
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = BiGRU(3, hidden=12, dropout=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
        x = torch.zeros(3, 32, 149)
        y = torch.arange(3)
        x[y, :, 128 + y] = 1
        for _ in range(35):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        logits = model.eval()(x)
        assert logits.shape == (3, 3)
        assert torch.equal(logits.argmax(1), y)
        assert F.cross_entropy(logits, y).item() < 0.05
    finally:
        torch.set_num_threads(threads)


def test_seeded_augmentation_preserves_missing_hand() -> None:
    x = torch.ones(2, 32, 149)
    x[..., :64] = 0
    torch.manual_seed(11)
    out = augment(x, Config())
    torch.manual_seed(11)
    assert torch.equal(out, augment(x, Config()))
    assert not out[..., :64].any()
    assert (out[..., 127] == 1).all()
    assert not torch.equal(out[..., 64:127], x[..., 64:127])


def test_cutoff_keeps_ties_and_requires_support() -> None:
    scores = torch.tensor([0.5, 0.5, 0.75, 1.0])
    correct = torch.tensor([False, True, True, True])
    assert select_threshold(scores, correct, 0.9, 2) == 0.75
    assert select_threshold(scores, correct, 0.9, 3) > 1
    assert select_threshold(scores, correct, 0.75, 2) == 0.5


def test_temperature_reduces_overconfidence() -> None:
    logits = torch.tensor([[8.0, 0.0]] * 3)
    result = calibrate(logits, torch.tensor([0, 0, 1]), Config())
    assert result["temperature"] > 1
    assert result["nll_after"] < result["nll_before"]
    assert result["accepted"] == 0
    assert result["precision"] is None


def test_metrics_include_rejected_clips_in_accuracy() -> None:
    probs = torch.tensor([[0.7, 0.2, 0.1, 0], [0.5, 0.3, 0.2, 0], [0, 0.7, 0.2, 0.1]])
    result = metrics(probs, torch.tensor([0, 1, 0]), list("abcd"), 0.7)
    assert result["top1_correct"] == 1 and result["top3_correct"] == 2
    assert result["confusion_matrix"][0] == [1, 1, 0, 0]
    assert result["accepted"] == 2 and result["accepted_precision"] == 0.5
    assert result["low_confidence_rate"] == 1 / 3
    assert result["per_class"]["a"]["precision"] == 0.5
    assert result["per_class"]["a"]["recall"] == 0.5
    assert result["per_class"]["c"]["precision"] is None
