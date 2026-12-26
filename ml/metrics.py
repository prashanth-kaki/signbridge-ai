"""Classification metrics on one fixed held-out set."""

from time import perf_counter_ns

import numpy as np
import torch
from torch import Tensor, nn


def metrics(probs: Tensor, truth: Tensor, labels: list[str], threshold: float) -> dict:
    order = probs.topk(3, dim=1).indices
    first = order[:, 0]
    correct = first == truth
    top3 = (order == truth[:, None]).any(1)
    accepted = probs.max(1).values >= threshold
    count = int(accepted.sum())
    hits = int((accepted & correct).sum())
    size = len(labels)
    matrix = torch.bincount(truth * size + first, minlength=size**2).reshape(size, size)
    per_class = {}
    for i, label in enumerate(labels):
        tp = int(matrix[i, i])
        predicted = int(matrix[:, i].sum())
        actual = int(matrix[i].sum())
        per_class[label] = dict(
            support=actual,
            predicted=predicted,
            precision=tp / predicted if predicted else None,
            recall=tp / actual if actual else None,
        )
    return dict(
        clips=len(truth),
        top1_correct=int(correct.sum()),
        top3_correct=int(top3.sum()),
        top1=int(correct.sum()) / len(truth),
        top3=int(top3.sum()) / len(truth),
        accepted=count,
        accepted_correct=hits,
        accepted_precision=hits / count if count else None,
        low_confidence_rate=(len(truth) - count) / len(truth),
        per_class=per_class,
        confusion_matrix=matrix.tolist(),
    )


@torch.inference_mode()
def benchmark(model: nn.Module, frames: Tensor, temperature: float) -> dict:
    """Measure one preloaded clip at a time with a warm CPU model."""
    samples = []
    for i in range(10 + 3 * len(frames)):
        x = frames[i % len(frames)].unsqueeze(0)
        start = perf_counter_ns()
        (model(x) / temperature).softmax(1).topk(3)
        elapsed = perf_counter_ns() - start
        if i >= 10:
            samples.append(elapsed / 1e6)
    p50, p95 = np.percentile(samples, [50, 95])
    return dict(
        p50_ms=float(p50),
        p95_ms=float(p95),
        runs=len(samples),
        warmup=10,
        threads=torch.get_num_threads(),
        device="cpu",
        batch_size=1,
    )
