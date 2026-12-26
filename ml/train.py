"""Run from the repository root with python -m ml.train."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.model import CHECKPOINT, POOLED, BiGRU, inputs, load_split


@dataclass(frozen=True)
class Config:
    pooled: bool = False
    seed: int = 42
    hidden: int = 128
    dropout: float = 0.3
    epochs: int = 100
    patience: int = 15
    batch: int = 20
    lr: float = 0.002
    weight_decay: float = 0.01
    smoothing: float = 0.05
    noise: float = 0.012
    scale: float = 0.08
    warp: float = 0.12
    frame_drop: float = 0.08
    target_precision: float = 0.90
    min_accepted: int = 5


def augment(x: Tensor, cfg: Config) -> Tensor:
    """Monotone time warp and previous-frame substitution retain binary hand flags."""
    n, length, _ = x.shape
    t = torch.linspace(0, 1, length)
    shift = (2 * torch.rand(n, 1) - 1) * cfg.warp
    indices = ((t + shift * 4 * t * (1 - t)) * (length - 1)).round().long()
    drop = torch.rand(n, length) < cfg.frame_drop
    indices[:, 1:-1] = torch.where(drop[:, 1:-1], indices[:, :-2], indices[:, 1:-1])
    warped = x[torch.arange(n)[:, None], indices]
    scale = 1 + cfg.scale * (2 * torch.rand(n, 1, 1) - 1)
    out = warped * scale + torch.randn_like(warped) * cfg.noise
    for flag in (63, 127):
        out[..., flag] = warped[..., flag]
        out[..., flag - 63 : flag] *= warped[..., flag : flag + 1]
    return out


def select_threshold(
    scores: Tensor, correct: Tensor, target: float, minimum: int
) -> float:
    """Maximize coverage among qualifying cutoffs, keeping tied scores together."""
    for cutoff in scores.unique(sorted=True):
        mask = scores >= cutoff
        if int(mask.sum()) >= minimum and int(correct[mask].sum()) >= target * int(
            mask.sum()
        ):
            return float(cutoff)
    return (
        1.01  # Explicit abstain-all cutoff, including for rounded probabilities of 1.
    )


def calibrate(logits: Tensor, y: Tensor, cfg: Config) -> dict[str, float | int | None]:
    temperatures = torch.logspace(-1, 1, 401)
    losses = torch.stack([F.cross_entropy(logits / t, y) for t in temperatures])
    temp = float(temperatures[losses.argmin()])
    confidence, pred = (logits / temp).softmax(1).max(1)
    correct = pred == y
    threshold = select_threshold(
        confidence, correct, cfg.target_precision, cfg.min_accepted
    )
    accepted = confidence >= threshold
    return dict(
        temperature=temp,
        threshold=threshold,
        accepted=int(accepted.sum()),
        precision=float(correct[accepted].float().mean()) if accepted.any() else None,
        nll_before=float(F.cross_entropy(logits, y)),
        nll_after=float(losses.min()),
    )


def train(cfg: Config) -> None:
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    labels, parts, fingerprint = inputs()
    x, y = load_split(parts["train"], labels)
    vx, vy = load_split(parts["validation"], labels)
    model = BiGRU(len(labels), cfg.hidden, cfg.dropout, cfg.pooled)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.smoothing)
    best_loss = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(y)).split(cfg.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(augment(x[idx], cfg)), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            logits = model(vx)
            val_loss = F.cross_entropy(logits, vy).item()
        history.append(dict(epoch=epoch, train_loss=total / len(y), val_loss=val_loss))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = deepcopy(model.state_dict())
            best_logits = logits
        if epoch % 5 == 0:
            print(history[-1], flush=True)
        if epoch - best_epoch >= cfg.patience:
            break
    calibration = calibrate(best_logits, vy, cfg)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            weights=best_weights,
            labels=labels,
            vocab_version="v1",
            config=asdict(cfg),
            split_digest=fingerprint,
            best_epoch=best_epoch,
            calibration=calibration,
            history=history,
            torch_version=str(torch.__version__),
        ),
        POOLED if cfg.pooled else CHECKPOINT,
    )
    print("Best epoch", best_epoch, "validation", calibration)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pooled", action="store_true")
    train(Config(pooled=parser.parse_args().pooled))
