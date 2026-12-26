"""ISL500 baseline and the input contract shared by training and evaluation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .check_dataset import check_array, read_rows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHECKPOINT = DATA / "models/baseline.pt"
VOCAB = ROOT / "ml/vocab/v1.json"


def inputs() -> tuple[list[str], dict[str, list[dict[str, str]]], str]:
    labels = [
        s["label"] for s in json.loads(VOCAB.read_text(encoding="utf-8"))["signs"]
    ]
    if len(labels) != 20 or len(set(labels)) != len(labels):
        raise ValueError("Expected 20 distinct ISL500 labels")
    parts = {}
    seen: set[str] = set()
    digest = hashlib.sha256(VOCAB.read_bytes())
    for name, count in (("train", 10), ("validation", 2), ("test", 3)):
        rows = read_rows(DATA / "splits" / f"{name}.csv")
        signers = {r["signer_id"] for r in rows}
        expected = {(label, signer) for label in labels for signer in signers}
        if seen & signers or len(signers) != count or "" in signers:
            raise ValueError(f"Invalid or overlapping signers in {name}")
        if (
            len(rows) != len(expected)
            or {(r["label"], r["signer_id"]) for r in rows} != expected
        ):
            raise ValueError(f"Incomplete or duplicate label/signer pairs in {name}")
        seen.update(signers)
        digest.update(json.dumps(rows, sort_keys=True).encode())
        parts[name] = rows
    return labels, parts, digest.hexdigest()


def load_split(rows: list[dict[str, str]], labels: list[str]) -> tuple[Tensor, Tensor]:
    arrays = []
    for row in rows:
        label, signer = row["label"], row["signer_id"]
        if row["path"] != f"raw/{label}/{signer}_1.mp4":
            raise ValueError("Unexpected manifest path")
        path = DATA / "landmarks" / label / f"{signer}_1.npz"
        if not check_array(path, label, signer):
            raise ValueError(f"No hands detected in {path.name}")
        with np.load(path, allow_pickle=False) as sample:
            arrays.append(sample["frames"])
    return torch.from_numpy(np.stack(arrays)), torch.tensor(
        [labels.index(r["label"]) for r in rows]
    )


class BiGRU(nn.Module):
    def __init__(self, classes: int, hidden: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.gru = nn.GRU(
            149 + 126,
            hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        # Retain global placement and emphasize finger shape relative to each wrist.
        relative = []
        for start in (0, 64):
            hand = x[..., start : start + 63].unflatten(-1, (21, 3))
            relative.append((hand - hand[..., :1, :]).flatten(-2) * 4)
        states, _ = self.gru(torch.cat([x, *relative], dim=-1))
        weights = self.attention(states).softmax(dim=1)
        return self.head((states * weights).sum(dim=1))
