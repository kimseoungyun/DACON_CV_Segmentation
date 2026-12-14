"""Reproducible CPU training with a held-out, unaugmented evaluation split."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .custom_dataset import SatelliteDataset, records
from .dataloader import split
from .inference import evaluate
from .model_loader import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=Path, help="JSON mapping image IDs to scene IDs")
    p.add_argument("--weights", type=Path)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--mix", type=float, default=.5)
    p.add_argument("--threshold", type=float, default=.35)
    a = p.parse_args()
    if a.size < 32 or a.size % 16 or min(a.batch_size, a.epochs, a.lr) <= 0 or not 0 <= a.threshold <= 1:
        p.error("Invalid size, batch size, epochs, learning rate or threshold")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    groups = json.loads(a.groups.read_text(encoding="utf8")) if a.groups else None
    train, valid = split(records(a.csv), a.seed, groups=groups)
    dataset = SatelliteDataset(train, a.size, training=True, mix=a.mix, seed=a.seed)
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=True, num_workers=0)
    model = load_model(a.weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(train=[r[0] for r in train], val=[r[0] for r in valid])
    (a.out/"split.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    (a.out/"config.json").write_text(json.dumps(vars(a), default=str, indent=2), encoding="utf8")
    best = -1
    for epoch in range(a.epochs):
        model.train()
        total = 0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        scores = evaluate(model, valid, ["resize"], a.size, a.size, a.threshold, 256)["resize"]
        row = dict(epoch=epoch + 1, train_bce=total / len(train), **scores)
        with (a.out/"history.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(row)
        if scores["dice"] > best:
            best = scores["dice"]
            torch.save(model.state_dict(), a.out/"best.pth")


if __name__ == "__main__":
    main()
