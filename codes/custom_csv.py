"""Audit a local CSV without rewriting it or importing training modules."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .custom_dataset import load, records


def audit(rows):
    seen = {}
    duplicates = []
    shapes = set()
    empty = 0
    foreground = pixels = 0
    for row in rows:
        image, mask = load(row)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen:
            duplicates.append([seen[digest], row[0]])
        seen[digest] = row[0]
        shapes.add(mask.shape)
        empty += int(not mask.any())
        pixels += mask.size
        foreground += int(mask.sum())
    return {"images": len(rows), "empty_masks": empty, "shapes": sorted(shapes),
            "positive_fraction": foreground / pixels, "duplicate_pairs": duplicates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    result = audit(records(parser.parse_args().csv))
    print(json.dumps(result, indent=2))
    if result["duplicate_pairs"]:
        raise SystemExit("Resolve duplicate images or group them before training.")
