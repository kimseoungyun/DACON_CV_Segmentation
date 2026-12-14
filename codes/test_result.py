"""Verify CSV order and run lengths against source image dimensions."""
import argparse
import csv
from pathlib import Path
from .custom_dataset import load, records
from .utils import rle_decode, rle_encode


def check(rows, submission):
    with submission.open(encoding="utf-8-sig", newline="") as f:
        predictions = list(csv.DictReader(f))
    if len(predictions) != len(rows):
        raise ValueError("Different number of predictions and images")
    for row, prediction in zip(rows, predictions):
        if row[0] != prediction["img_id"]:
            raise ValueError("Unexpected order or image ID")
        image, _ = load(row)
        value = prediction["mask_rle"]
        if rle_encode(rle_decode(value, image.shape[:2])) != value:
            raise ValueError("Noncanonical RLE for " + row[0])
    return len(predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args()
    print(check(records(args.csv, labeled=False), args.submission), "predictions checked")
