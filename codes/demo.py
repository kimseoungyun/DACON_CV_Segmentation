"""Create small artificial masks for end-to-end checks without training data."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from .utils import rle_encode


def create(out):
    out.mkdir(parents=True, exist_ok=False)
    with (out/"synthetic.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["img_id","img_path","mask_rle"])
        rng = np.random.default_rng(41)
        for i in range(10):
            mask = np.zeros((65+i, 93+i), np.uint8)
            if i:
                mask[6:22, 2+i:10+i] = 1
                mask[27:58, 44:75] = 1
                mask[-7:, -7:] = 1
            img = rng.integers(15, 64, (*mask.shape,3), dtype=np.uint8)
            img[mask > 0] += 147
            name = f"synthetic_{i}.png"
            cv2.imencode(".png", img)[1].tofile(out/name)
            writer.writerow([f"S{i}", name, rle_encode(mask)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    create(p.parse_args().folder)
