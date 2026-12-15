import csv
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .cutmix import cutmix
from .utils import rle_decode


def records(csv_path, labeled=True):
    path = Path(csv_path)
    rows = []
    ids, files = set(), set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"img_id", "img_path"} | ({"mask_rle"} if labeled else set())
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain {sorted(required)}")
        for row in reader:
            name = row["img_id"]
            image = (path.parent / row["img_path"]).resolve()
            if not image.exists() and Path(row["img_path"]).parts[:1] == (path.parent.name,):
                image = (path.parent.parent / row["img_path"]).resolve()
            if not name or name in ids or image in files:
                raise ValueError(f"Duplicate or empty sample: {name}")
            if not image.is_file():
                raise FileNotFoundError(image)
            ids.add(name)
            files.add(image)
            rows.append((name, image, row.get("mask_rle")))
    if not rows:
        raise ValueError("Empty CSV")
    return rows


def load(row):
    key, path, rle = row
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Invalid image: {key}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), rle_decode(rle, bgr.shape[:2])


def tensor(image):
    x = image.astype(np.float32) / 255.
    x -= np.array([.485, .456, .406], np.float32)
    x /= np.array([.229, .224, .225], np.float32)
    return torch.from_numpy(x).permute(2, 0, 1).contiguous()


class SatelliteDataset(Dataset):
    def __init__(self, rows, size=224, training=False, mix=0.0, seed=1):
        if (not training and mix) or not 0 <= mix <= 1:
            raise ValueError("CutMix is restricted to training")
        self.rows, self.size, self.training = rows, size, training
        self.rng, self.mix = random.Random(seed), mix

    def __len__(self):
        return len(self.rows)

    def crop(self, i):
        image, mask = load(self.rows[i])
        h, w = mask.shape
        s = self.size
        y, x = self.rng.randint(0, max(0, h-s)), self.rng.randint(0, max(0, w-s))
        image, mask = image[y:y+s, x:x+s], mask[y:y+s, x:x+s]
        if mask.shape != (s, s):
            image = cv2.resize(image, (s, s))
            mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)
        return image, mask

    def __getitem__(self, i):
        if self.training:
            image, mask = self.crop(i)
            if len(self) > 1 and self.rng.random() < self.mix:
                other, target = self.crop((i + self.rng.randrange(1, len(self))) % len(self))
                image, mask = cutmix(image, other, mask, target, self.rng)
            if self.rng.random() < .5:
                image, mask = image[:, ::-1], mask[:, ::-1]
        else:
            image, mask = load(self.rows[i])
            image = cv2.resize(image, (self.size, self.size))
            mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        return tensor(image), torch.from_numpy(mask.copy()).float()[None]
