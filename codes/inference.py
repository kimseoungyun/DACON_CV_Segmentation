"""Inference and paired evaluation at original resolution, CPU by default."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .custom_dataset import load, records, tensor
from .model_loader import load_model
from .utils import binary, metrics, rle_encode, summarize


def positions(length, size, stride):
    if not 0 < stride <= size:
        raise ValueError("Stride must be in (0, size]")
    end = max(0, length - size)
    return sorted(set(range(0, end+1, stride)) | {end})


def tiled(image, predict, size, stride):
    """Average probability tiles with a strictly positive tapered window."""
    h, w = image.shape[:2]
    src = cv2.copyMakeBorder(image, 0, max(0, size-h), 0, max(0, size-w), cv2.BORDER_REPLICATE)
    sums = np.zeros(src.shape[:2], np.float32)
    weights = np.zeros_like(sums)
    edge = np.hanning(size).astype(np.float32).clip(.05)
    kernel = np.outer(edge, edge)
    for y in positions(h, size, stride):
        for x in positions(w, size, stride):
            rect = np.s_[y:y+size, x:x+size]
            sums[rect] += kernel * predict(src[rect])
            weights[rect] += kernel
    return (sums / weights)[:h, :w]


@torch.inference_mode()
def probability(net, image, mode, size, stride):
    def predict(tile):
        logits = net(tensor(tile)[None])
        if logits.shape != (1, 1, size, size):
            raise ValueError(f"Unexpected output shape {logits.shape}")
        return logits[0, 0].sigmoid().numpy()
    if mode == "resize":
        small = cv2.resize(image, (size, size))
        return cv2.resize(predict(small), image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    if mode == "tile":
        return tiled(image, predict, size, stride)
    raise ValueError(mode)


def validation_rows(rows, split):
    if not isinstance(split, dict):
        raise ValueError("Expected a split object")
    val = split.get("val")
    train = split.get("train", [])
    if not isinstance(val, list) or not isinstance(train, list):
        raise ValueError("Split IDs must be lists")
    if any(not isinstance(key, str) or not key for key in val + train):
        raise ValueError("Expected nonempty string IDs")
    ids = set(val)
    if len(ids) != len(val) or ids.intersection(train):
        raise ValueError("Duplicate or overlapping validation IDs")
    selected = [r for r in rows if r[0] in ids]
    if not ids or len(selected) != len(ids):
        raise ValueError("Missing validation IDs")
    return selected


def evaluate(net, rows, modes, size, stride, threshold, small_area, out=None, previews=3,
             cpu_reference=None):
    net.eval()
    if cpu_reference is not None:
        cpu_reference.eval()
    table = {m: [] for m in modes}
    for i, row in enumerate(rows):
        image, truth = load(row)
        panels = [image]
        for mode in modes:
            begin = time.perf_counter()
            prob = probability(net, image, mode, size, stride)
            pred = binary(prob, threshold)
            elapsed = (time.perf_counter() - begin) * 1000
            result = metrics(truth, pred, small_area)
            if cpu_reference is not None:
                ref = probability(cpu_reference, image, mode, size, stride)
                result.update(pixels=pred.size,
                              changed_pixels=int(np.count_nonzero(pred != binary(ref, threshold))),
                              max_probability_delta=float(np.abs(prob - ref).max()))
            table[mode].append(dict(img_id=row[0], mode=mode, ms=elapsed, **result))
            if out and i < previews:
                panel = image.copy()
                panel[pred & (truth == 1)] = [20, 184, 155]
                panel[pred & (truth == 0)] = [249, 157, 44]
                panel[~pred & (truth == 1)] = [222, 55, 90]
                panels.append(panel)
        if out and i < previews:
            cv2.imencode(".png", np.hstack(panels)[:, :, ::-1])[1].tofile(out / f"panel_{i:03}.png")
    if out:
        with (out / "per_image.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=table[modes[0]][0])
            writer.writeheader()
            for values in table.values():
                writer.writerows(values)
    scores = {m: dict(**summarize(v), p50_ms=float(np.median([r["ms"] for r in v])),
                    p95_ms=float(np.percentile([r["ms"] for r in v], 95))) for m, v in table.items()}
    if cpu_reference is not None:
        for m, values in table.items():
            scores[m]["cpu_comparison"] = {
                "pixels": sum(r["pixels"] for r in values),
                "changed_pixels": sum(r["changed_pixels"] for r in values),
                "max_probability_delta": max(r["max_probability_delta"] for r in values),
            }
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=["resize", "tile", "both"], default="both")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--stride", type=int)
    p.add_argument("--threshold", type=float, default=.35)
    p.add_argument("--small-area", type=int, default=256)
    p.add_argument("--split", type=Path, help="JSON split generated by codes.train")
    p.add_argument("--device", choices=["cpu", "npu"], default="cpu",
                   help="Optional Intel NPU inference via OpenVINO")
    p.add_argument("--compare-cpu", action="store_true",
                   help="Compare NPU masks against the same weights on CPU")
    p.add_argument("--submit", action="store_true")
    p.add_argument("--previews", type=int, default=3)
    a = p.parse_args()
    stride = a.stride if a.stride is not None else a.size * 3 // 4
    if a.size < 32 or a.size % 16 or not 0 < stride <= a.size or not 0 <= a.threshold <= 1:
        p.error("size >= 32 and divisible by 16, stride in (0,size], threshold in [0,1]")
    if a.compare_cpu and (a.submit or a.device != "npu"):
        p.error("--compare-cpu requires NPU evaluation without --submit")
    if a.submit and (a.mode == "both" or a.split):
        p.error("Submission needs one mode and no validation split")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rows = records(a.csv, not a.submit)
    if a.split:
        try:
            rows = validation_rows(rows, json.loads(a.split.read_text(encoding="utf8")))
        except ValueError as exc:
            p.error(str(exc))
    net = load_model(a.weights).eval()
    reference = net if a.compare_cpu else None
    if a.device == "npu":
        from .npu import IntelNPU
        net = IntelNPU(net, a.size)
    a.out.mkdir(parents=True, exist_ok=False)
    result = {"config": vars(a), "stride": stride, "images": len(rows)}
    if a.device == "npu":
        result["execution_devices"] = net.devices
    if a.submit:
        with (a.out / "submission.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["img_id", "mask_rle"])
            for row in rows:
                image, _ = load(row)
                pred = binary(probability(net, image, a.mode, a.size, stride), a.threshold)
                writer.writerow([row[0], rle_encode(pred)])
    else:
        modes = ["resize","tile"] if a.mode == "both" else [a.mode]
        result["scores"] = evaluate(net, rows, modes, a.size, stride, a.threshold,
                                    a.small_area, a.out, a.previews, cpu_reference=reference)
    text = json.dumps(result, indent=2, default=str, allow_nan=False)
    (a.out/"report.json").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
