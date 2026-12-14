"""Row-major masks, with 1-based start positions as in the original submission."""
import cv2
import numpy as np


def rle_decode(text, shape):
    result = np.zeros(int(np.prod(shape)), np.uint8)
    if text is None or str(text).strip().lower() in {"", "nan", "-1"}:
        return result.reshape(shape)
    fields = list(map(int, str(text).split()))
    if len(fields) % 2:
        raise ValueError("RLE requires start-length pairs")
    end = 0
    for start, length in zip(fields[::2], fields[1::2]):
        start -= 1
        if start < end or length < 1 or start + length > result.size:
            raise ValueError("Invalid or overlapping RLE run")
        end = start + length
        result[start:end] = 1
    return result.reshape(shape)


def rle_encode(mask):
    flat = np.asarray(mask, dtype=bool).ravel()
    changes = np.flatnonzero(np.diff(np.r_[False, flat, False])) + 1
    changes[1::2] -= changes[::2]
    return " ".join(map(str, changes)) or "-1"


def binary(probability, threshold):
    if not 0 <= threshold <= 1 or not np.isfinite(probability).all():
        raise ValueError("Invalid threshold or nonfinite output")
    return np.asarray(probability) >= threshold


def boundary(mask, radius=2):
    mask = np.asarray(mask, dtype=np.uint8)
    core = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=radius,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (mask - core).astype(bool)


def metrics(truth, pred, small_area=256):
    """Per-image scores and pixel coverage of small connected components."""
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    if truth.shape != pred.shape or truth.ndim != 2:
        raise ValueError("Expected matching H x W masks")
    def ratio(a, b):
        return float(a / b) if b else 1.0
    bp, bt = boundary(pred), boundary(truth)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(truth.astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] <= small_area
    small[0] = False
    counts = np.bincount(labels[pred], minlength=n)
    area = stats[:, cv2.CC_STAT_AREA]
    return dict(dice=ratio(2 * (truth & pred).sum(), truth.sum() + pred.sum()),
                iou=ratio((truth & pred).sum(), (truth | pred).sum()),
                boundary_iou=ratio((bp & bt).sum(), (bp | bt).sum()),
                empty_pair=not (truth.any() or pred.any()),
                small_count=int(small.sum()),
                small_hit=int((small & (counts >= area * .5)).sum()))


def summarize(rows):
    if not rows:
        raise ValueError("Empty validation set")
    out = {k: float(np.mean([r[k] for r in rows])) for k in ("dice", "iou", "boundary_iou")}
    n = sum(r["small_count"] for r in rows)
    nonempty = [r["dice"] for r in rows if not r["empty_pair"]]
    out.update(images=len(rows), small_count=n, empty_pairs=len(rows)-len(nonempty),
               dice_excluding_empty_pairs=float(np.mean(nonempty)) if nonempty else None,
               small_hit_rate=sum(r["small_hit"] for r in rows)/n if n else None)
    return out
