import numpy as np


def cutmix(image, other, mask, other_mask, rng):
    """Paste one rectangle at identical (y,x) coordinates in the image and label."""
    if (image.shape != other.shape or mask.shape != other_mask.shape
            or mask.shape != image.shape[:2]):
        raise ValueError("CutMix needs aligned crops")
    h, w = mask.shape
    rh, rw = max(1, int(h * np.sqrt(.2))), max(1, int(w * np.sqrt(.2)))
    y, x = rng.randrange(h - rh + 1), rng.randrange(w - rw + 1)
    rect = np.s_[y:y+rh, x:x+rw]
    result, target = image.copy(), mask.copy()
    result[rect], target[rect] = other[rect], other_mask[rect]
    return result, target
