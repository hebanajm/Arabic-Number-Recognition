"""Shared preprocessing for Arabic-Indic digit crops (single source of truth).

Every module that needs to turn a raw crop into a model input imports
``preprocess_digit_crop`` from here.  Do not keep a second copy of this
function anywhere in the repo: two copies that drift apart is exactly how the
team ended up with a 96.6% model next to a 97.2% model.

Output convention (identical to MADBase, the dataset the models are trained on):

* 28 x 28, ``uint8``
* black background (0), white ink (255)
* the ink bounding box is scaled so its longest side is ``box_size`` (20) px
  with the aspect ratio preserved, then centred on the canvas

Two extra safety rules that the first version was missing:

1. Ink polarity is decided by which side of the Otsu split is the minority
   class, not by the brightness of the crop border.  A tight crop whose digit
   touches the border used to flip polarity and produce an inverted image,
   which the model then read as a wrong digit with no error anywhere.
2. Connected components smaller than ``min_component_ratio`` of the largest
   component are dropped *before* the bounding box is taken, so one stray dot
   in the corner can no longer shrink the digit.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["preprocess_digit_crop", "ink_mask", "digit_bounding_box"]

DEFAULT_TARGET_SIZE = 28
DEFAULT_BOX_SIZE = 20
DEFAULT_MIN_COMPONENT_RATIO = 0.10


def _to_gray_uint8(image):
    if image is None:
        return None
    gray = image
    if gray.ndim == 3:
        if gray.shape[2] == 4:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        g = gray.astype(np.float32)
        if g.size and g.max() <= 1.0:
            g = g * 255.0
        gray = np.clip(g, 0, 255).astype(np.uint8)
    return gray


def ink_mask(crop_img, min_component_ratio=DEFAULT_MIN_COMPONENT_RATIO,
             blur_ksize=3):
    """Return a 0/255 mask where the digit ink is 255."""
    gray = _to_gray_uint8(crop_img)
    if gray is None or gray.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    # A completely flat crop has no digit in it: Otsu would split it at an arbitrary level and
    # the border fallback would then declare the whole thing ink, so an all-black crop came out
    # as a 20x20 white block and defeated the blank-crop guard downstream.
    # The test is "no dynamic range at all", not "less than N grey levels": a faint but real
    # digit drawn at 240 on 248 has a range of 8 and must survive.
    lo, hi = int(gray.min()), int(gray.max())
    if hi - lo <= 2:
        return np.zeros_like(gray)

    g = cv2.GaussianBlur(gray, (int(blur_ksize) | 1, int(blur_ksize) | 1), 0) \
        if blur_ksize and blur_ksize > 1 else gray

    thresh, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    darker = g < thresh
    frac_darker = float(darker.mean())

    # Ink is the minority side of the split: a digit never covers more than
    # half of its own crop.  The border test is only a fallback for crops that
    # are almost empty or almost saturated.
    if 0.005 <= frac_darker <= 0.45:
        ink = darker
    elif 0.005 <= (1.0 - frac_darker) <= 0.45:
        ink = ~darker
    else:
        border = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]])
        ink = darker if border.mean() > 127 else ~darker

    # Safety net for the case above: if the chosen side covers essentially the whole crop,
    # Otsu found no separation and there is no digit to keep.
    if ink.mean() >= 0.98:
        return np.zeros_like(gray)

    mask = ink.astype(np.uint8) * 255

    if min_component_ratio and mask.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = [i + 1 for i, a in enumerate(areas)
                    if a >= min_component_ratio * float(areas.max())]
            if keep:
                mask = np.isin(labels, keep).astype(np.uint8) * 255
    return mask


def digit_bounding_box(crop_img, min_component_ratio=DEFAULT_MIN_COMPONENT_RATIO):
    """(x, y, w, h) of the ink after speck removal, or None when the crop is blank."""
    mask = ink_mask(crop_img, min_component_ratio=min_component_ratio)
    if mask.size == 0:
        return None
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def preprocess_digit_crop(crop_img, target_size=DEFAULT_TARGET_SIZE,
                          box_size=DEFAULT_BOX_SIZE,
                          min_component_ratio=DEFAULT_MIN_COMPONENT_RATIO,
                          return_mask=False):
    """Turn one raw digit crop into the 28x28 model input described above."""
    blank = np.zeros((target_size, target_size), dtype=np.uint8)
    if crop_img is None or getattr(crop_img, "size", 0) == 0:
        return (blank, blank) if return_mask else blank

    mask = ink_mask(crop_img, min_component_ratio=min_component_ratio)
    if mask.size == 0 or not mask.any():
        return (blank, blank) if return_mask else blank

    ys, xs = np.where(mask > 0)
    digit = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = digit.shape[:2]

    scale = float(box_size) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(digit, (new_w, new_h), interpolation=interp)

    out = np.zeros((target_size, target_size), dtype=np.uint8)
    oy = (target_size - new_h) // 2
    ox = (target_size - new_w) // 2
    out[oy:oy + new_h, ox:ox + new_w] = resized
    return (out, mask) if return_mask else out
