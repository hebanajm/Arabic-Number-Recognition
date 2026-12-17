"""Turn whole handwriting sheets into one image per digit.

The shared team folder wants one subfolder per digit (0-9) with single-digit
images.  This writer's material is whole pages, one page per digit, so this
script cuts them up and names the output so it can be uploaded as is.

    python scripts/extract_volunteer_sheets.py \
        --sheets data/raw/volunteers/writer_001/isolated \
        --writer writer_001 --out data/raw/volunteers/writer_001/isolated_split

    # only report counts, write nothing
    python scripts/extract_volunteer_sheets.py ... --dry-run

Each sheet file must carry its digit in the file name: 3.jpg, digit_3.png,
writer001_3.jpeg all work.  Output is <out>/<digit>/<writer>_<digit>_<n>.png,
one crop per handwritten digit, saved at the photo's own resolution.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.preprocess import ink_mask  # noqa: E402

SHEET_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def digit_from_name(path):
    """Pull the digit out of a file name: 3.jpg, digit_3.png, writer001_3.jpeg."""
    stem = os.path.splitext(os.path.basename(path))[0]
    for token in reversed(re.split(r"[^0-9]+", stem)):
        if token and len(token) == 1:
            return int(token)
    return None


def sheet_digits(sheets_dir):
    found = {}
    for name in sorted(os.listdir(sheets_dir)):
        if not name.lower().endswith(SHEET_EXT):
            continue
        d = digit_from_name(os.path.join(sheets_dir, name))
        if d is None:
            print(f"  skip {name}: no digit in the file name")
            continue
        found.setdefault(d, []).append(os.path.join(sheets_dir, name))
    return found


def cut_sheet(path, pad=4, min_h_ratio=0.25, min_area_ratio=0.012):
    """All digit crops on one sheet, in reading order."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    H, W = image.shape[:2]
    mask = ink_mask(image, min_component_ratio=0.0)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < 3 or h < 3:
            continue
        if h > 0.5 * H or w > 0.5 * W:          # page edge or a shadow band
            continue
        comps.append((y, x, w, h, area))
    if not comps:
        return []

    heights = np.array([c[3] for c in comps], dtype=float)
    h_ref = float(np.percentile(heights, 75))
    min_h = max(6.0, min_h_ratio * h_ref)
    min_area = max(9.0, min_area_ratio * h_ref * h_ref)

    keep = [c for c in comps
            if c[3] >= min_h and c[2] * c[3] >= min_area and c[2] <= 2.0 * h_ref]
    keep.sort(key=lambda c: (c[0], c[1]))       # rows top to bottom, then left to right

    crops = []
    for y, x, w, h, _ in keep:
        y0, x0 = max(0, y - pad), max(0, x - pad)
        y1, x1 = min(H, y + h + pad), min(W, x + w + pad)
        crops.append(image[y0:y1, x0:x1].copy())
    return crops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", required=True, help="folder of sheet photos, digit in the file name")
    ap.add_argument("--writer", required=True, help="writer id used in the file names, e.g. writer_001")
    ap.add_argument("--out", default=None, help="output folder (default: <sheets>_split)")
    ap.add_argument("--pad", type=int, default=4, help="pixels of paper kept around each digit")
    ap.add_argument("--dry-run", action="store_true", help="report counts only, write nothing")
    args = ap.parse_args()

    out = args.out or (args.sheets.rstrip("/\\") + "_split")
    per_digit = sheet_digits(args.sheets)
    if not per_digit:
        raise SystemExit(f"no sheet images found in {args.sheets}")

    counts = {}
    for digit in sorted(per_digit):
        crops = []
        for path in per_digit[digit]:
            crops.extend(cut_sheet(path, pad=args.pad))
        counts[digit] = len(crops)
        if args.dry_run:
            continue
        folder = os.path.join(out, str(digit))
        os.makedirs(folder, exist_ok=True)
        for i, crop in enumerate(crops, 1):
            name = f"{args.writer}_{digit}_{i:03d}.png"
            cv2.imwrite(os.path.join(folder, name), crop)

    total = sum(counts.values())
    for d in sorted(counts):
        print(f"  digit {d}: {counts[d]:4d} crops")
    print(f"{'would write' if args.dry_run else 'wrote'} {total} crops"
          f"{'' if args.dry_run else ' to ' + out}")


if __name__ == "__main__":
    main()
