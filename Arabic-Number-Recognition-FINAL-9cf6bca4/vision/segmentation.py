
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


ARABIC_INDIC_DIGITS = "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
_ASCII_TO_ARABIC = {str(i): ARABIC_INDIC_DIGITS[i] for i in range(10)}
_ARABIC_TO_ASCII = {ARABIC_INDIC_DIGITS[i]: str(i) for i in range(10)}


def to_arabic_indic(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        i = int(value)
        return ARABIC_INDIC_DIGITS[i] if 0 <= i <= 9 else ""
    s = str(value).strip()
    if s in _ARABIC_TO_ASCII:
        return s
    if s in _ASCII_TO_ARABIC:
        return _ASCII_TO_ARABIC[s]
    try:
        arr = np.asarray(value, dtype=float).ravel()
        if arr.size:
            return to_arabic_indic(int(arr.argmax()))
    except Exception:
        pass
    return ""


def to_int(text: str) -> Optional[int]:
    out = "".join(_ARABIC_TO_ASCII.get(ch, ch if ch.isdigit() else "") for ch in str(text))
    return int(out) if out else None


@dataclass
class DigitBox:
    x: int
    y: int
    w: int
    h: int
    was_split: bool = False
    row: int = 0

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def aspect(self) -> float:
        return self.w / float(self.h) if self.h else 0.0

    def as_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h,
                "was_split": self.was_split, "row": self.row}


@dataclass
class SegmentationResult:
    boxes: List[DigitBox] = field(default_factory=list)
    crops: List[np.ndarray] = field(default_factory=list)
    binary: Optional[np.ndarray] = None
    gray: Optional[np.ndarray] = None
    angle: float = 0.0
    scale: float = 1.0
    raw_contours: int = 0
    n_merged: int = 0
    n_split: int = 0

    @property
    def count(self) -> int:
        return len(self.boxes)

    def to_original_boxes(self) -> List[DigitBox]:
        if abs(self.scale - 1.0) < 1e-9:
            return list(self.boxes)
        inv = 1.0 / self.scale
        return [DigitBox(int(round(b.x * inv)), int(round(b.y * inv)),
                         int(round(b.w * inv)), int(round(b.h * inv)),
                         b.was_split, b.row) for b in self.boxes]

    def summary(self) -> dict:
        return {"digits": self.count, "contours": self.raw_contours,
                "merged": self.n_merged, "split": self.n_split,
                "angle": round(float(self.angle), 2)}


def load_image(path: str) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return to_gray(image)


def to_gray(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def downscale(gray: np.ndarray, max_side: int = 1200) -> Tuple[np.ndarray, float]:
    h, w = gray.shape[:2]
    longest = max(h, w)
    if max_side and longest > max_side:
        scale = max_side / float(longest)
        return cv2.resize(gray, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA), scale
    return gray, 1.0


def _background_is_light(gray: np.ndarray) -> bool:
    border = np.mean([gray[0, :].mean(), gray[-1, :].mean(),
                      gray[:, 0].mean(), gray[:, -1].mean()])
    return bool(border > 127)


def binarize(image: np.ndarray,
             method: str = "adaptive",
             blur_ksize: int = 5,
             block_size: int = 31,
             C: int = 12,
             open_kernel: int = 3) -> np.ndarray:
    gray = to_gray(image)
    if blur_ksize and blur_ksize > 1:
        k = int(blur_ksize) | 1
        blurred = cv2.GaussianBlur(gray, (k, k), 0)
    else:
        blurred = gray

    light_background = _background_is_light(gray)

    if method == "adaptive":
        bs = int(block_size) | 1
        flag = cv2.THRESH_BINARY_INV if light_background else cv2.THRESH_BINARY
        mask = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     flag, bs, C)
    elif method == "otsu":
        flag = cv2.THRESH_BINARY_INV if light_background else cv2.THRESH_BINARY
        _, mask = cv2.threshold(blurred, 0, 255, flag + cv2.THRESH_OTSU)
    else:
        raise ValueError("method must be 'adaptive' or 'otsu'")

    if open_kernel and open_kernel > 1:
        kernel = np.ones((int(open_kernel), int(open_kernel)), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def count_contours(binary: np.ndarray) -> int:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return len(contours)


def find_boxes(binary: np.ndarray,
               speckle_ratio: float = 0.015,
               min_area_ratio: float = 0.0004,
               max_area_ratio: float = 0.30,
               min_h_ratio: float = 0.22,
               min_size_ratio: float = 0.12,
               max_h_ratio: float = 0.95,
               max_aspect: float = 3.0,
               min_ink_ratio: float = 0.04) -> List[DigitBox]:
    """Candidate digit boxes, sized against the digits actually present.

    The first version threw away anything shorter than 1.5% of the longest image
    side.  On a 1200 px photo that is 18 px, which silently deleted this
    writer's zero: her 0 is a small filled dot about 15-18 px across, so every
    zero vanished from the number and the pipeline reported a shorter number
    with no error.  The threshold is now relative to the reference digit height
    measured in the same image, so a dot that is 30% of a digit survives while
    paper speckle does not.
    """
    if binary is None or binary.size == 0:
        return []
    if binary.ndim == 3:
        binary = to_gray(binary)

    H, W = binary.shape[:2]
    img_area = float(H * W)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw: List[DigitBox] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w <= 1 or h <= 1:
            continue
        area = float(w * h)
        if area > max_area_ratio * img_area:
            continue
        if h > max_h_ratio * H or w > 0.9 * W:
            continue
        ink = cv2.countNonZero(binary[y:y + h, x:x + w]) / area
        if ink < min_ink_ratio:
            continue
        raw.append(DigitBox(int(x), int(y), int(w), int(h)))

    if not raw:
        return []

    heights = np.array([b.h for b in raw], dtype=float)
    h_ref = float(np.percentile(heights, 75))
    min_side = max(4.0, speckle_ratio * max(H, W) * 0.25)

    kept: List[DigitBox] = []
    min_area = max(9.0, 0.012 * h_ref * h_ref)   # a small zero dot is ~0.08 * h_ref^2
    for b in raw:
        if max(b.w, b.h) < min_side:
            continue
        if b.w * b.h < min_area:
            continue
        if b.h < min_h_ratio * h_ref:
            continue
        if b.h > 2.2 * h_ref or b.w > 2.5 * h_ref:   # page edge / frame line
            continue
        if b.w < max(2.0, min_size_ratio * h_ref):
            continue
        if b.aspect > max_aspect:
            continue
        kept.append(b)
    return kept


def merge_overlapping(boxes: Sequence[DigitBox],
                      x_overlap_ratio: float = 0.45,
                      y_overlap_ratio: float = 0.30) -> Tuple[List[DigitBox], int]:
    if not boxes:
        return [], 0

    ordered = sorted(boxes, key=lambda b: b.x)
    merged: List[DigitBox] = [DigitBox(**ordered[0].as_dict())]
    n_merges = 0

    for b in ordered[1:]:
        last = merged[-1]
        inter_x = min(last.x + last.w, b.x + b.w) - max(last.x, b.x)
        inter_y = min(last.y + last.h, b.y + b.h) - max(last.y, b.y)
        x_ok = inter_x > x_overlap_ratio * min(last.w, b.w)
        y_ok = inter_y > y_overlap_ratio * min(last.h, b.h)

        if x_ok and y_ok:
            x0, y0 = min(last.x, b.x), min(last.y, b.y)
            x1 = max(last.x + last.w, b.x + b.w)
            y1 = max(last.y + last.h, b.y + b.h)
            merged[-1] = DigitBox(x0, y0, x1 - x0, y1 - y0,
                                  was_split=last.was_split or b.was_split)
            n_merges += 1
        else:
            merged.append(DigitBox(**b.as_dict()))
    return merged, n_merges


def estimate_reference_height(boxes: Sequence[DigitBox]) -> float:
    if not boxes:
        return 0.0
    heights = np.array([b.h for b in boxes], dtype=float)
    return float(np.percentile(heights, 75))


def _tight_box(binary: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> Optional[DigitBox]:
    sub = binary[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    cols = np.where(sub.sum(axis=0) > 0)[0]
    rows = np.where(sub.sum(axis=1) > 0)[0]
    if cols.size == 0 or rows.size == 0:
        return None
    return DigitBox(int(x0 + cols[0]), int(y0 + rows[0]),
                    int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))


def box_ink(binary: np.ndarray, box: DigitBox) -> Tuple[int, float]:
    """(ink pixel count, ink ratio) inside a box."""
    sub = binary[box.y:box.y + box.h, box.x:box.x + box.w]
    if sub.size == 0:
        return 0, 0.0
    n = int(cv2.countNonZero(sub))
    return n, n / float(sub.size)


def looks_like_digit(binary: np.ndarray, box: DigitBox, ref_h: float,
                     min_h_ratio: float = 0.22, min_w_ratio: float = 0.12,
                     min_ink_ratio: float = 0.04,
                     max_aspect: float = 2.5) -> bool:
    """A box may only survive as a digit if it could actually be one.

    Used for split pieces and for the final box list, so a fragment of one
    glyph or an empty rectangle can never reach the classifier.
    """
    if box.h <= 1 or box.w <= 1:
        return False
    if ref_h > 0 and box.h < min_h_ratio * ref_h:
        return False
    if ref_h > 0 and box.w < max(2.0, min_w_ratio * ref_h):
        return False
    if box.aspect > max_aspect:
        return False
    n_ink, ink_ratio = box_ink(binary, box)
    if ink_ratio < min_ink_ratio:
        return False
    if ref_h > 0 and n_ink < 0.01 * ref_h * ref_h:
        return False
    return True


def _pieces_plausible(binary: np.ndarray, left: DigitBox, right: DigitBox,
                      parent: DigitBox, ref_h: float, min_piece_w: int,
                      min_ink_share: float = 0.20) -> bool:
    """Both halves of a split must look like digits in their own right.

    This is the rule that stops the old behaviour of cutting one glyph into
    pieces: a small zero dot cannot be split because neither half is a digit.
    """
    for piece in (left, right):
        if piece.w < min_piece_w:
            return False
        if not looks_like_digit(binary, piece, ref_h):
            return False
    parent_ink, _ = box_ink(binary, parent)
    if parent_ink > 0:
        for piece in (left, right):
            ink, _ = box_ink(binary, piece)
            if ink < min_ink_share * parent_ink:
                return False
    return True


def _split_by_projection(binary: np.ndarray, box: DigitBox,
                         valley_ratio: float, min_piece_w: int,
                         ref_h: float) -> Optional[Tuple[DigitBox, DigitBox]]:
    x0, y0 = box.x, box.y
    x1, y1 = box.x + box.w, box.y + box.h
    sub = binary[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    profile = sub.sum(axis=0).astype(np.float64)
    if profile.max() <= 0:
        return None

    lo = int(max(min_piece_w, round(0.22 * box.w)))
    hi = int(min(box.w - min_piece_w, round(0.78 * box.w)))
    if hi <= lo:
        return None

    cut = lo + int(np.argmin(profile[lo:hi]))
    if profile[cut] > valley_ratio * float(profile.mean()):
        return None

    left = _tight_box(binary, x0, y0, x0 + cut, y1)
    right = _tight_box(binary, x0 + cut, y0, x1, y1)
    if left is None or right is None:
        return None
    if not _pieces_plausible(binary, left, right, box, ref_h, min_piece_w):
        return None
    return left, right


def _split_by_morphology(binary: np.ndarray, box: DigitBox,
                         open_kernel: int, min_piece_w: int,
                         ref_h: float) -> Optional[List[DigitBox]]:
    sub = binary[box.y:box.y + box.h, box.x:box.x + box.w]
    if sub.size == 0:
        return None
    k = np.ones((int(open_kernel) + 1, int(open_kernel) + 1), np.uint8)
    eroded = cv2.morphologyEx(sub, cv2.MORPH_OPEN, k)
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(eroded)
    pieces: List[DigitBox] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < (min_piece_w ** 2) or w < min_piece_w or h < min_piece_w:
            continue
        if h < 0.5 * box.h:
            continue
        pieces.append(DigitBox(box.x + int(x), box.y + int(y), int(w), int(h)))
    if len(pieces) < 2:
        return None
    pieces = [p for p in pieces if looks_like_digit(binary, p, ref_h)]
    if len(pieces) < 2:
        return None
    return sorted(pieces, key=lambda b: b.x)


def split_touching(binary: np.ndarray,
                   boxes: Sequence[DigitBox],
                   method: str = "projection+morphology",
                   max_aspect: float = 1.30,
                   width_ratio: float = 1.30,
                   valley_ratio: float = 0.25,
                   min_piece_w: int = 5,
                   max_splits: int = 4,
                   ref_h: Optional[float] = None,
                   open_kernel: int = 2) -> List[DigitBox]:
    if not boxes:
        return []

    if method == "morphology":
        k = np.ones((int(open_kernel) + 1, int(open_kernel) + 1), np.uint8)
        eroded = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
        new_boxes = find_boxes(eroded)
        if not new_boxes:
            return list(boxes)
        for b in new_boxes:
            b.was_split = True
        return new_boxes

    if method not in ("projection", "projection+morphology"):
        raise ValueError("method must be 'projection', 'morphology' "
                         "or 'projection+morphology'")

    ref = ref_h if ref_h else estimate_reference_height(boxes)
    if ref <= 0:
        return list(boxes)

    use_morph = method == "projection+morphology"
    out: List[DigitBox] = []
    for box in boxes:
        out.extend(_split_recursive(binary, box, ref, max_aspect, width_ratio,
                                    valley_ratio, min_piece_w, max_splits,
                                    open_kernel, use_morph, 0))
    return out


def _split_recursive(binary: np.ndarray, box: DigitBox, ref_h: float,
                     max_aspect: float, width_ratio: float, valley_ratio: float,
                     min_piece_w: int, max_splits: int, open_kernel: int,
                     use_morph: bool, depth: int) -> List[DigitBox]:
    if depth >= max_splits:
        return [box]

    too_wide = (box.aspect > max_aspect) or (box.w > width_ratio * ref_h)
    if not too_wide:
        return [box]

    pair = _split_by_projection(binary, box, valley_ratio, min_piece_w, ref_h)
    if pair is not None:
        left, right = pair
        left.was_split = right.was_split = True
        pieces: List[DigitBox] = []
        pieces.extend(_split_recursive(binary, left, ref_h, max_aspect, width_ratio,
                                       valley_ratio, min_piece_w, max_splits,
                                       open_kernel, use_morph, depth + 1))
        pieces.extend(_split_recursive(binary, right, ref_h, max_aspect, width_ratio,
                                       valley_ratio, min_piece_w, max_splits,
                                       open_kernel, use_morph, depth + 1))
        return pieces

    if use_morph:
        pieces = _split_by_morphology(binary, box, open_kernel, min_piece_w, ref_h)
        if pieces and len(pieces) > 2:
            pieces = None
        if pieces:
            for p in pieces:
                p.was_split = True
            out: List[DigitBox] = []
            for p in pieces:
                out.extend(_split_recursive(binary, p, ref_h, max_aspect, width_ratio,
                                            valley_ratio, min_piece_w, max_splits,
                                            open_kernel, use_morph, depth + 1))
            return out
    return [box]


def estimate_skew_from_boxes(boxes: Sequence[DigitBox],
                             max_angle: float = 12.0,
                             min_boxes: int = 3) -> float:
    """Skew of a written line, measured from the line of box centres.

    The old estimator took a min-area rectangle around all the ink of the whole
    image, which for a row of digits is dominated by the digits themselves and
    therefore reported 0 degrees even at a 10 degree tilt.  Fitting a line
    through the box centres measures the baseline, which is what actually
    tilts.  Returns the angle to feed to :func:`rotate` (0 when unsure).
    """
    if boxes is None or len(boxes) < min_boxes:
        return 0.0
    groups = order_boxes(boxes)
    by_row: dict = {}
    for b in groups:
        by_row.setdefault(b.row, []).append(b)
    biggest = max(by_row.values(), key=len)
    boxes = biggest
    ordered = sorted(boxes, key=lambda b: b.cx)
    xs = np.array([b.cx for b in ordered], dtype=np.float64)
    ys = np.array([b.cy for b in ordered], dtype=np.float64)
    if xs.max() - xs.min() < 20.0:
        return 0.0
    A = np.vstack([xs, np.ones_like(xs)]).T
    slope = float(np.linalg.lstsq(A, ys, rcond=None)[0][0])
    angle = float(np.degrees(np.arctan(slope)))
    if abs(angle) < 0.5 or abs(angle) > max_angle:
        return 0.0
    return angle


def estimate_skew(binary: np.ndarray, max_angle: float = 12.0) -> float:
    if binary is None or binary.size == 0:
        return 0.0
    pts = cv2.findNonZero(binary)
    if pts is None or len(pts) < 20:
        return 0.0
    (_cx, _cy), (_w, _h), angle = cv2.minAreaRect(pts)
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    if abs(angle) > max_angle:
        return 0.0
    return float(-angle)


def rotate(image: np.ndarray, angle: float,
           border_value: Optional[int] = None) -> np.ndarray:
    if abs(angle) < 1e-3:
        return image.copy()
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(w * sin + h * cos)
    M[0, 2] += new_w / 2.0 - center[0]
    M[1, 2] += new_h / 2.0 - center[1]
    if border_value is None:
        border_value = 255 if _background_is_light(image) else 0
    return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def deskew(image: np.ndarray, max_angle: float = 12.0,
           method: str = "adaptive") -> Tuple[np.ndarray, float]:
    gray = to_gray(image)
    binary = binarize(gray, method=method)
    angle = estimate_skew(binary, max_angle=max_angle)
    if abs(angle) < 0.5:
        return gray, 0.0
    return rotate(gray, angle), angle


def deskew_crop(crop: np.ndarray, max_angle: float = 20.0) -> np.ndarray:
    if crop is None or crop.size == 0:
        return crop
    binary = binarize(crop, method="otsu")
    angle = estimate_skew(binary, max_angle=max_angle)
    if abs(angle) < 4.0:
        return crop
    return rotate(crop, angle)


def order_boxes(boxes: Sequence[DigitBox], row_tolerance: float = 0.40) -> List[DigitBox]:
    """Group boxes into reading rows, then left to right inside each row.

    Rows are cut on a gap in vertical centres (a sequential cluster), not by
    comparing each box with a running mean: on a line that slopes, the running
    mean drifts and one written line was being split into two or three rows.
    """
    if not boxes:
        return []
    hs = np.array([b.h for b in boxes], dtype=float)
    tol = row_tolerance * float(np.median(hs) if len(hs) else 1.0)
    tol = max(tol, 6.0)

    ordered = sorted(boxes, key=lambda b: b.cy)
    rows: List[List[DigitBox]] = [[ordered[0]]]
    for b in ordered[1:]:
        last_cy = max(r.cy for r in rows[-1])
        if b.cy - last_cy > tol:
            rows.append([b])
        else:
            rows[-1].append(b)

    rows.sort(key=lambda r: float(np.mean([b.cy for b in r])))
    out: List[DigitBox] = []
    for i, row in enumerate(rows):
        for b in sorted(row, key=lambda b: b.x):
            b.row = i
            out.append(b)
    return out


def sort_boxes(boxes: Sequence[DigitBox]) -> List[DigitBox]:
    return order_boxes(boxes)


def extract_crops(gray: np.ndarray, boxes: Sequence[DigitBox],
                  pad: int = 2) -> List[np.ndarray]:
    if gray is None or not boxes:
        return []
    H, W = gray.shape[:2]
    crops: List[np.ndarray] = []
    for b in boxes:
        x0 = max(0, b.x - pad)
        y0 = max(0, b.y - pad)
        x1 = min(W, b.x + b.w + pad)
        y1 = min(H, b.y + b.h + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        crops.append(gray[y0:y1, x0:x1].copy())
    return crops


def draw_debug(image: np.ndarray, result: SegmentationResult) -> np.ndarray:
    vis = cv2.cvtColor(to_gray(image), cv2.COLOR_GRAY2BGR)
    if abs(result.scale - 1.0) > 1e-9:
        inv = 1.0 / result.scale
        boxes = [DigitBox(int(b.x * inv), int(b.y * inv), int(b.w * inv),
                          int(b.h * inv), b.was_split) for b in result.boxes]
    else:
        boxes = result.boxes
    for i, b in enumerate(boxes):
        color = (0, 0, 255) if b.was_split else (0, 200, 0)
        cv2.rectangle(vis, (b.x, b.y), (b.x + b.w, b.y + b.h), color, 2)
        cv2.putText(vis, str(i + 1), (b.x, max(12, b.y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)
    return vis


def segment_number(image: np.ndarray,
                   max_side: int = 1200,
                   deskew_enabled: bool = True,
                   max_angle: float = 12.0,
                   method: str = "adaptive",
                   blur_ksize: int = 5,
                   block_size: int = 31,
                   C: int = 12,
                   box_kwargs: Optional[dict] = None,
                   split_method: str = "projection+morphology",
                   split_kwargs: Optional[dict] = None,
                   pad: int = 2) -> SegmentationResult:
    if isinstance(image, (str, bytes)):
        gray = load_image(image)
    else:
        gray = to_gray(image)

    gray, scale = downscale(gray, max_side=max_side)
    bin_kw = dict(method=method, blur_ksize=blur_ksize,
                  block_size=block_size, C=C)
    binary = binarize(gray, **bin_kw)

    angle = 0.0
    raw_contours = count_contours(binary)
    boxes = find_boxes(binary, **(box_kwargs or {}))
    if not boxes:
        return SegmentationResult(boxes=[], crops=[], binary=binary, gray=gray,
                                  angle=angle, scale=scale,
                                  raw_contours=raw_contours)

    boxes, n_merged = merge_overlapping(boxes)

    # Pass 1 finds the boxes; the tilt is measured from their centres, then the
    # image is straightened and detected again so the crops are upright.
    if deskew_enabled:
        angle = estimate_skew_from_boxes(boxes, max_angle=max_angle)
        if abs(angle) >= 0.5:
            gray = rotate(gray, angle)
            binary = binarize(gray, **bin_kw)
            raw_contours = count_contours(binary)
            boxes = find_boxes(binary, **(box_kwargs or {}))
            boxes, n_merged = merge_overlapping(boxes)

    if not boxes:
        return SegmentationResult(boxes=[], crops=[], binary=binary, gray=gray,
                                  angle=angle, scale=scale,
                                  raw_contours=raw_contours)

    ref_h = estimate_reference_height(boxes)
    split_kw = dict(split_kwargs or {})
    split_kw.setdefault("ref_h", ref_h)
    before = len(boxes)
    boxes = split_touching(binary, boxes, method=split_method, **split_kw)
    n_split = max(0, len(boxes) - before)

    # Final gate: nothing without ink and nothing that cannot be a digit.
    boxes = [b for b in boxes if looks_like_digit(binary, b, ref_h)]
    boxes = order_boxes(boxes)
    crops = extract_crops(gray, boxes, pad=pad)
    keep = [i for i, c in enumerate(crops) if c.size and cv2.countNonZero(binarize(c, method="otsu")) > 0]
    if len(keep) != len(crops):
        boxes = [boxes[i] for i in keep]
        crops = [crops[i] for i in keep]

    return SegmentationResult(boxes=boxes, crops=crops, binary=binary, gray=gray,
                              angle=angle, scale=scale,
                              raw_contours=raw_contours, n_merged=n_merged,
                              n_split=n_split)


def _fallback_preprocess(crop: np.ndarray, target_size: int = 28,
                         pad_ratio: float = 0.2) -> np.ndarray:
    if crop is None or crop.size == 0:
        return np.zeros((target_size, target_size), dtype=np.uint8)
    gray = to_gray(crop)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    border_mean = np.mean([blurred[0, :].mean(), blurred[-1, :].mean(),
                           blurred[:, 0].mean(), blurred[:, -1].mean()])
    thresh_type = cv2.THRESH_BINARY_INV if border_mean > 127 else cv2.THRESH_BINARY
    _, thresh = cv2.threshold(blurred, 0, 255, thresh_type + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return np.zeros((target_size, target_size), dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    digit = thresh[y:y + h, x:x + w]
    max_dim = max(w, h)
    square_size = max_dim + 2 * int(max_dim * pad_ratio)
    square = np.zeros((square_size, square_size), dtype=np.uint8)
    square[(square_size - h) // 2:(square_size - h) // 2 + h,
           (square_size - w) // 2:(square_size - w) // 2 + w] = digit
    interp = cv2.INTER_AREA if square_size > target_size else cv2.INTER_CUBIC
    return cv2.resize(square, (target_size, target_size), interpolation=interp)


def get_preprocessor() -> Callable[..., np.ndarray]:
    try:
        from preprocessing.preprocess import preprocess_digit_crop
        return preprocess_digit_crop
    except Exception:
        return _fallback_preprocess


def call_predictor(predictor: Any, img28: np.ndarray) -> Any:
    if hasattr(predictor, "predict_digit"):
        return predictor.predict_digit(img28)
    if callable(predictor):
        return predictor(img28)
    raise TypeError("predictor must expose .predict_digit(img) or be callable")


def predict_number(image: np.ndarray,
                   predictor: Any,
                   return_details: bool = False,
                   batch: bool = False,
                   deskew_crops: bool = False,
                   **segment_kwargs) -> Any:
    """Read a whole handwritten number from one image.

    Deskew is ON by default (``segment_kwargs["deskew_enabled"]`` can turn it
    off).  The pipeline is: binarise -> boxes -> skew from box centres ->
    straighten -> boxes -> split only real digit pairs -> drop empty boxes ->
    order -> preprocess -> classify.
    """
    result = segment_number(image, **segment_kwargs)
    preprocess = get_preprocessor()
    labels: List[Any] = []

    crops = result.crops
    if deskew_crops:
        crops = [deskew_crop(c) for c in crops]

    if batch and hasattr(predictor, "predict_digits") and crops:
        batch_input = [preprocess(c) for c in crops]
        try:
            labels = list(predictor.predict_digits(batch_input))
        except Exception:
            labels = [call_predictor(predictor, preprocess(c)) for c in crops]
    else:
        for crop in crops:
            labels.append(call_predictor(predictor, preprocess(crop)))

    text = "".join(to_arabic_indic(lbl) for lbl in labels)
    if return_details:
        return text, result, labels
    return text


def predict_number_lines(image: np.ndarray, predictor: Any, batch: bool = False,
                         **segment_kwargs) -> Tuple[List[dict], "SegmentationResult"]:
    """Read a page of several written numbers, one number per written line.

    ``predict_number`` joins every digit on the image into a single string, which is right
    for one number and wrong for a page: five lines came out as one 55-digit number. This
    groups the boxes by the row that ``order_boxes`` already assigned, sorts each row left
    to right, and predicts every line on its own.

    Returns (lines, result) where each line is
    {"row": int, "text": str, "indices": [box index], "labels": [int]}.
    """
    result = segment_number(image, **segment_kwargs)
    preprocess = get_preprocessor()
    by_row: dict = {}
    for i, box in enumerate(result.boxes):
        by_row.setdefault(box.row, []).append(i)

    lines: List[dict] = []
    for row in sorted(by_row):
        idx = sorted(by_row[row], key=lambda i: result.boxes[i].x)
        crops = [preprocess(result.crops[i]) for i in idx]
        if batch and hasattr(predictor, "predict_digits") and crops:
            try:
                labels = list(predictor.predict_digits(crops))
            except Exception:
                labels = [call_predictor(predictor, c) for c in crops]
        else:
            labels = [call_predictor(predictor, c) for c in crops]
        lines.append({"row": row, "indices": idx, "labels": labels,
                      "text": "".join(to_arabic_indic(l) for l in labels)})
    return lines, result


def predict_number_int(image: np.ndarray, predictor: Any, **kwargs) -> Optional[int]:
    return to_int(predict_number(image, predictor, **kwargs))
