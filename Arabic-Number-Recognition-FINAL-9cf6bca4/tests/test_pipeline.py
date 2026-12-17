"""Smoke tests: preprocessing convention, splitting, empty crops, splits present."""
import os, sys
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from preprocessing.preprocess import preprocess_digit_crop  # noqa: E402
from vision.segmentation import segment_number, predict_number  # noqa: E402


def test_blank_crop_is_black():
    for blank in (np.zeros((40, 40), np.uint8), np.full((40, 40), 255, np.uint8)):
        out = preprocess_digit_crop(blank)
        assert out.shape == (28, 28)
        assert out.max() == 0, "a blank crop must stay black, not become an ink block"
        assert int((out > 0).sum()) == 0


def test_low_contrast_digit_survives():
    """A faint digit must not be treated as a blank crop.

    The uniform-crop guard must fire only on a genuinely flat image. A digit at 240 on paper at
    248 has a dynamic range of 8 grey levels and has to survive, or the guard silently deletes
    real handwriting - the same failure class as the zero-dot bug in the segmenter.
    """
    img = np.full((100, 100), 248, np.uint8)
    cv2.putText(img, "7", (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 240, 4)
    out = preprocess_digit_crop(img)
    assert int((out > 0).sum()) > 40, "a low-contrast digit was dropped as blank"
    ys, xs = np.where(out > 0)
    assert (ys.max() - ys.min()) > 10, "the faint digit collapsed"


def test_speck_does_not_shrink_digit():
    img = np.full((100, 100), 230, np.uint8)
    img[30:70, 45:55] = 30
    clean = preprocess_digit_crop(img.copy())
    img[2:6, 2:6] = 30                      # stray dot in the corner
    specked = preprocess_digit_crop(img)
    assert np.array_equal(clean, specked)


def test_polarity_is_irrelevant():
    img = np.full((80, 80), 240, np.uint8)
    cv2.putText(img, "3", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 20, 3)
    a, b = preprocess_digit_crop(img), preprocess_digit_crop(255 - img)
    # Not bit-identical: inverting the image moves the anti-aliased edge pixels across the
    # Otsu threshold, which shifts a few boundary pixels after the resize. 4 of 784 pixels is
    # the most we have seen; anything larger means the polarity logic itself broke.
    differing = int((a != b).sum())
    assert differing <= 4, f"{differing} pixels differ between normal and inverted input"


def test_one_digit_is_not_split():
    img = np.full((200, 200), 255, np.uint8)
    cv2.ellipse(img, (100, 100), (45, 55), 0, 0, 360, 0, 4)   # a fat zero
    res = segment_number(img)
    assert res.count == 1, f"one glyph became {res.count} boxes"
    assert res.n_split == 0


def test_empty_boxes_are_dropped():
    img = np.full((200, 400), 255, np.uint8)
    cv2.putText(img, "1", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, 0, 6)
    cv2.putText(img, "2", (240, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, 0, 6)
    res = segment_number(img)
    for crop in res.crops:
        assert crop.size > 0


def test_splits_exist():
    for name in ("train", "val", "test"):
        p = os.path.join(ROOT, "data", "splits", f"{name}.csv")
        assert os.path.isfile(p), f"missing {p}"


if __name__ == "__main__":
    # Runs without pytest: `python tests/test_pipeline.py`
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failed += 1
                print(f"FAIL {name}: {exc}")
    print("all tests passed" if not failed else f"{failed} test(s) failed")
    raise SystemExit(1 if failed else 0)
