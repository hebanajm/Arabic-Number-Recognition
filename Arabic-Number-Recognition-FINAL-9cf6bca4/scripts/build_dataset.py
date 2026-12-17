"""Rebuild data/processed/final_dataset.npz and data/splits/*.csv from MADBase.

    python scripts/build_dataset.py --madbase data/raw/madbase

What it does, in order:
 1. loads the MADBase train/test CSVs (28x28, 784 columns, ink = 255)
 2. hashes every image (blake2b of the raw pixels)
 3. drops duplicates inside train and inside val, and drops train/val images
    that are pixel-identical to a test image
 4. keeps the official 10,000-image test set untouched, so results stay
    comparable with everybody else's MADBase numbers
 5. writes final_dataset.npz plus train.csv / val.csv / test.csv (index,label)

The first version did none of this: 971 of 6,000 validation images were
pixel-identical to training images, so validation accuracy was inflated.
"""
from __future__ import annotations
import argparse, csv, hashlib, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_images(path):
    a = np.loadtxt(path, delimiter=",", dtype=np.uint8)
    return a.reshape(len(a), 28, 28)


def read_labels(path):
    return np.loadtxt(path, delimiter=",", dtype=np.int64).reshape(-1)


def h(img):
    return hashlib.blake2b(img.tobytes(), digest_size=16).digest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--madbase", default=os.path.join(ROOT, "data", "raw", "madbase"))
    ap.add_argument("--val-size", type=int, default=6000)
    args = ap.parse_args()
    raw = args.madbase

    Xtr = read_images(os.path.join(raw, "csvTrainImages 60k x 784.csv"))
    ytr = read_labels(os.path.join(raw, "csvTrainLabel 60k x 1.csv"))
    Xte = read_images(os.path.join(raw, "csvTestImages.csv"))
    yte = read_labels(os.path.join(raw, "csvTestLabel 10k x 1.csv"))

    rng = np.random.RandomState(42)
    order = rng.permutation(len(Xtr))
    n_val = args.val_size
    val_idx, tr_idx = order[:n_val], order[n_val:]

    test_hashes = {h(x) for x in Xte}
    seen = set()
    keep_tr, keep_val = [], []
    for i in tr_idx:
        k = h(Xtr[i])
        if k in seen or k in test_hashes:
            continue
        seen.add(k)
        keep_tr.append(i)
    for i in val_idx:
        k = h(Xtr[i])
        if k in seen or k in test_hashes:
            continue
        seen.add(k)
        keep_val.append(i)

    out = {
        "X_train": Xtr[keep_tr], "y_train": ytr[keep_tr],
        "X_val": Xtr[keep_val], "y_val": ytr[keep_val],
        "X_test": Xte, "y_test": yte,
    }
    dest = os.path.join(ROOT, "data", "processed")
    os.makedirs(dest, exist_ok=True)
    np.savez_compressed(os.path.join(dest, "final_dataset.npz"), **out)

    split_dir = os.path.join(ROOT, "data", "splits")
    os.makedirs(split_dir, exist_ok=True)
    for name, idx, y in (("train", keep_tr, ytr[keep_tr]),
                         ("val", keep_val, ytr[keep_val]),
                         ("test", list(range(len(Xte))), yte)):
        with open(os.path.join(split_dir, f"{name}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "label"])
            for j, i in enumerate(idx):
                w.writerow([j, int(y[j])])

    print(f"train {len(keep_tr)}  val {len(keep_val)}  test {len(Xte)}")
    print(f"removed {len(tr_idx) - len(keep_tr)} duplicate train rows and "
          f"{len(val_idx) - len(keep_val)} duplicate/leaking val rows")


if __name__ == "__main__":
    main()
