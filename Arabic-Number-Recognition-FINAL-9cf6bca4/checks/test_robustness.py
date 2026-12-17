"""Robustness of both shipped models to synthetic distortions of the same test digits.

    python checks/test_robustness.py [--n 200]

The distortions are applied to the 28x28 crops, so both models see identical pixels; only the
model's own transform differs. Everything runs on the same seeded sample of the official test
set, which neither model trained on. Writes checks/robustness_out.txt.
"""
import argparse, os, sys
import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from data import load_split                                   # noqa: E402
from evaluate import evaluate_model                           # noqa: E402
from model import CustomCNN                                   # noqa: E402
from transforms_custom import transform_custom_cnn            # noqa: E402
from transfer_model import build_transfer_resnet18            # noqa: E402
from transfer_transform import transform_transfer_learning    # noqa: E402

KINDS = ["rotate 15", "rotate -15", "rotate 25", "noise", "blur", "thick pen", "shifted"]


def perturb(X, kind):
    """The same seven distortions Person 4 used, so his table and this one can be read together."""
    rng = np.random.default_rng(0)
    out = []
    for img in X:
        if kind.startswith("rotate"):
            img = cv2.warpAffine(img, cv2.getRotationMatrix2D((13.5, 13.5), float(kind.split()[1]), 1), (28, 28))
        elif kind == "noise":
            img = np.clip(img + rng.normal(0, 40, img.shape), 0, 255).astype(np.uint8)
        elif kind == "blur":
            img = cv2.GaussianBlur(img, (5, 5), 1.0)
        elif kind == "thick pen":
            img = cv2.dilate(img, np.ones((2, 2), np.uint8))
        elif kind == "shifted":
            img = np.roll(img, (3, 3), axis=(0, 1))
        out.append(img)
    return np.stack(out)


def unwrap(state):
    return state["model_state"] if isinstance(state, dict) and "model_state" in state else state


def load_models():
    custom = CustomCNN()
    custom.load_state_dict(unwrap(torch.load(os.path.join(ROOT, "models", "custom_cnn_best.pt"),
                                             map_location="cpu")))
    transfer = build_transfer_resnet18(pretrained=False)
    ckpt = os.path.join(ROOT, "models", "transfer_resnet18_best.pt")
    if not os.path.isfile(ckpt):
        raise SystemExit("models/transfer_resnet18_best.pt missing - run scripts/build_transfer_checkpoint.py")
    transfer.load_state_dict(unwrap(torch.load(ckpt, map_location="cpu")))
    return [("Custom CNN", custom, transform_custom_cnn(False), 512),
            ("ResNet18 (transfer)", transfer, transform_transfer_learning(False), 32)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="test digits per row (default 200)")
    a = ap.parse_args()
    torch.set_num_threads(1)

    X, y = load_split(os.path.join(ROOT, "data", "processed", "final_dataset.npz"), "test")
    idx = np.random.default_rng(0).choice(len(X), a.n, replace=False)
    X, y = X[idx], y[idx]
    models = load_models()

    rows = [("clean (no distortion)", X)]
    rows += [(k, perturb(X, k)) for k in KINDS]

    lines = ["| distortion | " + " | ".join(m[0] for m in models) + " |",
             "|---" * (len(models) + 1) + "|"]
    print(lines[0]); print(lines[1])
    for name, Xp in rows:
        accs = [evaluate_model(m, tf, Xp, y, "cpu", bs=bs)["accuracy"] for _, m, tf, bs in models]
        row = f"| {name} | " + " | ".join(f"{v*100:.2f}%" for v in accs) + " |"
        print(row); lines.append(row)

    note = (f"\n{a.n} digits from the official test set, seed 0, 28x28 crops, single CPU thread.\n"
            "noise = gaussian sigma 40 on the 0-255 crop, which is deliberately extreme.\n")
    with open(os.path.join(HERE, "robustness_out.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n" + note)
    print(note)


if __name__ == "__main__":
    main()
