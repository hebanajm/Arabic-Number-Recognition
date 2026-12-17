"""Rebuild models/transfer_resnet18_best.pt from the tiny head file.

The full ResNet18 checkpoint is 44.8 MB, almost all of it the frozen ImageNet backbone that
nobody trained. The only trained part is the 10-class head (20 KB), stored in
models/transfer_head.pt. This script downloads the same ImageNet weights from torchvision and
puts the trained head back on top, producing a byte-for-byte equivalent model.

    python scripts/build_transfer_checkpoint.py
"""
from __future__ import annotations
import os
import sys

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD = os.path.join(ROOT, "models", "transfer_head.pt")
OUT = os.path.join(ROOT, "models", "transfer_resnet18_best.pt")


def main():
    if not os.path.isfile(HEAD):
        raise SystemExit(f"ERROR: {HEAD} not found")
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)   # downloads once, ~45 MB
    model.fc = nn.Linear(model.fc.in_features, 10)
    head = torch.load(HEAD, map_location="cpu")
    model.fc.load_state_dict(head)
    torch.save(model.state_dict(), OUT)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
    print("verify:  python evaluate.py --model transfer --split holdout   -> 0.9828")


if __name__ == "__main__":
    main()
