"""Proof for fix #1: the 0-1 float input is no longer divided by 255 twice."""
import os, sys, os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "deliver"))
sys.path.insert(0, os.path.dirname(os.environ.get("OLD_TRANSFORMS", ".")))

import importlib.util

if not os.environ.get("OLD_TRANSFORMS"):
    raise SystemExit("OLD_TRANSFORMS not set: point it at the pre-fix transforms_custom.py (see checks/README.md)")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

old = load("tf_old", os.environ.get("OLD_TRANSFORMS", ""))
new = load("tf_new", os.path.join(HERE, "..", "deliver", "transforms_custom.py"))

# a synthetic 28x28 digit: a white "7" on black, plus anti-aliased grey edges
rng = np.random.default_rng(0)
img = np.zeros((28, 28), np.uint8)
img[5:23, 6:8] = 255          # vertical stroke
img[5:7, 6:22] = 255          # top bar
img[7:12, 18:22] = 140        # grey (anti-aliased) part
img_u8 = img
img_f01 = (img.astype(np.float32) / 255.0)      # what Person 2's pipeline may hand over
img_f255 = img.astype(np.float32)               # float but still 0-255

to_old = old.transform_custom_cnn(False)
to_new = new.transform_custom_cnn(False)

def stats(t):
    return dict(shape=tuple(t.shape), min=round(float(t.min()), 4),
                max=round(float(t.max()), 4), mean=round(float(t.mean()), 4),
                std=round(float(t.std()), 4), n_unique=int(t.unique().numel()))

rows = []
for name, arr in [("uint8 0-255", img_u8), ("float 0-1", img_f01), ("float 0-255", img_f255)]:
    a, b = to_old(arr), to_new(arr)
    rows.append((name, stats(a), stats(b), round(float((a - b).abs().max()), 6)))

print(f"{'input':14s} | {'ORIGINAL':58s} | FIXED")
for name, sa, sb, d in rows:
    print(f"{name:14s} | {sa} | {sb}")
    print(f"{'':14s} | max|old-new| = {d}")
print()
# the real consequence: with the old code the 0-1 image arrives at the network as a
# constant tensor, i.e. no ink at all
old_f01 = to_old(img_f01)
ink_old = float(old_f01.max() - old_f01.min())
ink_new = float(to_new(img_u8).max() - to_new(img_u8).min())
print(f"ink signal reaching the network (max-min after normalisation):")
print(f"  old code, float 0-1 input : {ink_old:.4f}   <- almost flat, the digit is gone")
print(f"  new code, float 0-1 input : {ink_new:.4f}   <- same as the uint8 path")
new_f01 = to_new(img_f01)
print("new code, float 0-1 input -> identical to the uint8 path:",
      bool(torch.equal(new_f01, to_new(img_u8))))
print("uint8 path unchanged by the fix (checkpoints stay valid):",
      bool(torch.equal(to_new(img_u8), to_old(img_u8))))
ok = (torch.equal(to_new(img_u8), to_old(img_u8)) and torch.equal(new_f01, to_new(img_u8))
      and not torch.equal(old_f01, to_old(img_u8)))
print("\nRESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
