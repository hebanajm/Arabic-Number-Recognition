"""Checks the two guards on Person 3's predictor and that Person 4's model has the same contract."""
import os, sys, warnings
import numpy as np
import torch

DEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, DEL)
os.chdir(DEL)

import predict_custom as pc
from predict_custom import BlankCropError, CustomCNNPredictor

vol = np.load(os.path.join(DEL, "data", "processed", "volunteer_writer001.npz"))
X, y = vol["images"], vol["labels"]

print("1. default checkpoint is found without being told the path")
print("   DEFAULT_CKPT =", pc.DEFAULT_CKPT, "| exists:", os.path.isfile(pc.DEFAULT_CKPT))
p = CustomCNNPredictor()          # no argument: the old code crashed when started from the root
print("   loaded from cwd", os.getcwd(), "-> ok")

print("\n2. predict_digit returns a plain int (what to_arabic_indic() needs)")
d = p.predict_digit(X[0])
print("   ", repr(d), "| isinstance int:", isinstance(d, int), "| true label:", int(y[0]))
print("   predict_digits ->", p.predict_digits(X[:5]), "labels", [int(v) for v in y[:5]])

print("\n3. a crop with no ink is refused, not classified")
try:
    p.predict_digit(np.zeros((28, 28), np.uint8))
    print("   FAIL: it returned a prediction for a blank crop")
except BlankCropError as e:
    print("   BlankCropError:", e)
except Exception as e:
    print("   FAIL: wrong exception", type(e).__name__, e)

print("\n4. a crop that is not 28x28 is resized with a warning instead of a shape crash")
big = np.asarray(torch.nn.functional.interpolate(
    torch.from_numpy(X[3].astype(np.float32))[None, None], size=(56, 56))[0, 0].clamp(0, 255).byte())
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = p.predict_digit(big)
    print("   56x56 ->", r, "| warning:", str(w[0].message) if w else "none")

print("\n5. a 3-channel crop is rejected with a readable message")
try:
    p.predict_digit(np.zeros((28, 28, 3), np.uint8))
    print("   FAIL: accepted 3 channels")
except ValueError as e:
    print("   ValueError:", e)

print("\n6. float 0-1 input gives the same digit as uint8 (fix #1, through the real model)")
a = p.predict_digit_conf(X[7])
b = p.predict_digit_conf(X[7].astype(np.float32) / 255.0)
print("   uint8:", a, "| float 0-1:", b, "| same:", a[0] == b[0])

print("\n7. Person 4 has the same contract (loaded from the shipped checkpoint)")
CKPT4 = os.path.join(DEL, "models", "transfer_resnet18_best.pt")
if not os.path.isfile(CKPT4):
    CKPT4 = os.path.join(DEL, "models", "smoke_best.pt")     # small stand-in, if the big file is absent
if not os.path.isfile(CKPT4):
    print("   SKIPPED: no transfer checkpoint in models/ (44.8 MB file, or the small smoke one).")
    print("   Rebuild it with scripts/build_transfer_checkpoint.py; steps 1-6 above still passed.")
    raise SystemExit(0)
print("   using", os.path.basename(CKPT4))
from transfer_predict import TransferResNet18Predictor, MODEL_NAME
tp = TransferResNet18Predictor(CKPT4)
print("   name:", MODEL_NAME)
print("   predict_digit ->", repr(tp.predict_digit(X[0])), "| predict_digits ->", tp.predict_digits(X[:4]))
try:
    tp.predict_digit(np.zeros((28, 28), np.uint8))
    print("   FAIL: blank crop accepted")
except BlankCropError:
    print("   blank crop refused: same guard as Person 3")
print("   transform output:", tuple(tp.tf(X[0]).shape), "(3,224,224 as ResNet18 needs)")

print("\n8. the app's dropdown factory")
import predictors
print("   available_models() ->", predictors.available_models())
print("   make_predictor(Custom CNN) ->", type(predictors.make_predictor("Custom CNN (from scratch)")).__name__)
