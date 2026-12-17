"""Fix #1 measured on Person 1's real data with Person 3's real checkpoint."""
import os, sys, time, importlib.util
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
DEL = os.path.dirname(HERE)          # repo root: the merged tree has no deliver/ folder
DATA = os.path.join(DEL, "data", "processed")
sys.path.insert(0, DEL)

from model import CustomCNN

if not os.environ.get("OLD_TRANSFORMS"):
    raise SystemExit("OLD_TRANSFORMS not set: point it at the pre-fix transforms_custom.py (see checks/README.md)")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

old_tf = load("tf_old", os.environ.get("OLD_TRANSFORMS", ""))
new_tf = load("tf_new", os.path.join(DEL, "transforms_custom.py"))

CKPT = os.path.join(DEL, "models", "custom_cnn_best.pt")
model = CustomCNN()
sd = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(sd["model_state"]); model.eval()
print("checkpoint: epoch", sd["epoch"], "val_acc", round(sd["val_acc"], 4))

def acc(tf, X, y, bs=256):
    out = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            chunk = X[i:i + bs]
            batch = torch.stack([tf(np.asarray(c)) for c in chunk])
            out.append(model(batch).argmax(1))
            del batch
    p = torch.cat(out).numpy()
    ms = 1000 * (time.time() - t0) / len(X)
    return float((p == y).mean()), ms, p

vol = np.load(os.path.join(DATA, "volunteer_writer001.npz"))
Xv, yv = vol["images"], vol["labels"]
d = np.load(os.path.join(DATA, "final_dataset.npz"))
Xt, yt = d["X_test"], d["y_test"]
Xva, yva = d["X_val"], d["y_val"]

print("\n--- Person 1's 1,163 real handwriting crops (uint8 0-255, what preprocess returns)")
a_old, ms1, _ = acc(old_tf.transform_custom_cnn(False), Xv, yv)
a_new, ms2, pred = acc(new_tf.transform_custom_cnn(False), Xv, yv)
print(f"  original transform : {a_old*100:.2f}%   ({ms1:.3f} ms/img)")
print(f"  fixed transform    : {a_new*100:.2f}%   ({ms2:.3f} ms/img)")

print("\n--- the same crops handed over as float 0-1 (any pipeline that normalises early)")
f01 = Xv.astype(np.float32) / 255.0
b_old, _, _ = acc(old_tf.transform_custom_cnn(False), f01, yv)
b_new, _, _ = acc(new_tf.transform_custom_cnn(False), f01, yv)
print(f"  original transform : {b_old*100:.2f}%   <- the digit is destroyed")
print(f"  fixed transform    : {b_new*100:.2f}%")

print("\n--- regression: official test / val set, uint8")
t_old, _, _ = acc(old_tf.transform_custom_cnn(False), Xt, yt)
t_new, _, _ = acc(new_tf.transform_custom_cnn(False), Xt, yt)
v_new, _, _ = acc(new_tf.transform_custom_cnn(False), Xva, yva)
print(f"  test  original {t_old*100:.2f}%  fixed {t_new*100:.2f}%   (reported 99.36%)")
print(f"  val   fixed    {v_new*100:.2f}%   (reported 99.67%)")

print("\n--- per-class on the volunteer set, fixed transform")
for c in range(10):
    m = yv == c
    print(f"  {c}: {(pred[m] == c).mean()*100:5.1f}%  (n={m.sum()})")

print("\n--- confusion on the volunteer set (rows true, cols pred), fixed transform")
cm = np.zeros((10, 10), int)
for t, p in zip(yv, pred): cm[t, p] += 1
print(cm)
