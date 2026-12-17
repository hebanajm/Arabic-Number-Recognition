"""One evaluator for both models, so the comparison runs on the same code path, the same
test list and the same metric definitions.

python evaluate.py --split val
python evaluate.py --split test                     # FINAL reporting only, never for tuning
python evaluate.py --split volunteer --volunteer data/processed/volunteer_writer001.npz
python evaluate.py --model transfer --ckpt models/transfer_resnet18_best.pt --split test

--model custom   Person 3's CustomCNN   + transform_custom_cnn
--model transfer Person 4's ResNet18   + transform_transfer_learning
"""
import argparse, csv, json, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import DigitDataset, load_split, load_volunteer

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_DIR = os.path.join(HERE, "data", "splits")


def require_split_file(split, n_rows):
    """Refuse to evaluate without a recorded split.

    Without this, an evaluator that builds its own random split can score the model on
    images it trained on. A missing file is a hard error, not a warning.
    """
    if split not in ("train", "val", "test"):
        return None
    path = os.path.join(SPLIT_DIR, f"{split}.csv")
    if not os.path.isfile(path):
        raise SystemExit(
            f"ERROR: {path} not found.\n"
            "Refusing to evaluate: a random split can test on training images.\n"
            "Build it first:  python scripts/build_dataset.py")
    with open(path, newline="") as fh:
        rows = sum(1 for _ in csv.DictReader(fh))
    if rows != n_rows:
        raise SystemExit(
            f"ERROR: {path} lists {rows} rows but the {split} array has {n_rows}.\n"
            "The split file and the dataset disagree; rebuild one of them.")
    return path


@torch.no_grad()
def evaluate_model(model, transform, images, labels, device="cpu", bs=512):
    model.eval().to(device)
    loader = DataLoader(DigitDataset(images, labels, transform), bs)
    preds, t0 = [], time.time()
    for x, _ in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
    preds = torch.cat(preds).numpy()
    labels = np.asarray(labels)
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return dict(
        accuracy=float((preds == labels).mean()),
        per_class_acc=[float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(10)],
        confusion_matrix=cm.tolist(),
        ms_per_image=1000 * (time.time() - t0) / len(labels),
        n_images=int(len(labels)),
    )


def _resolve(path):
    """Accept a path relative to the project root even when we are run from deliver/."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    alt = os.path.join(HERE, "..", path)
    return alt if os.path.exists(alt) else path


def build(model_name, ckpt, device):
    if model_name == "transfer":
        from transfer_model import build_transfer_resnet18
        from transfer_transform import transform_transfer_learning
        model = build_transfer_resnet18(pretrained=False)
        tf = transform_transfer_learning(train=False)
    else:
        from model import CustomCNN
        from transforms_custom import transform_custom_cnn
        model = CustomCNN()
        tf = transform_custom_cnn(train=False)
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]        # Person 3's checkpoint format
    model.load_state_dict(state)            # Person 4 saves a plain state_dict
    return model, tf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["custom", "transfer"], default="custom")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--data", default="data/processed/final_dataset.npz")
    p.add_argument("--volunteer", default="data/processed/volunteer_writer001.npz")
    p.add_argument("--holdout", default="data/processed/her_holdout.npz")
    p.add_argument("--split", choices=["val", "test", "volunteer", "holdout"], default="val")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    ckpt = _resolve(a.ckpt or os.path.join(
        HERE, "models",
        "transfer_resnet18_best.pt" if a.model == "transfer" else "custom_cnn_best.pt"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tf = build(a.model, ckpt, device)

    if a.split == "holdout":
        # 40% of Person 1's own crops, stratified, in no split: the honest handwriting number
        # once the other 698 of her crops are used for training.
        path = _resolve(a.holdout)
        if not os.path.isfile(path):
            raise SystemExit(f"ERROR: {path} not found; the held-out handwriting set is missing")
        _h = np.load(path)
        X, y = _h["X"], _h["y"]
    elif a.split == "volunteer":
        X, y = load_volunteer(_resolve(a.volunteer))
    else:
        X, y = load_split(_resolve(a.data), a.split)
        require_split_file(a.split, len(X))

    # A 224x224 batch of 512 floats is ~300 MB, which OOMs a 2 GB machine. The transfer model
    # gets a small batch; the custom CNN at 28x28 is fine at 512.
    bs = 32 if a.model == "transfer" else 512
    r = evaluate_model(model, tf, X, y, device, bs=bs)
    r.update(model=a.model, checkpoint=os.path.basename(ckpt), split=a.split,
             n_params=sum(q.numel() for q in model.parameters()),
             model_size_mb=round(os.path.getsize(ckpt) / 1e6, 3))

    print(f"{a.model} | {a.split} accuracy: {r['accuracy']:.4f} "
          f"({r['n_images']} images, {r['ms_per_image']:.3f} ms/img)")
    print("per-class:", " ".join(f"{i}:{v:.3f}" for i, v in enumerate(r["per_class_acc"])))
    print("confusion matrix (rows=true, cols=pred):")
    print(np.array(r["confusion_matrix"]))

    out = a.out or ckpt.replace(".pt", f"_eval_{a.split}.json")
    json.dump(r, open(out, "w"), indent=2)
    print("written:", out)


if __name__ == "__main__":
    main()
