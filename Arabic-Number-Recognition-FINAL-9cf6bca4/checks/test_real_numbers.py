"""Six numbers cut from the volunteer's sheet, read through the full pipeline.

    python checks/test_real_numbers.py

These crops come from Person 4's photo test (data/raw/demo/volunteer_lines/). They were cut from
a photograph of a ruled table, so each crop carries the table's border lines at its left and right
edges. Two steps are needed before the digits can be read, and they are here, not in the shipped
segmentation, because a clean scan does not have ruled lines:

  1. drop any box taller than 60% of the image and thinner than 3% of its width - that is a border
     line, not a digit;
  2. order what is left left to right, preprocess each crop with the shipped preprocessor, and
     classify the whole line in one batch.

Writes checks/real_numbers_out.txt.
"""
import csv, os, sys
import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from vision.segmentation import segment_number, get_preprocessor    # noqa: E402
from model import CustomCNN                                        # noqa: E402
from transforms_custom import transform_custom_cnn                 # noqa: E402
from transfer_model import build_transfer_resnet18                 # noqa: E402
from transfer_transform import transform_transfer_learning         # noqa: E402

FOLDER = os.path.join(ROOT, "data", "raw", "demo", "volunteer_lines")
ARABIC = "٠١٢٣٤٥٦٧٨٩"


def drop_ruled_lines(boxes, crops, shape):
    H, W = shape
    keep = [(b, c) for b, c in zip(boxes, crops) if not (b.h > 0.6 * H and b.w < 0.03 * W)]
    keep.sort(key=lambda bc: bc[0].x)
    return [c for _, c in keep]


def unwrap(state):
    return state["model_state"] if isinstance(state, dict) and "model_state" in state else state


def load_models():
    custom = CustomCNN()
    custom.load_state_dict(unwrap(torch.load(os.path.join(ROOT, "models", "custom_cnn_best.pt"),
                                             map_location="cpu")))
    transfer = build_transfer_resnet18(pretrained=False)
    ckpt = os.path.join(ROOT, "models", "transfer_resnet18_best.pt")
    if not os.path.isfile(ckpt):
        raise SystemExit("models/transfer_resnet18_best.pt missing - copy it from Drive or run "
                         "scripts/build_transfer_checkpoint.py")
    transfer.load_state_dict(unwrap(torch.load(ckpt, map_location="cpu")))
    return [("Custom CNN", custom, transform_custom_cnn(False)),
            ("ResNet18 (transfer)", transfer, transform_transfer_learning(False))]


def main():
    torch.set_num_threads(1)
    pre = get_preprocessor()
    with open(os.path.join(FOLDER, "labels.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))

    models = [(n, m.eval(), tf) for n, m, tf in load_models()]
    out, totals = [], {n: [0, 0, 0] for n, _, _ in models}   # correct digits, total digits, exact
    for r in rows:
        gray = cv2.imread(os.path.join(FOLDER, r["filename"]), 0)
        seg = segment_number(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        crops = [pre(c) for c in drop_ruled_lines(seg.boxes, seg.crops, gray.shape)]
        want = r["number"]
        line = [f"{r['filename']}: written {want} ({len(want)} digits), {len(crops)} boxes kept"]
        for name, model, tf in models:
            with torch.no_grad():
                preds = model(torch.stack([tf(c) for c in crops])).argmax(1).tolist()
            got = "".join(str(p) for p in preds)
            ok = sum(1 for g, w in zip(got, want) if g == w)
            totals[name][0] += ok; totals[name][1] += len(want); totals[name][2] += int(got == want)
            line.append(f"    {name:<20} {got}  ({ok}/{len(want)} digits)")
        out += line
        print("\n".join(line))

    out.append("")
    for name, _, _ in models:
        ok, tot, exact = totals[name]
        s = f"{name}: digit accuracy {ok/tot*100:.2f}% ({ok}/{tot}), exact numbers {exact}/{len(rows)}"
        out.append(s); print(s)

    with open(os.path.join(HERE, "real_numbers_out.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
