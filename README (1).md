# Raqam — Arabic-Indic Handwritten Number Recognition

Reads a handwritten Arabic-Indic number (٠١٢٣٤٥٦٧٨٩) from a photograph: binarise, find the digits,
straighten the line, split the ones that touch, group them into rows, classify each crop, and join
them into one number. A **custom CNN trained from scratch** is compared with a **frozen ImageNet
ResNet18** on the same unseen test set, behind the same segmentation.

- **Live demo:** https://hebanajm.github.io/Arabic-Number-Recognition/
- **Code:** this repository. The project itself is in `Arabic-Number-Recognition-FINAL-9cf6bca4/`; the website is in `docs/`.
- **Full code, one notebook:** `Raqam_by_person.ipynb` (every file of the project, split by team member, with a working run at the end).

## Results

| Metric | Custom CNN | ResNet18 (transfer) |
|---|---|---|
| Test accuracy (10,000 unseen MADBase digits) | **99.27%** | 99.17% |
| Worst class accuracy (digit ٠) | 95.90% | **98.30%** |
| Real handwriting (465 held-out crops) | **99.57%** | 98.28% |
| Validation loss, final epoch | **0.0483** | 0.0765 |
| Training time (same machine) | 2064 s | **1952 s** |
| Model file size | **1.76 MB** | 44.81 MB |
| Inference per digit (one CPU core) | **0.89 ms** | 35.79 ms |

Everything is measured on unseen data. The written version, including the robustness table and the
six-number real-photo test, is `reports/COMPARISON.md`.

## What is where

```
Arabic-Number-Recognition-FINAL-9cf6bca4/
  preprocessing/preprocess.py   the only digit-crop normaliser (28x28, 20 px longest side, centred)
  vision/segmentation.py        detection, splitting, deskew, line grouping, predict_number_lines()
  model.py, transforms_custom.py, train_custom_cnn.py       custom CNN (from scratch)
  transfer_model.py, transfer_transform.py, transfer_train.py, transfer_predict.py   ResNet18
  predict_custom.py, predictors.py                          predictor objects + model dropdown
  evaluate.py, compare_models.py                            evaluation and the comparison table
  app/app.py                                                Streamlit application
  data/processed/final_dataset.npz, data/splits/*.csv        dataset and splits
  models/custom_cnn_best.pt                                  trained custom CNN (1.76 MB)
  models/transfer_head.pt                                    trained 10-class head (22 KB)
  reports/                                                   COMPARISON.md, REPORT.md, AUDIT.md
docs/                                                       the website served by GitHub Pages
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r Arabic-Number-Recognition-FINAL-9cf6bca4/requirements.txt
```

## Run the application

```bash
cd Arabic-Number-Recognition-FINAL-9cf6bca4
streamlit run app/app.py
```

Upload a photo or use the camera; the app draws every detected box, lists every crop with its label
and confidence, and reads the whole number.

## The transfer model

`models/transfer_head.pt` holds only the trained 10-class head: the backbone is frozen ImageNet
weights, 44 MB of it, which nobody trained. The full checkpoint is either downloaded next to it
(`transfer_resnet18_best.pt`) or rebuilt from the head:

```bash
python scripts/build_transfer_checkpoint.py     # downloads the ImageNet weights once, writes models/transfer_resnet18_best.pt
```

## Reproduce the experiments

The raw MADBase CSVs are not committed; download them from
<https://datacenter.aucegypt.edu/shazeem/> into `data/raw/madbase/`, then:

```bash
python scripts/build_dataset.py        # rebuild final_dataset.npz and the split CSVs
python train_custom_cnn.py             # custom CNN
python transfer_train.py               # ResNet18 head
python evaluate.py --model custom   --split test
python evaluate.py --model transfer --split test
python compare_models.py               # the Phase 3 comparison table
```

`evaluate.py` refuses to report accuracy without an explicit split file, so training accuracy can
never be quoted by accident.

## Dataset

- **MADBase** — handwritten Arabic-Indic digits, 60,000 train + 10,000 test, 28×28. Source:
  <https://datacenter.aucegypt.edu/shazeem/>. After removing 5,057 duplicate images the training
  set is 49,962 and validation 4,981; the 10,000-image test set was left byte-identical.
- **Our own handwriting** — ten photographed pages (one digit per page) plus a multi-digit sheet,
  1,163 crops; 465 of them never entered training and are the "real handwriting" score.
- **Demo sheet** — five numbers written by a teammate who contributed no training data.

## Known limits

Segmentation, not classification, is the bottleneck: on six numbers cut from a real photo both
models fall to 81.8% per digit. Gaussian noise at σ=40 drops both to about 49%. ٠ is the weakest
class (95.9%) because Arabic-Indic zero is a small dot. The handwriting score is one hand the model
has seen, not a stranger's.
