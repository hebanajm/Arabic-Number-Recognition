# Arabic-Indic Handwritten Number Recognition

Reads a handwritten Arabic-Indic number (٠١٢٣٤٥٦٧٨٩) from a photo: preprocess, find the
digits, classify each one, and join them into a single number. A custom CNN trained from
scratch is compared with a transfer-learning model on the same unseen test set.

**Demo, end to end, with the shipped checkpoint:** the five handwritten numbers on
`data/raw/demo/demo_sheet.jpg` are read exactly right, 5 of 5 lines.

## Dataset

* **MADBase** - handwritten Arabic-Indic digits, 60,000 train + 10,000 test, 28x28, ink = 255.
  Source: the AUC Arabic handwritten digits page, https://datacenter.aucegypt.edu/shazeem/
  (dataset repository: https://github.com/mloey/Arabic-Handwritten-Digits-Dataset). The raw
  CSVs are not committed; download them from there and put them in `data/raw/madbase/`.
* **Our own handwriting**:
  * `data/raw/volunteers/writer_001/` holds **ten sheet photos, one page per digit, plus one
    multi-digit sheet** - not cropped images.
  * `data/processed/volunteer_writer001.npz` is the **1,163-crop set**, produced by the inline
    extraction in `notebooks/01_Person1_Data_Audit.ipynb`. `scripts/extract_volunteer_sheets.py`
    is a later, different extractor: run on the same ten sheets it produces **1,323** crops with
    a slightly different per-class distribution (it is less strict about smudges). The two sets
    are not interchangeable; the 1,163 one is the one used for training and for the held-out
    split.
  * the shared team folder, 330 crops, 33 per digit, in `data/processed/shared_volunteers330.npz`.
  * `data/raw/demo/demo_sheet.jpg`, five numbers, evaluation only.
  * Manifest: `data/raw/volunteers/volunteer_manifest.csv`.

## Layout

```
app/app.py                  Streamlit app (Phase 4)
preprocessing/preprocess.py the only digit-crop normaliser in the repo
vision/segmentation.py      detection, splitting, deskew, predict_number()
model.py, transforms_custom.py, train_custom_cnn.py   custom CNN (Phase 2)
transfer_model.py, transfer_transform.py, transfer_train.py, transfer_predict.py  ResNet18 (Phase 3)
predict_custom.py           predictor objects used by the app and the pipeline
predictors.py               the app's model dropdown
evaluate.py                 accuracy / loss / speed for either model; refuses without a split file
compare_models.py           the Phase 3 comparison table
plot_training_curves.py     training curves; outputs to figures/
data.py                     Dataset + split loading
scripts/build_dataset.py    rebuild final_dataset.npz and the split CSVs from MADBase
scripts/audit_leakage.py    proves there is no train/val/test leakage
scripts/extract_volunteer_sheets.py   whole sheets -> one image per digit
tests/test_pipeline.py      preprocessing, splitting and empty-crop checks
checks/                     the Person 3 checks, the robustness table and the six-number photo test, with their output
models/                     custom_cnn_best.pt + eval JSONs and logs; transfer checkpoint is 44.8 MB, see below
data/splits/                train.csv, val.csv, test.csv, train_madbase_only.csv
labels/multi_digit_labels.csv  proposed reading of her multi-digit sheet (unconfirmed)
reports/                    REPORT.md (pipeline fixes), VOLUNTEERS_RESULT.md, AUDIT.md
docs/                       PERSON3_PERSON4.md, README_PERSON4.md
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Where the shipped dataset came from (and what cannot be rebuilt)

`data/processed/final_dataset.npz` was assembled in three steps, and only the first is scripted:

1. `scripts/build_dataset.py --madbase data/raw/madbase` reads the MADBase CSVs, hashes every
   image, drops duplicates inside train and val, drops train/val images pixel-identical to a test
   image, and leaves the official 10,000-image test set untouched. That gives 49,962 train /
   4,981 val / 10,000 test.
2. the 330 shared volunteer crops (`shared_volunteers330.npz`) and 698 of the 1,163 crops in
   `volunteer_writer001.npz` (a stratified 60% of each class) were appended to the train rows,
   giving the shipped 50,990. The other 465 crops became `her_holdout.npz`.
3. nothing else was touched.

**Honest limitation:** step 2 is not scripted, because it depends on the split of her crops, and
`data/raw/madbase/` is not committed. Re-running step 1 alone gives the MADBase-only split, not
the shipped 50,990-row file. The shipped `.npz` files are therefore the artefact of record; the
script rebuilds the MADBase half and the split CSVs. Current sizes: train 50,990, val 4,981, test 10,000. The first 49,962 training rows
are MADBase; the last 1,028 are volunteer handwriting.

**Both models train on this identical 50,990-row split.** The shipped custom CNN was retrained
on it (20 epochs, same recipe as Person 3's original: AdamW, OneCycle, label smoothing, the same
augmentation), and the transfer model is trained on the same file with the same epoch count, so
the Phase 3 comparison has no data confound. Current numbers: custom CNN 99.27% on the official
test and 99.57% on the 465-crop held-out handwriting set (`data/processed/her_holdout.npz`).
Person 3's earlier 20-epoch run on MADBase only (99.36% test) is kept in `models/archive/` as
evidence, not as the canonical model.

## Train

```bash
python train_custom_cnn.py --epochs 20            # custom CNN (the shipped model used 20)
python transfer_train.py --model resnet18         # transfer learning
```

## Evaluate

```bash
python evaluate.py --split val
python evaluate.py --split test                    # final reporting only
python evaluate.py --split volunteer --volunteer data/processed/volunteer_writer001.npz
python compare_models.py                           # the Phase 3 table
```

`evaluate.py` refuses to run when `data/splits/<split>.csv` is missing or does not match the
array length. A random split can score the model on images it trained on.

## Run the app

```bash
streamlit run app/app.py
```

Upload a photo, see the processed image, the digit crops, each predicted digit, the final
number, and pick the model from the dropdown (it lists whichever checkpoints exist in
`models/`).

**The 44.8 MB transfer checkpoint is not in the GitHub upload.** Uploading through Add file ->
Upload files caps at 25 MiB per file, so `models/transfer_resnet18_best.pt` goes to Drive with the
dataset instead. To use it, either copy it from Drive, or run `python
scripts/build_transfer_checkpoint.py`, which rebuilds it from the committed `models/transfer_head.pt`
plus the torchvision ImageNet weights - the rebuilt file scores the same 0.9828 on the held-out
handwriting set. With git on the command line, `git add` the file directly instead. Until it is in
`models/`, the app simply offers the custom CNN.

## Rules for the team

* The test set is touched **once**, at the end, after every setting is frozen.
* Both models go through the same `preprocessing/` and the same `vision/segmentation.py`.
* One copy of each shared file. Two copies always drift.
* Volunteer handwriting goes into TRAIN only, never into val or test.
* `python scripts/audit_leakage.py` before every submission; it exits non-zero on leakage.
* `notebooks/01_Person1_Data_Audit.ipynb` is an **audit record, not a build step**. Do not re-run
  it: its later cells write `preprocessing/preprocess.py` and an old dataset split, which would
  overwrite the fixed preprocessing and the shipped splits.
