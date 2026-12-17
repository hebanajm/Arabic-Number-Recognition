# AUDIT — اقرأ في دقيقتين / read in two minutes

## بالعربي

**الريبو جاهز للتسليم في ٣ حاجات، وناقصه حاجة واحدة كبيرة.**

١. المراحل ١ و٢ و٤ خلصانين: الداتا والـ splits، والموديل ٩٩.٢٧٪ على الـ test الرسمي و٩٩.٥٧٪ على خط اليد المحجوز، والـ app شغال. جربته بنفسي على ورقة الديمو الخمسة أرقام: طلعهم كلهم صح، ٥ من ٥.
٢. مفيش تسريب: مفيش صورة test في الـ train ولا في الـ val، مفيش صورة val في الـ train، الـ ٤٦٥ صورة بتوعك اللي بنقيس عليهم مش في التدريب، والـ ٣٣٠ صورة بتاعة التيم في الـ train بس.
٣. موديل الـ transfer learning اتدرب، بس بطريقة الـ frozen backbone: الباكبون فضل ثابت واتدرب راس التصنيف بس. ده مسموح في الأسايمنت، وهو اللي الـ CPU يقدر عليه. والنتيجة إن الموديل بتاعنا كسب في كل حاجة تقريبًا ما عدا أسوأ كلاس في الـ test. الناقص بس: fine-tune كامل على GPU.
٤. حاجات صغيرة: ٣ متطوعين فاضيين في المانيفست، وقراءة الورقة الطويلة محتاجة تتأكد منها.

**قبل التسليم: الـ checkpoint (١.٧ ميجا) يطلع على جيت هب مع الكود، والـ npz والداتا الخام على الدرايف.** التفاصيل تحت.

## In English

**Three of the four phases are done and verified; one big item is missing.**

1. Phases 1, 2 and 4 are complete: dataset and splits, the custom CNN at **99.27% on the
   official MADBase test set and 99.57% on held-out handwriting**, and a working app. I ran the whole stack on her five-number
   demo sheet: **5 of 5 lines exact**.
2. No leakage, proved by counts (section 2).
3. **The transfer model is trained, but as a frozen-backbone model.** Only the 10-class head
   was trained; the ResNet18 backbone stayed frozen. The assignment allows this ("train the new
   classification layer and, if appropriate, some of the pre-trained layers"), and it is what a
   CPU can do. It loses to the custom CNN on every axis except worst-class test accuracy. A
   full fine-tune on a GPU is the one experiment still open.
4. Small gaps: three volunteer rows still empty in the manifest; the long-sheet reading needs
   her confirmation.

---

## 1. Phase by phase

| Assignment item | Status | Where |
|---|---|---|
| Existing Arabic-Indic dataset, source named | done | README (AUC page + repository link). The raw CSVs are not committed; download them into `data/raw/madbase/` |
| Additional handwritten samples | partial | 330 shared + her 1,163; 3 manifest rows empty |
| Digitise and label | done | `notebooks/01_Person1_Data_Audit.ipynb`, `labels/multi_digit_labels.csv` |
| Combine into one structure | done | `scripts/build_dataset.py` |
| Preprocess with OpenCV | done | `preprocessing/preprocess.py` |
| Split train/val/test, test kept apart | done | `data/splits/*.csv`, sizes 50,990 / 4,981 / 10,000 |
| Detect digit regions (findContours) | done | `vision/segmentation.py: find_boxes` |
| Sort boxes in reading order | done | `vision/segmentation.py: order_boxes` |
| Crop and prepare each digit | done | `extract_crops` + `preprocess_digit_crop` |
| Custom CNN from scratch | done | `model.py`, `train_custom_cnn.py`, `models/custom_cnn_best.pt` (retrained on the full split, 99.27% test, 99.57% on held-out handwriting) |
| Train + track loss/accuracy | done | `models/custom_cnn_log.json`, `figures/training_curves_custom_cnn.png
figures/training_curves_transfer_resnet18_log.png` |
| Join digits into one number | done | `vision/segmentation.py: predict_number` |
| Pre-trained model, adapted head | done (frozen backbone) | `transfer_model.py`, `transfer_train.py`, `models/transfer_resnet18_best.pt` |
| Same pipeline for both models | done | `predictors.py`, `predict_number` |
| Compare the five metrics + real images | done | `reports/COMPARISON.md`, `compare_models.py` |
| Comparison report | done | `reports/COMPARISON.md` (Phase 3), `reports/REPORT.md` (pipeline) |
| Working app, upload / crops / number / model choice | done | `app/app.py` |
| README, requirements | done | `README.md`, `requirements.txt` |
| Demo on numbers never trained on | done | `data/raw/demo/demo_sheet.jpg  data/raw/demo/volunteer_lines/  (six crops + labels.csv, from Person 4)`, 5/5 exact |

## 1b. Both models on the identical split

Phase 3 is graded on the comparison, so the two models must see the same training data. They do:
`data/processed/final_dataset.npz`, train = 50,990 rows (MADBase 49,962 + 330 shared volunteers +
698 of her crops), 20 epochs each.

Like-for-like on the same 465 held-out crops, both 20 epochs, only the training data differs:

| | MADBase train only (archived) | full 50,990 split (shipped) |
|---|---|---|
| official test | 99.36% | 99.27% |
| held-out handwriting (465) | 97.20% | **99.57%** |
| held-out class ١ | 79.0% | **96.8%** |

That is +2.37 points of handwriting and +17.8 points on her ones for 0.09 of a point on
MADBase. The volunteer data earned its place.

| | custom CNN | ResNet18 transfer |
|---|---|---|
| training rows | 50,990 | 50,990 (same file) |
| what was trained | whole network, 20 epochs (best at 16) | frozen backbone, 10-class head only (40 epochs on cached features, best at 27) |
| official test accuracy | 99.27% | 99.17% |
| held-out handwriting (465 crops) | **99.57%** | 98.28% |
| model size | **1.76 MB** | 44.81 MB |
| parameters | **435,754** | 11,181,642 |
| inference per digit | **0.888 ms** | 35.792 ms |
| training time | 2064 s of learning | 1952 s, of which 5.3 s is learning and 1947 s is one-off feature extraction |

Two footnotes that must travel with those numbers:

1. **The training times are not comparable.** Person 3's original 698 s was a Colab GPU; the
   2064 s above is one CPU core on the review machine. Same column, different hardware, so a
   like-for-like time comparison only exists if both models are retrained on the same machine.
2. **The retrain cost 0.09 points on the MADBase test set** (99.36% -> 99.27%, 9 images out of
   10,000) and bought 17.8 points on her handwritten ones (78.7% -> 96.8%): held-out handwriting
   overall went to 99.57%. That is the trade the volunteer data makes, and it is the right one
   for this project, whose subject is real handwriting rather than the last decimal on MADBase.
   The MADBase-only 20-epoch model is kept in `models/archive/` so the trade is visible.

The handwriting number quoted anywhere in the report is the **465-crop holdout**
(`evaluate.py --split holdout`), because her other 698 crops are now in training. The old
`--split volunteer` number is contaminated and must not appear in the comparison table.

## 2. Leakage audit — the counts

`python scripts/audit_leakage.py` (exits non-zero on any leak):

```
[PASS] test images inside train: 0 shared hashes
[PASS] test images inside val: 0 shared hashes
[PASS] val images inside train: 0 shared hashes
[PASS] duplicates inside train: 0 repeats
[PASS] duplicates inside val: 0 repeats
[INFO] duplicates inside test: 1 repeat in the official MADBase test set, kept as-is
[PASS] her 465-crop holdout inside train: 0 shared hashes
[PASS] her 465-crop holdout inside val/test: 0 shared hashes
[PASS] volunteer 330 inside val/test: 0 shared hashes
[INFO] volunteer 330 rows inside train: 330 of 330 (all of them, by design)
[INFO] sizes: train 50,990, val 4,981, test 10,000
RESULT: no leakage
```

* **The 465-crop handwriting holdout** (`data/processed/her_holdout.npz`) is 40% of her crops,
  stratified. It is not in train, val or test. It is the only honest way to quote a handwriting
  number once the other 698 of her crops are used for training.
* **The five demo numbers** exist only as a photo (`data/raw/demo/demo_sheet.jpg`). They are not
  in any npz array, so they cannot be in training. Nothing in the repo reads that file except
  the demo check.
* **The 330 volunteer images** are in train only, all 330, and zero of them appear in val or test.
* **One duplicate inside the official test set** is a property of MADBase itself. The test set is
  kept byte-identical to MADBase so results stay comparable with published MADBase numbers,
  so it is reported, not removed.

## 3. What would have embarrassed her in a live demo or a code read

Found and fixed in this assembly:

1. **`checks/` scripts had hardcoded `/tmp/...` paths** and would crash on any other machine.
   Now repo-relative, and the three that compare against the pre-fix file ask for it through
   `OLD_TRANSFORMS` with a clear message (see `checks/README.md`).
2. **Two copies of `preprocess_digit_crop`** (hers and Person 2's fallback). One is gone; every
   module imports `preprocessing/preprocess.py`.
3. **Two custom-CNN definitions and two evaluators** were about to ship. Removed: one `model.py`,
   one `evaluate.py`, one `predictors.py` for the dropdown.
4. **`evaluate.py` could run without a split file.** It now refuses, and also refuses when the
   split file and the dataset disagree on size.

**Person 4's work is in the report, not in the repo.** He trained a full ResNet18 fine-tune
(five epochs, 64x64) and it was evaluated here through the fixed preprocessing on our split: test
98.79%, her holdout 98.71%, volunteer 98.62%. It loses to both of our models on the test set, so
it is not shipped, but its robustness table and its six-number photo test are, as
`checks/test_robustness.py` and `checks/test_real_numbers.py`, and the numbers are in
`reports/COMPARISON.md`. His independent reading of the volunteer's long sheet also corrected two
rows of `labels/multi_digit_labels.csv` (220614897, 123458); the sixth line is left flagged as
unresolved because the segmenter drops a glyph there and no model can settle it.

Worth saying out loud rather than being caught:

5. **The app shows two models only when both checkpoints are in `models/`.** The custom CNN
   (1.8 MB) commits through the browser; the transfer one is 44.8 MB, which is over the 25 MiB
   browser cap, so it comes from Drive or from the rebuild script. Right after a fresh clone the
   dropdown shows one model, and that is the normal state, not a bug.
6. **`checks/test_predictor_contract.py` runs all eight steps** when
   `models/transfer_resnet18_best.pt` is present. Without it, step 7 skips with a message telling
   you to run `scripts/build_transfer_checkpoint.py` - do not present that skip as a pass.
7. **`reports/VOLUNTEERS_RESULT.md` quotes numbers from a stand-in CNN**, not from
   `custom_cnn_best.pt`. It says so at the top. Do not merge those numbers into the Phase 3 table.
8. **Her ١ is still the weakest class, but it is no longer a failure**: on the 465 held-out
   crops the shipped model gets 60 of 62 ones right (2 read as ٠), 96.8%. The archived
   MADBase-only model got 79.0% on the same crops. Quote the shipped numbers.

## 4. What to upload to GitHub, and what goes to Drive

**Commit (all code and evidence; the custom-CNN checkpoint is 1.8 MB and goes in with the rest -
the 44.8 MB transfer checkpoint does not fit a browser upload, see the note below):**

```
README.md  requirements.txt  CHANGES.md  .gitignore
app/app.py
preprocessing/preprocess.py  preprocessing/__init__.py
vision/segmentation.py
model.py  data.py  transforms_custom.py  predict_custom.py  predictors.py  train_custom_cnn.py
transfer_model.py  transfer_transform.py  transfer_train.py  transfer_predict.py
evaluate.py  compare_models.py  plot_training_curves.py
scripts/build_dataset.py  scripts/audit_leakage.py  scripts/extract_volunteer_sheets.py
tests/test_pipeline.py
checks/measure_transform_impact.py  checks/test_duplicate_transform.py
checks/test_predictor_contract.py  checks/test_transform_fix.py
checks/test_robustness.py  checks/test_real_numbers.py
checks/README.md  checks/smoke.log  checks/measure_out.txt  checks/robustness_out.txt  checks/real_numbers_out.txt
models/custom_cnn_best.pt  models/custom_cnn_best_eval_test.json  models/custom_cnn_best_eval_holdout.json
models/transfer_head.pt  models/transfer_resnet18_log.json
scripts/build_transfer_checkpoint.py   (rebuilds models/transfer_resnet18_best.pt from the committed head)
models/transfer_resnet18_best.pt   OPTIONAL, 44.8 MB: Drive, or add with git if you have it
models/transfer_resnet18_best_eval_test.json  models/transfer_resnet18_best_eval_holdout.json
models/custom_cnn_best_eval_val.json  models/custom_cnn_best_eval_volunteer.json
models/custom_cnn_log.json
experiments/no_aug_best_eval_volunteer.json experiments/no_aug_log.json experiments/thick_aug_best_eval_volunteer.json experiments/thick_aug_log.json
figures/training_curves_custom_cnn.png
figures/training_curves_transfer_resnet18_log.png
data/splits/train.csv  data/splits/val.csv  data/splits/test.csv
data/splits/train_madbase_only.csv
labels/multi_digit_labels.csv
notebooks/01_Person1_Data_Audit.ipynb
reports/REPORT.md  reports/VOLUNTEERS_RESULT.md  reports/AUDIT.md
docs/PERSON3_PERSON4.md  docs/README_PERSON4.md
data/raw/demo/demo_sheet.jpg
```

**The 44.8 MB transfer checkpoint and GitHub's browser upload.** Uploading through Add file ->
Upload files caps at 25 MiB per file, so `models/transfer_resnet18_best.pt` cannot go in that way.
It lives on Drive with the dataset, and `python scripts/build_transfer_checkpoint.py` rebuilds it
from the committed `models/transfer_head.pt` plus the torchvision ImageNet weights - the rebuilt
file scores the same 0.9828 on the 465 held-out handwriting crops. If she has git on the command
line, `git add` takes the 44.8 MB file directly and it can be pushed as normal.

**Drive, not GitHub** (size):

```
data/processed/final_dataset.npz        11 MB
data/processed/volunteer_writer001.npz  0.2 MB  (keep with the dataset, not the code)
data/processed/shared_volunteers330.npz 40 KB
data/processed/her_holdout.npz          66 KB
data/raw/madbase/*.csv                  ~130 MB
data/raw/volunteers/writer_001/isolated/*.jpg        ten sheet photos, one per digit
data/raw/volunteers/writer_001/multi_digit/*.jpg     one multi-digit sheet
models/transfer_resnet18_best.pt        44.8 MB  (over the 25 MiB browser cap; the rebuild script covers it)
```

The README already links the dataset's source page (the AUC Arabic handwritten digits page and
its repository). Add one line to the README saying which of these files the team's Drive holds.

**Never commit:** `__pycache__/`, `.venv/`, any `*.pyc`.
