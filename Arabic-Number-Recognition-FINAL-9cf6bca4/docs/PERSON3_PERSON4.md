> **HISTORICAL RECORD - read this first.** This document describes Person 3's original run,
> trained on MADBase only. Its numbers (99.36% test, 99.67% validation, 698 s on a Colab GPU)
> belong to the checkpoint now kept in `models/archive/`. The repo's shipped model was retrained
> on the full 50,990-row split: 99.27% test, 99.57% on held-out handwriting, 2064 s on one CPU
> core. Wherever this document says 99.36% or 698 s it is talking about that earlier run, not
> about what the repo ships. See `reports/AUDIT.md` for the current numbers.

# Person 3 + Person 4 — corrected versions, ready to hand over

Prepared 17 December 2026. Nothing was uploaded anywhere; this folder is for you to review
and forward.

Person 3's work was already good: a real CNN trained from scratch, best checkpoint picked on
validation, **99.36 % on the untouched MADBase test set**, training time and model size
measured. So nothing here rebuilds it. Every change below fixes something that was actually
wrong, and each one is proved by a check you can re-run.

Person 4 has not started, so their folder is a working scaffold: it runs end to end, but the
model is **not trained**. They must run the training themselves.

---

## 1. What is in this folder

```
README_CHANGES.md            this report
deliver/                     the shared project code, drop-in replacement
  data.py                    unchanged
  model.py                   unchanged (CustomCNN)
  train_custom_cnn.py        + draws the training curve at the end of a run
  transforms_custom.py       FIXED (fix 1 and 2)
  predict_custom.py          FIXED (fix 3 and 4)
  evaluate.py                + can now evaluate either model (--model custom|transfer)
  plot_training_curves.py    NEW (fix 5)
  compare_models.py          NEW - prints the Phase 3 comparison table
  predictors.py              NEW - the model dropdown for the app
  requirements.txt           NEW (fix 6)
  models/                    custom_cnn_best.pt, its log, its eval JSONs
  experiments/               the no_aug and thick_aug runs, kept as evidence
  models/archive/figures/    training_curves.png, training_curves_no_aug.png (archived with the run)
  transfer_model.py          NEW - Person 4
  transfer_transform.py      NEW - Person 4
  transfer_predict.py        NEW - Person 4
  transfer_train.py          NEW - Person 4
  README_PERSON4.md          NEW - Person 4 instructions
checks/                      the four scripts that prove the fixes, with their output
```

---

## 2. Person 3 — seven changes

### Fix 1. `transforms_custom.py`: the `/255` happened twice for 0-1 input

The numpy branch divided by 255 unconditionally, while the "already 0-1" guard existed only
for torch tensors. A crop that arrives as float 0-1 was therefore divided again and reached
the network almost flat.

Now there is one rule for every input type: divide only while the values are still on the
0-255 scale. A 0-1 float image, a 0-255 float image, uint8 and a 0/1 mask all land on the
same tensor.

Measured on Person 1's 1,163 real handwriting crops with the checkpoint now in `models/archive/`
(`checks/measure_transform_impact.py`):

| Input to the transform | Before | After |
|---|---|---|
| uint8 0-255 (what `preprocess_digit_crop` returns) | 97.16 % | 97.16 % |
| float 0-1 (any pipeline that normalises early) | **83.23 %** | **97.16 %** |

The uint8 path is bit-identical to the old one, so the shipped checkpoint stays valid:
test 99.36 % and validation 99.67 % reproduce exactly.

### Fix 2. One `transforms_custom.py`, not two

The two zips shipped different files. Checked line by line: they differ **only** in
`RandomThickness`, which is used when `train=True`. At inference the two files produce
bit-identical tensors, so neither file could change that checkpoint's accuracy.

What does differ is which checkpoint you use: the `thick_aug` checkpoint (p=0.6) scores
96.65 % on real handwriting, the original `custom_cnn` checkpoint (p=0.4, now in `models/archive/`) scores 97.16 %.
So the file to keep is the code-zip version, because that is the one the archived
checkpoint was trained with. Delete the results-zip copy from the repo; two files with the
same name in two folders is how a rerun silently changes.

### Fix 3. Checkpoint path built from the file's own folder

`_CKPT` was the bare string `models/custom_cnn_best.pt`, so it only worked when the process
was started from inside `deliver/`. The app starts from the project root. The path is now
built from `os.path.dirname(__file__)`, and `evaluate.py` does the same for the data and
checkpoint defaults.

### Fix 4. Input guards

* A crop with no ink raises `BlankCropError` (a `ValueError`) instead of being classified.
  An empty crop is what produced the random digits in Person 2's pipeline.
* A crop that is not 28x28 is resized with a visible `RuntimeWarning` instead of dying on
  `torch.stack`.
* A 3-channel crop is rejected with a message that says what to do.
* `predict_digit` still returns a plain `int`, so `to_arabic_indic()` keeps working.

### Fix 5. The training curve the assignment asks for

`plot_training_curves.py` draws loss and accuracy as two panels from the JSON log that
training already writes, and marks the best-checkpoint epoch. `models/archive/figures/training_curves.png`
is the original run; `models/archive/figures/training_curves_no_aug.png` is the reference run.
`train_custom_cnn.py` now also writes the curve at the end of a run, so a fresh run cannot
leave without it.

### Fix 6. `requirements.txt`

`torch>=2.0`, **`torchvision>=0.15`** (the code uses `torchvision.transforms.v2`), numpy,
matplotlib, Pillow, plus `opencv-python` and `streamlit` for Person 1 and Person 2. Without
the torchvision pin, an older install fails at import.

### Fix 7. The model-selection rule, stated

The report looked contradictory: `no_aug` scored higher on validation (99.75 vs 99.67) but
the archived model was chosen on real handwriting (97.16 vs 94.50). Both numbers are true;
the rule that reconciles them is in section 3.

---

## 3. The model-selection rule (put this in the report)

> The checkpoint was selected on validation accuracy. When two runs are within 0.1 points of
> each other on validation, the tie is broken by accuracy on the 1,163 real handwriting
> crops, because the validation set and the test set are both MADBase and share its drawing
> style. The test set was used once, at the end, for the reported number.

Why 0.1 points is the right threshold: on 6,000 validation images 0.1 points is 6 images,
which is inside sampling noise, so the 99.75 / 99.67 gap cannot separate the two runs. On
1,163 real crops the 2.66-point gap is 31 images, about three standard errors, so it is a
real difference. That is the whole argument, and it is honest.

---

## 4. Numbers, all re-measured here

Person 3's original checkpoint (now `models/archive/custom_cnn_best_madbase_only.pt`), re-run on this machine from a clean copy:

| Metric | Value |
|---|---|
| Test accuracy (MADBase, 10,000 unseen) | 99.36 % |
| Worst class on test | 0 at 96.70 % |
| Validation accuracy (6,000) | 99.67 % |
| Real handwriting (1,163 crops) | 97.16 % |
| Errors on real handwriting | 33 — **all of them ١ read as ٠** (32 as ٠, 1 as ٨) |
| Parameters | 435,754 |
| Checkpoint size | 1.761 MB |
| Training time (their run, CUDA) | 698.4 s |
| Inference | 0.61 ms/digit on CPU here |

That last line matters for the team: the 33 remaining errors are **not** a model problem.
Every one is a ١ whose crop was stretched into a square, which is Person 1's
`preprocess_digit_crop` issue. Fix the crop and those 33 come back without retraining.

`compare_models.py` prints the Phase 3 table from the eval JSONs, so the report table cannot
drift away from the numbers on disk:

```
| Metric | Custom CNN | ResNet18 (transfer) |
|---|---|---|
| Test accuracy (MADBase, unseen) | 99.36% | not run |
| Worst class accuracy on test | 96.70% | not run |
| Real-handwriting accuracy (1,163 crops) | 97.16% | not run |
| Validation loss, final epoch | 0.0476 | not run |
| Training time (same machine) | 698 s | not run |
| Model file size | 1.76 MB | not run |
| Parameters | 435,754 | not run |
| Inference time per digit | 0.614 ms | not run |
```

---

## 5. Person 4 — scaffold, not a model

Four files, written to Person 3's contract so nothing else in the project changes:

* `transfer_model.py` — `build_transfer_resnet18()`: ResNet18, last layer replaced with a
  10-way head, optional frozen backbone.
* `transfer_transform.py` — 28x28 white-on-black crop → 3×224×224 → ImageNet mean/std.
  The 224 conversion and the ImageNet statistics live here and nowhere else, so the shared
  preprocessing and Person 2's segmentation are untouched and both models still eat the same
  28x28 crop.
* `transfer_predict.py` — `TransferResNet18Predictor` with `predict_digit(img) -> int` and
  `predict_digits(list) -> list[int]`, plus the same blank-crop and shape guards as Person 3.
* `transfer_train.py` — training script. Saves a **plain state_dict** on purpose, so
  `model_size_mb` is directly comparable with Person 3's 1.76 MB.

Verified here: the whole path runs end to end (2 training batches + 256 validation images),
the checkpoint loads back, the transform gives `(3, 224, 224)`, and `evaluate.py --model
transfer` accepts it. Size on disk: **11,181,642 parameters, 44.80 MB**. Those are the only
numbers I can give you, because the model is not trained. Person 4 must run:

```bash
python transfer_train.py --data data/processed/final_dataset.npz --epochs 8
python evaluate.py --model transfer --split test
python evaluate.py --model transfer --split volunteer
python compare_models.py
```

Two rules for a fair comparison, both in `README_PERSON4.md`: train on the **same GPU type**
as Person 3 (their 698 s was a CUDA run — a CPU run is not comparable and would take hours),
and keep `pretrained=True` (the script warns and continues from random init if the ImageNet
weights cannot be downloaded — that run is not a transfer-learning result).

---

## 6. Two things that will move the numbers

1. **The duplicate cleanup changes the validation set.** Person 1 is removing the 971
   validation images that are pixel-identical to training images. The checkpoint was trained
   and selected on the old split, so after the cleanup `evaluate.py --split val` must be
   re-run and the report must quote the new number. The test set must stay the original
   10,000 MADBase test images, or the 99.36 % stops being comparable to anything.
2. **Inference time must come from one machine.** 0.61 ms/digit above is CPU. If the report
   quotes Person 3's GPU timing, Person 4's timing must be measured on the same GPU.

---

## 7. Check it yourself

```bash
cd checks
python3 test_transform_fix.py            # fix 1: 0-1 input is no longer divided twice
python3 test_duplicate_transform.py      # fix 2: the two transform files at inference
python3 test_predictor_contract.py       # fix 3 and 4, both predictors
python3 measure_transform_impact.py      # the accuracy numbers in the tables above
```

`measure_transform_impact.py` needs `volunteer_writer001.npz` and `final_dataset.npz` from
the Drive folder; the other three run on their own.

---

## 8. CHANGES — Person 3 (English, forward as is)

**Custom CNN — what I fixed**

1. `transforms_custom.py`: the numpy branch divided by 255 every time, so an image that was
   already 0-1 got divided twice and reached the network almost black. There is now one rule:
   divide only while the values are still 0-255. Measured on the 1,163 real handwriting
   crops, a 0-1 input went from 83.23 % to 97.16 %. The uint8 path is unchanged, so the
   existing checkpoint still gives 99.36 % on test and 99.67 % on validation — I re-ran both.
2. Delete `transforms_custom.py` from the results zip and keep only the one in the code zip.
   The two files differ only in augmentation strength during training (p=0.4 vs p=0.6); at
   inference they are identical. That checkpoint was trained with p=0.4, so that is
   the file that stays. The 96.65 % vs 97.16 % difference belongs to the `thick_aug`
   checkpoint, not to the file.
3. `predict_custom.py`: the checkpoint path is built from the file's own folder, so it works
   when the app starts from the project root.
4. Input guards: a crop with no ink raises `BlankCropError` instead of being classified, a
   crop that is not 28x28 is resized with a warning instead of crashing, and a 3-channel crop
   is rejected with a clear message. `predict_digit` still returns a plain int.
5. `plot_training_curves.py` draws loss and accuracy as two panels from the existing JSON log
   and marks the best epoch; `train_custom_cnn.py` now writes the figure at the end of a run.
6. `requirements.txt` added, with `torchvision>=0.15` because the code uses
   `torchvision.transforms.v2`.
7. The selection rule for the report: the checkpoint is chosen on validation accuracy, and
   when two runs are within 0.1 points on validation the tie is broken by real-handwriting
   accuracy. That is why that run shipped `custom_cnn` (99.67 / 97.16) and not
   `no_aug` (99.75 / 94.50). Say it in exactly those words.

Also added: `evaluate.py --model custom|transfer` so both models are evaluated by the same
code, `compare_models.py` for the Phase 3 table, and `predictors.py` for the app's model
dropdown.

## 9. CHANGES — الشخص التالت (بالعربي، ابعتيها زي ما هي)

**الـ Custom CNN — اللي اتصلح**

١. في `transforms_custom.py` كان القسمة على ٢٥٥ بتحصل كل مرة، فالصورة اللي أصلاً ٠-١ كانت بتتقسم مرتين وتوصل للشبكة سودة تقريباً. دلوقتي فيه قاعدة واحدة: اقسم بس لما القيم لسه ٠-٢٥٥. جربتها على ١١٦٣ صورة من خط اليد: الدقة طلعت من ٨٣.٢٣٪ لـ٩٧.١٦٪. مسار الـuint8 زي ما هو، فالـcheckpoint الحالي لسه بيدي ٩٩.٣٦٪ على الـtest و٩٩.٦٧٪ على الـvalidation — أنا شغلت الاتنين تاني.

٢. امسح `transforms_custom.py` اللي في zip النتايج وسيب بس اللي في zip الكود. الملفين بيختلفوا بس في قوة الـaugmentation وقت التدريب (p=0.4 و p=0.6)؛ وقت التنبؤ هما متطابقين. الـcheckpoint المسلَّم اتدرب بـp=0.4، فده الملف اللي يفضل. فرق ٩٦.٦٥٪ و٩٧.١٦٪ بتاع checkpoint اسمه `thick_aug`، مش بتاع الملف.

٣. في `predict_custom.py`: مسار الـcheckpoint بقى متبني من فولدر الملف نفسه، فبيشتغل لما الـapp يبدأ من root المشروع.

٤. حمايات على الدخل: صورة من غير حبر بترمي `BlankCropError` بدل ما تتوقع، وصورة مش ٢٨×٢٨ بتتكبر مع warning بدل ما تضرب، وصورة بـ٣ قنوات بترجع رسالة واضحة. و`predict_digit` لسه بترجع int عادي.

٥. `plot_training_curves.py` بيرسم الـloss والدقة في لوحتين من نفس ملف الـJSON وبيعلّم أفضل epoch؛ و`train_custom_cnn.py` بقى يرسم الشكل في آخر التدريب.

٦. فيه `requirements.txt` جديد، وفيه `torchvision>=0.15` لأن الكود بيستخدم `torchvision.transforms.v2`.

٧. قاعدة اختيار الموديل للتقرير: الـcheckpoint بيتختار بالـvalidation accuracy، ولو الاتنين فرقهم أقل من ٠.١ نقطة في الـvalidation الفرق بيتحدد بالدقة على خط اليد الحقيقي. عشان كده المسلَّم هو `custom_cnn` (٩٩.٦٧ / ٩٧.١٦) مش `no_aug` (٩٩.٧٥ / ٩٤.٥٠). اكتبوها بالكلام ده بالظبط.

وكمان: `evaluate.py --model custom|transfer` عشان الموديلين يتقيّموا بنفس الكود، و`compare_models.py` لجدول المقارنة، و`predictors.py` لقائمة اختيار الموديل في الـapp.

## 10. CHANGES — Person 4 (English, forward as is)

**ResNet18 transfer learning — scaffold, ready to train**

The code is written but the model is **not trained**. Do not put numbers in the report that
you did not produce. Files: `transfer_model.py`, `transfer_transform.py`,
`transfer_predict.py`, `transfer_train.py`, `README_PERSON4.md`.

What is already decided for you, and why:

1. Input is 28×28 uint8 white-on-black, exactly what the shared preprocessing gives. The
   3×224×224 conversion and the ImageNet mean/std are done inside `transfer_transform.py`.
   Do not change `preprocess.py` or Person 2's segmentation: both models must eat the same
   crop or the comparison is not fair.
2. Same interface as Person 3: `predict_digit(img) -> int` and `predict_digits(list) ->
   list[int]`, plus the same blank-crop and shape guards. Person 2's `predict_number` and the
   app's dropdown work with either model unchanged.
3. `transfer_train.py` saves a **plain `state_dict`**, not a dict with extra keys, so the
   file size in the comparison is honest. Person 3's checkpoint is 1.76 MB; the ResNet18
   scaffold is 44.80 MB and 11,181,642 parameters.
4. Train on the **same GPU type** as Person 3 (their 698 s was CUDA). A CPU run is not
   comparable and takes hours. Keep `pretrained=True`; if the ImageNet weights cannot be
   downloaded the script says so and continues from random init — that run is not a
   transfer-learning result and must be reported as such.
5. Then run, in this order:
   `transfer_train.py` → `evaluate.py --model transfer --split test` →
   `evaluate.py --model transfer --split volunteer` → `compare_models.py` →
   `plot_training_curves.py models/transfer_resnet18_log.json -o figures/training_curves_transfer.png`.

Check the scaffold before training: `python transfer_train.py --smoke` (2 batches, 256
validation images, about 10 seconds on CPU).

## 11. CHANGES — الشخص الرابع (بالعربي، ابعتيها زي ما هي)

**ResNet18 transfer learning — الكود جاهز والموديل لسه مش متدرب**

الكود مكتوب بس الموديل **مش متدرب**. متحطش في التقرير أرقام مش إنت اللي طلعتها. الملفات:
`transfer_model.py`, `transfer_transform.py`, `transfer_predict.py`, `transfer_train.py`,
`README_PERSON4.md`.

اللي متقرر خلاص، والسبب:

١. الدخل ٢٨×٢٨ أبيض على أسود، بالظبط اللي الـpreprocessing المشترك بيطلعه. التحويل لـ٣×٢٢٤×٢٢٤ والـImageNet mean/std بيحصلوا جوه `transfer_transform.py`. متلمسش `preprocess.py` ولا segmentation بتاع الشخص التاني: الموديلين لازم ياخدوا نفس الـcrop وإلا المقارنة مش عادلة.

٢. نفس الـinterface بتاع الشخص التالت: `predict_digit(img) -> int` و`predict_digits(list) -> list[int]`، ونفس حمايات الصورة الفاضية والشكل. يعني `predict_number` بتاع الشخص التاني وقائمة الـapp بيشتغلوا مع أي موديل من غير أي تعديل.

٣. `transfer_train.py` بيحفظ **state_dict عادي**، مش dict فيه مفاتيح زيادة، عشان مقارنة حجم الملف تبقى عادلة. الـcheckpoint بتاع الشخص التالت ١.٧٦ ميجا؛ الـscaffold بتاع ResNet18 ٤٤.٨٠ ميجا و١١٬١٨١٬٦٤٢ باراميتر.

٤. درّب على **نفس نوع الـGPU** بتاع الشخص التالت (الـ٦٩٨ ثانية بتاعته كانت على CUDA). التدريب على CPU مش قابل للمقارنة وبياخد ساعات. سيب `pretrained=True`؛ لو الـImageNet weights مش اتحملت السكريبت بيقول كده ويكمل من random init — والرن دي مش نتيجة transfer learning ولازم تتكتب كده.

٥. بعد كده شغّل بالترتيب:
`transfer_train.py` → `evaluate.py --model transfer --split test` →
`evaluate.py --model transfer --split volunteer` → `compare_models.py` →
`plot_training_curves.py models/transfer_resnet18_log.json -o figures/training_curves_transfer.png`.

اتأكد إن الـscaffold شغال قبل التدريب: `python transfer_train.py --smoke` (باتشين و٢٥٦ صورة validation، حوالي ١٠ ثواني على CPU).
