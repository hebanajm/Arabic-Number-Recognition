# Report: what changed and what it measured

> **STAND-IN MODEL - not the shipped one, and not part of the Phase 3 table.** Every number in
> this file was measured with a small reference CNN trained by the reviewer, because Person 3's
> checkpoint was not available at the time. The shipped model's own numbers are in
> `reports/AUDIT.md` and `reports/COMPARISON.md`. Use this file for the *pipeline* deltas
> (before/after a preprocessing or segmentation fix), never as a model result.

Everything below was measured on Heba's own files: her 1,163 labelled handwriting crops
(`data/processed/volunteer_writer001.npz`) and her multi-digit sheet
(`data/raw/volunteers/writer_001/multi_digit/multi_1.jpg`).
Classifier used for the measurements: a reference CNN trained from scratch on the
deduplicated MADBase train split (val 99.50%), because Person 3's checkpoint was not
available to me. Absolute numbers will shift with their model; the deltas are the point.

## 1. Digit accuracy on her 1,163 crops

| preprocessing | accuracy | class ١ | every other class |
|---|---|---|---|
| original `preprocess_digit_crop` | 94.50% | 59.4% | 99-100% |
| fixed `preprocess_digit_crop` | **96.82%** | **76.8%** | 99-100% |

63 of her 155 ones were read as ٠; nothing else failed. That matches what the review of
Person 3's model found (32 of 33 errors were ١→٠), so it is a property of her handwriting,
not of one model.

**What the ones actually are:** her ١ is a thick marker stroke, 3.16 px wide at 28x28 where
MADBase's ١ is 2.24 px, often with a blob where the pen rested. Scaling her crops to a
14-16 px box (which thins the stroke to MADBase's weight) takes the same set to 99.3-99.7%.
That is the diagnosis, not a shipped fix: it is tuned to this one writer's pen. The durable
fix is stroke-width augmentation in training (random erode/dilate, ±12° rotation, shear),
one change in the training transform, and it is written up in `CHANGES.md` for Person 3.

**Not verified:** the two extra claims in the brief. The original code does not stretch the
digit to fill 28x28 - it pads to a square by the longest side, so the aspect ratio is
already kept and the digit already lands at 20 px. Re-measuring that exact change alone
moved her set from 94.50% to 96.82% mostly through the speck removal and the polarity fix,
which are real bugs; the aspect-ratio change is a no-op on her data.

## 2. Her multi-digit sheet, line by line

| | original pipeline | fixed pipeline |
|---|---|---|
| boxes found | 44 | 43 |
| wrong splits (one glyph cut in two) | 6 | 0 |
| rows detected for 6 written lines | 7 | 6 |
| lines exactly correct | 0 / 6 | 2 / 6 |

The original pipeline also **deleted every zero**: `find_boxes` dropped anything shorter
than 1.5% of the image's longest side, 18 px on a 1200 px photo, and her 0 is a 15-18 px
dot. Whole digits vanished from the number with no error raised.

Of the four lines still not exact, three differ by a single ٣/٤ substitution and one by a
missing zero dot - the one glyph the segmenter still misses. ٣ and ٤ are the only two
shapes confused anywhere in this project, in either direction.

## 3. Duplicate images

Hashed every image (blake2b of raw pixels):

* 971 of 6,000 validation images were pixel-identical to training images
* 49 more were duplicates inside validation
* 12 training images were identical to a test image

After de-duplication: train 54,000 → 49,962, val 6,000 → 4,981, test 10,000 → 10,000.
The official MADBase test set is kept byte-identical so 99.36% stays comparable.

## 4. Ground truth for the sheet

`labels/multi_digit_labels.csv` is **my reading, not confirmed by her**:

```
01098765432   220613897   123358   271809   709632   123509
```

Read left to right, one row per written line. Use it to demonstrate number-level
evaluation, not as a scored result. Ask her to confirm the ٣/٤ positions.

## 5. What this report does not cover

* It does not report model results. Every number here is a pipeline delta measured with the
  reviewer's stand-in CNN. The shipped model's numbers are in `reports/AUDIT.md` and
  `reports/COMPARISON.md`.
* Person 3's and Person 4's own runs are documented in `docs/PERSON3_PERSON4.md`; the shipped
  custom CNN was retrained afterwards on the full 50,990-row split.
* The transfer model is not trained, so the Phase 3 comparison has one column missing.
