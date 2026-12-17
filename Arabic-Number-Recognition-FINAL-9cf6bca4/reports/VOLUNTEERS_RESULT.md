# Adding the volunteers' handwriting to training: measured effect

> **STAND-IN MODEL - superseded, and not part of the Phase 3 table.** The 1,028-crop experiment
> below was run with the reviewer's reference CNN. The same question was later answered with the
> real architecture and the real recipe; those numbers are in `reports/AUDIT.md` (like-for-like:
> 97.20% -> 99.57% on the 465 held-out crops, 79.0% -> 96.8% on the ones). Keep this file as the
> record of the experiment, not as a model result.

Recipe identical in both arms: same CNN, same 4 epochs, same optimiser, same
preprocessing, same deduplicated MADBase train split. Only the training rows differ.

| | reference (MADBase train only) | + volunteers |
|---|---|---|
| training rows | 49,962 | 50,990 |
| of which volunteer crops | 0 | 1,028 (330 shared folder + 698 of her 1,163) |
| **MADBase official test (10,000)** | **99.18%** | **99.40%** |
| **her handwriting, held out (465 crops)** | **94.19%** | **96.13%** |
| her class ١ alone | 58% | 73% |
| shared 330, label agreement | 94.85% | 95.45% (in training now, so not a fair test) |

So 1,028 extra real-handwriting crops bought +1.94 points on handwriting she never
trained on, +0.22 on the MADBase test, and moved her ones from 58% to 73%. Everything
else was already 98-100% and stayed there.

**The honest part:** the ones are still the weak spot. 73% is better than 58% and still
not good. 698 of her crops is not enough to teach the model a stroke that is 40% thicker
than MADBase's, and her ١ remains the single class that fails. The rest of the pipeline
was never the problem for this class.

Held-out sets, kept clean and never trained on: `data/processed/her_holdout.npz`
(465 of her crops, 40% stratified sample) and the official 10,000 MADBase test.
