# Archive: Person 3's original run (MADBase-only training data)

`custom_cnn_best_madbase_only.pt` is the checkpoint Person 3 delivered, trained on 49,962
MADBase rows before the volunteer handwriting was added. Its numbers:

* official MADBase test: **99.36%**
* validation: **99.67%** - measured on the 6,000-row validation split as it existed then. The
  current validation split is 4,981 rows, because 971 images pixel-identical to training rows
  were removed. Do not compare this number to `models/custom_cnn_best_eval_val.json`.
* her 1,163 handwriting crops: 97.16%, and on the 465 held-out subset: 97.20% (79.0% on class ١)

The JSON files next to it are that run's own output and belong to it. The shipped model lives one
level up in `models/` and was retrained on the full 50,990-row split: 99.27% test, 99.57% held-out
handwriting, 96.8% on the ones. `figures/` here holds the two curve figures from that run; the
shipped model's curve is `figures/training_curves_custom_cnn.png`.

Why keep it: it is the evidence behind the "before" column of the volunteer-data comparison in
`reports/AUDIT.md`, and it is the checkpoint the 99.36% figure refers to.
