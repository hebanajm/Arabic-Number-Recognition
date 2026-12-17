# The four checks behind the Person 3 fixes

`smoke.log` and `measure_out.txt` are the recorded output of these scripts.

| script | runs from a clean checkout? | what it proves |
|---|---|---|
| `test_predictor_contract.py` | yes | the predictor interface the app and the pipeline rely on |
| `test_transform_fix.py` | needs the pre-fix file | the double `/255` is gone |
| `test_duplicate_transform.py` | needs the pre-fix file | the two copies of the transform now agree |
| `measure_transform_impact.py` | needs the pre-fix file | the before/after numbers on Person 1's 1,163 crops |

The three that need the pre-fix file compare against the version that was replaced, which is
not part of the submission. Point `OLD_TRANSFORMS` at a copy of it to re-run them:

```bash
OLD_TRANSFORMS=/path/to/old/transforms_custom.py python checks/test_transform_fix.py
```

Without it they stop with a clear message instead of a hardcoded path.

Two more checks need only the shipped models and the dataset:

| File | What it proves | Output |
|---|---|---|
| `test_robustness.py` | both models on the same 200 distorted test digits (rotation, noise, blur, thick pen, shift) | `robustness_out.txt`, table in `reports/COMPARISON.md` |
| `test_real_numbers.py` | six numbers cut from the volunteer's sheet, read end to end through segmentation and both models | `real_numbers_out.txt` |

`test_real_numbers.py` drops boxes taller than 60% of the image and thinner than 3% of its width
before classifying: those crops were cut from a ruled table and the border lines were being read as
digits. The rule is geometric and fixed, not tuned on the answers.
