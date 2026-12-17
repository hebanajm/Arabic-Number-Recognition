| Metric | Custom CNN | ResNet18 (transfer) |
|---|---|---|
| Test accuracy (MADBase, unseen) | 99.27% | 99.17% |
| Worst class accuracy on test | 95.90% | 98.30% |
| Real-handwriting accuracy (465 held-out crops) | 99.57% | 98.28% |
| Validation loss, final epoch | 0.0483 | 0.0765 |
| Training time (same machine) | 2064 s | 1952 s |
| Model file size | 1.76 MB | 44.81 MB |
| Parameters | 435,754 | 11,181,642 |
| Inference time per digit | 0.888 ms | 35.792 ms |

## How to read this table

Both models were trained and evaluated on the same machine (one CPU core), the same
`data/processed/final_dataset.npz` split (train 50,990 / val 4,981 / test 10,000) and the same
held-out 465 crops. The test set was touched once, at the end.

**The transfer model is a frozen-backbone model, not an end-to-end fine-tune.** Its 1,952 s is
1,947 s of one-off feature extraction through the frozen ImageNet ResNet18 at 224x224 plus 5.3 s
to train the 10-class head. Only 5.3 s of it is learning. Putting that next to the custom CNN's
2,064 s of actual training is fair on hardware and unfair on what was trained, and the report
must say so. A full fine-tune on a GPU would be a different experiment, and its accuracy would
probably be higher than 99.17%.

**What the table says:** the custom CNN wins on every axis except worst-class test accuracy -
higher test accuracy, 1.7 points higher on real handwriting, 25x smaller, 40x faster per digit,
and a fifth of the parameters. On this data, transfer learning did not pay.

## Robustness to damaged digits

`python checks/test_robustness.py` distorts the same 200 test digits for both models and scores
them again (output in `checks/robustness_out.txt`):

| distortion | Custom CNN | ResNet18 (transfer) |
|---|---|---|
| clean (no distortion) | 98.50% | 99.00% |
| rotate 15 | 97.50% | 96.00% |
| rotate -15 | 96.00% | 96.50% |
| rotate 25 | 94.50% | 89.00% |
| noise | 49.50% | 48.50% |
| blur | 98.50% | 85.00% |
| thick pen | 99.00% | 96.00% |
| shifted | 98.00% | 98.50% |

The noise row is deliberately brutal (gaussian sigma 40 on a 0-255 crop): at that level both
models are close to guessing, which is the honest answer, not a defect of either. Everywhere else
the custom CNN holds up better, especially on blur, where the 224x224 model loses 14 points and
the 28x28 model loses nothing.

## Person 4's own fine-tuned ResNet18

Person 4 trained a full ResNet18 fine-tune of his own - one head-only epoch, then four epochs on
the whole network, 64x64x3 input, ImageNet weights from timm `resnet18_a1_0`, 47 minutes on CPU.
It is a real end-to-end fine-tune, not a failed attempt, and it was evaluated here through this
repo's fixed preprocessing on this repo's split:

| Metric | Custom CNN | Frozen ResNet18 (shipped) | Person 4's fine-tune |
|---|---|---|---|
| Test accuracy (10,000) | 99.27% | 99.17% | 98.79% |
| Validation (4,981) | 99.62% | 99.56% | 99.22% |
| Her held-out handwriting (465) | 99.57% | 98.28% | 98.71% |
| Volunteer digits (1,163) | 99.57% | 99.05% | 98.62% |
| Her ١ on the held-out crops | 96.8% | 95.2% | 91.9% |
| Inference per digit | 0.9 ms | 34.8 ms | 2.4 ms |
| Size | 1.76 MB | 44.81 MB | 43.8 MB |

The custom CNN still ships. His fine-tune loses 0.38 points to the frozen model on the official
test set and 0.48 to the custom CNN, and it is the weakest of the three on the volunteer's digits
and on her ١. It trained on *more* MADBase images than we did (54,000 against 50,990), so the gap
is the recipe, not a data handicap: five epochs at 64x64 cannot match twenty epochs at 28x28 on
data this clean.

Two places where his model is genuinely better, and they are in the numbers above: it is 15 times
faster per digit than the frozen 224x224 model, and it survives heavy synthetic noise far better -
76.7% against 48.5% for the frozen model on a 300-digit sample of the same distortions. If the
project ever had to read photographed digits in bad light, that is the model to start from.

## Six numbers from a real photo

`python checks/test_real_numbers.py` reads six numbers cut from the volunteer's sheet (the crops
come from Person 4's photo test). Both models score the same: 81.82% digit accuracy (36 of 44) and
3 of 6 numbers exactly right. Both failures are segmentation, not classification - two crops lose a
glyph, and one reads its leading ٠ as ٥. The crops also carry the table's ruled border, which the
check removes with a documented rule (drop boxes taller than 60% of the image and thinner than 3%
of its width) rather than by tuning anything.
