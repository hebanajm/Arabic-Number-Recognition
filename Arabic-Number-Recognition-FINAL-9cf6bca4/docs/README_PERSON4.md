# Person 4 - ResNet18 transfer learning (scaffold)

Status: **code ready, model NOT trained.** Every file here runs, but
`models/transfer_resnet18_best.pt` does not exist until you run the training. Do not
put numbers in the report that you did not produce yourself.

## What is here

| File | What it does |
|---|---|
| `transfer_model.py` | `build_transfer_resnet18()` - ResNet18 with the last layer replaced by a 10-class head |
| `transfer_transform.py` | 28x28 white-on-black crop -> 3x224x224 -> ImageNet mean/std. This is the only place the 224 size and the ImageNet statistics appear |
| `transfer_predict.py` | `TransferResNet18Predictor` with the same `predict_digit` / `predict_digits` interface as Person 3's model |
| `transfer_train.py` | training script; saves a plain `state_dict` and records training time |

The shared preprocessing and Person 2's segmentation are untouched: both models receive
the same 28x28 crop, which is what makes the comparison fair.

## How to run

```bash
pip install -r requirements.txt
python transfer_train.py --data data/processed/final_dataset.npz --epochs 8
python evaluate.py --model transfer --split test                 # same test set as Person 3
python evaluate.py --model transfer --split volunteer             # same 1,163 real crops
python compare_models.py                                        # the Phase 3 table
python plot_training_curves.py models/transfer_resnet18_log.json -o figures/training_curves_transfer.png
```

Check the scaffold without training first:

```bash
python transfer_train.py --smoke      # two batches, proves the pipeline runs end to end
```

## Rules for the report

1. Train on the **same machine** as Person 3 (their run took 698 s). A time measured on a
   different GPU or CPU cannot be compared.
2. Use `--no_pretrained` only to show what the pre-training is worth; the delivered model
   must use the ImageNet weights (`pretrained=True`, the default).
3. The checkpoint is a plain `state_dict` on purpose, so `model_size_mb` is comparable to
   Person 3's 1.76 MB. Do not add keys to it.
4. Report validation accuracy for model selection and the untouched test set for the final
   number, exactly like Person 3.
5. If the ImageNet weights cannot be downloaded, the script says so and continues from
   random initialisation - that run is **not** a transfer-learning result. Say so if it
   happens.
