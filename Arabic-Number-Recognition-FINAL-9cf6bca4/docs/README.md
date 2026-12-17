# Raqam — project website

A one-page site for the Arabic-Indic handwritten number recognition project: the story, the
dataset, both models, the full comparison, and a live demo where a visitor draws a number or
uploads a photo and the model reads it **in the browser**.

Everything on the page comes from the project's own artefacts: `reports/COMPARISON.md`, the
evaluation JSONs in `models/`, and the shipped checkpoint `models/custom_cnn_best.pt`.

## The demo

* `engine.js` is a JavaScript port of `vision/segmentation.py` and `preprocessing/preprocess.py`:
  adaptive binarisation, connected-component box detection with size gates relative to the
  digit height in the same image, deskew from box centres, projection + morphology splitting,
  row ordering, and the 28x28 crop normaliser.
* `model.json` + `model.bin` are the custom CNN's weights exported from `custom_cnn_best.pt`
  with every batch-norm layer folded into the convolution that precedes it. The forward pass
  (six 3x3 convolutions, three 2x2 pools, two dense layers) is ~120 lines in `engine.js`.
* Verified against the Python pipeline: `data/raw/demo/demo_sheet.jpg` returns the same five
  numbers with the same 55 digits, and the same per-digit labels. JavaScript logits match
  PyTorch to three decimals on the same 28x28 inputs.
* Drawing pad: the pipeline's minimum-width gate is relaxed (0.045 of the reference digit height
  instead of 0.12) because a mouse stroke is thinner than a pen stroke relative to digit height;
  the photo path keeps the original values.

## Deploy

See `DEPLOY.md`. Any static host works.
